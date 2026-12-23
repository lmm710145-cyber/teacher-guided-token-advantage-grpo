"""FP32 master weights + bnb 8-bit moments, staged one parameter at a time.
Masters/moments reside on CPU between updates; model/gradients stay on CUDA.
This retains sub-BF16-ULP updates without exceeding one 32GB device.
"""

import torch
import bitsandbytes as bnb


class MasterAdamW8bit:
    def __init__(self, model, lr=1e-5):
        self.model_parameters = list(model.parameters())
        self.masters = [
            torch.nn.Parameter(p.detach().to(device="cpu", dtype=torch.float32))
            for p in self.model_parameters
        ]
        self.opt = bnb.optim.AdamW8bit(
            [
                {
                    "params": [
                        m
                        for p, m in zip(self.model_parameters, self.masters)
                        if p.ndim >= 2
                    ],
                    "weight_decay": 0.01,
                },
                {
                    "params": [
                        m
                        for p, m in zip(self.model_parameters, self.masters)
                        if p.ndim < 2
                    ],
                    "weight_decay": 0.0,
                },
            ],
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        self.accumulated = [None] * len(self.masters)

    @property
    def param_groups(self):
        # torch Optimizer.load_state_dict replaces the list of groups.
        # Always expose the current groups so the resumed scheduler updates Adam.
        return self.opt.param_groups

    def zero_grad(self, set_to_none=True):
        for p in self.model_parameters:
            p.grad = None
        self.opt.zero_grad(set_to_none=True)
        self.accumulated = [None] * len(self.masters)

    @torch.no_grad()
    def accumulate_grad(self):
        for i, p in enumerate(self.model_parameters):
            if p.grad is None:
                continue
            grad = p.grad.detach().cpu().float()
            if self.accumulated[i] is None:
                self.accumulated[i] = grad
            else:
                self.accumulated[i].add_(grad)
            p.grad = None

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm):
        for m, grad in zip(self.masters, self.accumulated):
            m.grad = grad
        norm = torch.nn.utils.clip_grad_norm_(self.masters, max_norm, foreach=False)
        for m in self.masters:
            m.grad = None
        return norm

    @torch.no_grad()
    def step(self):
        for i, (p, m) in enumerate(zip(self.model_parameters, self.masters)):
            grad = self.accumulated[i] if self.accumulated[i] is not None else p.grad
            if grad is None:
                continue
            m.data = m.data.to(p.device)
            m.grad = grad.to(device=p.device, dtype=torch.float32)
            state = self.opt.state[m]
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(p.device)
            # Only this master has a gradient, so each parameter's Adam step advances once.
            self.opt.step()
            p.copy_(m.data)
            m.grad = None
            m.data = m.data.cpu()
            for key, value in self.opt.state[m].items():
                if torch.is_tensor(value):
                    self.opt.state[m][key] = value.cpu()

    def state_dict(self):
        return {
            "format": "fp32-master-bnb8-cpu-v1",
            "masters": [m.detach() for m in self.masters],
            "optimizer": self.opt.state_dict(),
        }

    def load_state_dict(self, state):
        assert state["format"] == "fp32-master-bnb8-cpu-v1"
        assert len(state["masters"]) == len(self.masters)
        with torch.no_grad():
            for p, m, value in zip(
                self.model_parameters, self.masters, state["masters"]
            ):
                assert value.dtype == torch.float32 and value.shape == m.shape
                m.copy_(value)
                p.copy_(m.to(p.device, dtype=p.dtype))
        self.opt.load_state_dict(state["optimizer"])
        # Optimizer.load_state_dict may cast floating state to master's FP32, which is intended.
