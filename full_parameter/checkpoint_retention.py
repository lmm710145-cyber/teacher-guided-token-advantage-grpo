"""Keep every completed epoch's model export using immutable weight hard links."""

import hashlib, json, os, shutil
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def retain_epoch(source, run, epoch, step=None):
    source, run = Path(source), Path(run)
    assert float(epoch).is_integer() and int(epoch) > 0
    target = run / f"checkpoint-epoch-{int(epoch)}"
    weights = sorted(source.glob("*.safetensors"))
    assert weights, "No complete model weights to retain"
    if (source / "model.safetensors.index.json").exists():
        index = json.loads((source / "model.safetensors.index.json").read_text())
        assert set(index["weight_map"].values()) == {p.name for p in weights}
    if target.exists():
        meta = json.loads((target / "checkpoint_metadata.json").read_text())
        assert meta["epoch"] == epoch
        if step is not None:
            assert meta["step"] == step
        for p in weights:
            other = target / p.name
            assert other.exists() and other.stat().st_size == p.stat().st_size
            if not os.path.samefile(p, other):
                with p.open("rb") as a, other.open("rb") as b:
                    assert (
                        hashlib.file_digest(a, "sha256").digest()
                        == hashlib.file_digest(b, "sha256").digest()
                    ), "Conflicting epoch weights"
        return target
    tmp = run / f".checkpoint-epoch-{int(epoch)}-writing"
    tmp.mkdir()
    try:
        for p in source.iterdir():
            if not p.is_file() or p.name in {
                "training_state.pt",
                "evaluation.json",
                "checkpoint_metadata.json",
            }:
                continue
            if p.suffix == ".safetensors":
                os.link(p, tmp / p.name)
            else:
                shutil.copy2(p, tmp / p.name)
        write_json(
            tmp / "checkpoint_metadata.json",
            {
                "epoch": epoch,
                "step": step,
                "contents": "full model weights, tokenizer, model/run configuration; evaluation added when complete",
                "optimizer_included": False,
                "optimizer_retention": "latest only while run is active",
                "weight_storage": "hard links; survives latest/best rotation",
            },
        )
        if (source / "evaluation.json").exists():
            metrics = json.loads((source / "evaluation.json").read_text())
            assert metrics["epoch"] == epoch
            write_json(tmp / "evaluation.json", metrics)
        tmp.rename(target)
    except BaseException:
        shutil.rmtree(tmp)
        raise
    return target


def record_epoch_evaluation(run, epoch, metrics):
    target = Path(run) / f"checkpoint-epoch-{int(epoch)}"
    assert target.is_dir() and metrics["epoch"] == epoch
    write_json(target / "evaluation.json", metrics)
