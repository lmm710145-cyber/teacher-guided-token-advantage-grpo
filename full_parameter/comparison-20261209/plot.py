import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parent
rows = json.loads((P / "all_evaluations.json").read_text())
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    }
)
fig, axes = plt.subplots(2, 2, figsize=(11, 7.3))
for i, env in enumerate(["alfworld", "webshop"]):
    for j, model in enumerate(["4B", "1.7B"]):
        ax = axes[i, j]
        for series, color, label, style in [
            ("historical_lora", "#747b86", "Previous LoRA", "--"),
            ("current_full_parameter", "#007f80", "Current full-parameter", "-"),
        ]:
            values = [
                r
                for r in rows
                if r["series"] == series
                and r["benchmark"] == env
                and r["model"] == model
                and r.get("success_rate") is not None
                and r["scope"] in ["full", "historical_full"]
            ]
            values.sort(key=lambda r: r["update"])
            ax.plot(
                [r["update"] for r in values],
                [r["success_rate"] * 100 for r in values],
                color=color,
                marker="o",
                ms=5,
                lw=1.8,
                ls=style,
            )
        sub = [
            r
            for r in rows
            if r["series"] == "current_full_parameter"
            and r["benchmark"] == env
            and r["model"] == model
            and r["scope"] == "subset100"
        ]
        ax.scatter(
            [r["update"] for r in sub],
            [r["success_rate"] * 100 for r in sub],
            s=60,
            facecolors="none",
            edgecolors="#db8500",
            marker="D",
            zorder=5,
        )
        ax.set_title(
            f"{'ALFWorld' if env == 'alfworld' else 'WebShop'} / Qwen3-{model}",
            loc="left",
            fontweight="bold",
        )
        ax.set_ylim(-3, 104)
        ax.set_xlim(-5, 210 if env == "alfworld" else 350)
        ax.set_ylabel("Dev success (%)")
        ax.set_xlabel("Optimizer updates")
        ax.grid(alpha=0.18)
        ax.text(
            0.97,
            0.07,
            (
                "Old dev: 244 | New dev: 135"
                if env == "alfworld"
                else "Old dev: 393 | New dev: 413"
            ),
            transform=ax.transAxes,
            ha="right",
            fontsize=9,
            color="#555",
        )
fig.legend(
    handles=[
        Line2D(
            [0],
            [0],
            color="#007f80",
            marker="o",
            label="Current full-parameter / full dev",
        ),
        Line2D(
            [0],
            [0],
            color="#747b86",
            ls="--",
            marker="o",
            label="Previous LoRA / old dev",
        ),
        Line2D(
            [0],
            [0],
            color="#db8500",
            marker="D",
            mfc="none",
            ls="none",
            label="Current / 100-task subset",
        ),
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.96),
    ncol=3,
    frameon=False,
    fontsize=9,
)
fig.suptitle("SFT evaluation versus optimizer updates", fontsize=16, y=0.995)
fig.text(
    0.5,
    0.012,
    "Different data splits, trainable parameters and rollout limits: descriptive comparison, not a controlled ablation.",
    ha="center",
    fontsize=9,
    color="#555",
)
fig.tight_layout(rect=[0, 0.04, 1, 0.90])
fig.savefig(P / "success-vs-updates.png", bbox_inches="tight")
fig.savefig(P / "success-vs-updates.svg", bbox_inches="tight")
