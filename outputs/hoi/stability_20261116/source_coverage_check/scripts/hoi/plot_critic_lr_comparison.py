"""Plot the approved single-variable Critic-LR comparison from real update logs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(root, names):
    rows = []
    for name in names:
        p = root / name / "learning.jsonl"
        if p.exists():
            rows.extend(json.loads(s) for s in p.read_text().splitlines())
    return [r for r in rows if "critic_loss" in r["policy"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("logs/hoi_validation_20261114"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for names, label, color in [
        (("longer_default_v6",), "Critic LR 2e-4 baseline", "#dc2626"),
        (("critic_lr2e5_v11", "critic_lr2e5_resume_v11"), "Critic LR 2e-5", "#0284c7"),
    ]:
        rows = read_rows(a.root, names)
        if not rows:
            continue
        x = [r["optimizer_steps"]["actor"] for r in rows]
        axes[0, 0].semilogy(x, [r["policy"]["critic_loss"] for r in rows], label=label, color=color)
        axes[0, 1].plot(
            x, [r["policy"]["critic_value_mean"] for r in rows], label=label + " value", color=color
        )
        axes[0, 1].plot(
            x,
            [r["policy"]["critic_target_mean"] for r in rows],
            label=label + " target",
            color=color,
            ls="--",
            alpha=0.7,
        )
        axes[1, 0].semilogy(
            x, [r["policy"]["policy_grad_norm"] for r in rows], label=label, color=color
        )
        axes[1, 1].plot(
            x, [r["wm"]["weighted_component_mean_kstep"] for r in rows], label=label, color=color
        )
    axes[0, 0].set(title="Critic fit loss", ylabel="Last minibatch MSE (log)")
    axes[0, 1].set(title="Value and TD target", ylabel="Mean estimate (symlog)")
    axes[0, 1].set_yscale("symlog", linthresh=1)
    axes[1, 0].set(title="Actor gradient before clipping", ylabel="Gradient norm (log)")
    axes[1, 1].set(
        title="Online WM training error (not held out)", ylabel="Weighted component mean, 8 steps"
    )
    for ax in axes.flat:
        ax.set_xlabel("Cumulative Actor optimizer updates")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7)
    fig.suptitle("E64 / batch256 / H32 — Actor & WM LR remain 2e-4", fontsize=14)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
