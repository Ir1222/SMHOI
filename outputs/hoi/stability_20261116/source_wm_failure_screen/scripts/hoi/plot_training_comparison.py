"""Render measured repository/reset/learning comparisons; never alters evidence."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("logs/hoi_validation_20261114"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    read = lambda path: json.loads((a.root / path).read_text())
    old = read("compare_original_geometry/geometry.json")["measurements"]["original_robot_raw"][
        "per_frame"
    ]
    cur = read("compare_current_geometry/geometry.json")["measurements"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ax = axes[0, 0]
    ax.plot(
        [r.get("foot_ground", 0) * 1000 for r in old],
        color="#334155",
        lw=2,
        label="Original Robot-only",
    )
    ax.plot(
        [r.get("foot_ground", 0) * 1000 for r in cur["refined_hoi_raw"]["per_frame"]],
        color="#f59e0b",
        ls="--",
        lw=1,
        label="SMHOI refined",
    )
    ax.set(
        title="Reference foot-ground overlap: identical",
        xlabel="Reference frame",
        ylabel="Penetration (mm)",
    )
    ax.legend()
    ax = axes[0, 1]
    for key, label, color in [
        ("original_hoi_raw", "Original motion + same Box", "#64748b"),
        ("refined_hoi_raw", "Refined motion + same Box", "#e76f51"),
    ]:
        ax.plot(
            [r.get("hand_box", 0) * 1000 for r in cur[key]["per_frame"]],
            label=label,
            color=color,
            lw=1.3,
        )
    ax.axvspan(430, 490, color="#f59e0b", alpha=0.12, label="IK refinement interval")
    ax.set(
        title="New hand-Box overlap is a separate issue",
        xlabel="Reference frame",
        ylabel="Penetration (mm)",
    )
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    play = read("original_actor_play_fixed/robot_play.json")["records"]
    ax.plot(
        [r["substep"] * 0.005 for r in play[:121]],
        [r["max_foot_penetration_m"] * 1000 for r in play[:121]],
        label="Old trained Actor: foot",
        color="#334155",
    )
    dyn = read("reset_actor_dynamics/reset_dynamics.json")
    for world, start in enumerate(dyn["starts"]):
        if start not in (406, 453, 460):
            continue
        rows = [r for r in dyn["records"] if r["world"] == world]
        count = rows[0]["reset_count"]
        rows = [r for r in rows if r["reset_count"] == count]
        ax.plot(
            [r["substep_index"] * 0.005 for r in rows],
            [r["hand_box"] * 1000 for r in rows],
            label=f"HOI scratch Actor: hand, frame{start}",
            lw=1.3,
        )
    ax.axhline(1, color="#999999", lw=0.7, ls=":", label="1 mm reporting band")
    ax.set(
        title="Measured reset response (different controllers)",
        xlabel="Time after reset (s)",
        ylabel="Penetration (mm)",
    )
    ax.legend(fontsize=7)
    ax = axes[1, 1]
    for label, name, color in [
        ("longer_default_v6", "HOI H32, batch256", "#dc2626"),
        ("horizon16_v7", "HOI E64 H16 B256", "#0284c7"),
        ("wm_start200_v8", "HOI E64 H32, WM startup200", "#a855f7"),
    ]:
        f = a.root / label / "learning.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        rows = [r for r in rows if "critic_loss" in r["policy"]]
        ax.semilogy(
            [r["iteration"] for r in rows],
            [r["policy"]["critic_loss"] for r in rows],
            label=name,
            color=color,
            lw=1,
        )
    combined = []
    for label in ("data_ratio512_v9", "data_ratio512_resume_v9", "data_ratio512_resume2_v9"):
        path = a.root / label / "learning.jsonl"
        if path.exists():
            combined.extend(json.loads(x) for x in path.read_text().splitlines())
    combined = [r for r in combined if "critic_loss" in r["policy"]]
    ax.semilogy(
        [r["iteration"] for r in combined],
        [r["policy"]["critic_loss"] for r in combined],
        color="#16a34a",
        label="HOI E512 H16 B512 (strict resumes)",
        lw=1.3,
    )
    old = read("original_training_scalars.json")["policy/critic_loss"]
    old = [r for r in old if r["step"] <= 650]
    ax.semilogy(
        [r["step"] for r in old],
        [r["value"] for r in old],
        color="#94a3b8",
        ls="--",
        label="Old Robot-only, batch4096 (context)",
    )
    ax.set(
        title="Critic loss: same initial LR 2e-4",
        xlabel="Vector control iteration",
        ylabel="Last Critic minibatch MSE (log)",
    )
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.17)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("SMHOI: measured geometry and learning evidence", fontsize=15)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
