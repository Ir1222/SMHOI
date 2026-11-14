"""Build a compact, hash-linked record from retained validation artifacts (CPU only)."""

import hashlib
import json
import shlex
import shutil
from pathlib import Path

ROOT = Path("logs/hoi_validation_20261114")
OUT = Path("docs/hoi/force_contact/p7/validation_20261114/repo_comparison")
LABELS = (
    "longer_default_v6",
    "horizon16_v7",
    "wm_start200_v8",
    "data_ratio512_v9",
    "data_ratio512_resume_v9",
    "data_ratio512_resume2_v9",
)


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def file_record(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    ledger = jsonl(ROOT / "autoresearch.jsonl")
    charged = sum(r["charged_seconds"] for r in ledger)
    assert charged <= 3600
    result = {
        "schema": "smhoi-repo-comparison-v1",
        "budget_seconds": 3600,
        "charged_seconds": charged,
        "remaining_seconds": 3600 - charged,
        "full_train_ready": False,
        "learning_stability": "NOT_PASSED",
        "task_success": "NOT_DEMONSTRATED",
        "runs": {},
        "artifacts": [],
    }
    for name in LABELS:
        d = ROOT / name
        rows = jsonl(d / "learning.jsonl")
        policies = [r for r in rows if "critic_loss" in r["policy"]]
        result["runs"][name] = {
            "config": read(d / "config.json"),
            "code_sha256": read(d / "identity.json")["code_sha256"],
            "command_resource": next(r for r in ledger if r["label"] == name),
            "last_learning": rows[-1],
            "critic_peak": max(policies, key=lambda r: r["policy"]["critic_loss"]),
            "checkpoints": [file_record(p) for p in sorted(d.glob("hoi_*.pt"))],
        }
        # Keep a reviewable complete metric curve without the large contact records.
        shutil.copyfile(d / "learning.jsonl", OUT / f"{name}.learning.jsonl")
        for filename in (
            "learning.jsonl",
            "prediction.jsonl",
            "guard.json",
            "config.json",
            "checkpoints.jsonl",
            "failure_context.json",
        ):
            p = d / filename
            if p.exists():
                result["artifacts"].append(file_record(p))
    copies = {
        "repository_comparison.json": "repository_comparison.json",
        "support_origin_comparison.json": "support_origin_comparison.json",
        "original_training_scalars.json": "original_training_scalars.json",
        "compare_original_geometry/geometry.json": "original_geometry.json",
        "compare_current_geometry/geometry.json": "current_geometry.json",
        "original_actor_play_fixed/robot_play.json": "original_actor_play.json",
        "reset_actor_dynamics/reset_dynamics.json": "reset_dynamics.json",
        "value_feedback_v4/value_feedback.json": "value_feedback_v4.json",
        "replay_audit_h16_350.json": "replay_audit_h16_350.json",
        "horizon16_operator_stop.json": "horizon16_operator_stop.json",
        "replay_audit_512_final.json": "replay_audit_512_final.json",
        "resume_state512_v9/resume_state.json": "resume_state512.json",
        "play512_v9/policy_play.json": "play512.json",
        "value_feedback512_v9/value_feedback.json": "value_feedback512.json",
    }
    for source, target in copies.items():
        p = ROOT / source
        if p.exists():
            shutil.copyfile(p, OUT / target)
            result["artifacts"].append(file_record(p))
    shutil.copyfile(ROOT / "autoresearch.jsonl", OUT / "autoresearch.jsonl")
    commands = [
        "#!/usr/bin/env bash",
        "# Historical commands; review paths and use fresh output names before rerunning.",
        "# This is an evidence transcript, not an instruction to restart the full GPU budget.",
        "exit 0",
    ]
    for row in ledger:
        if row["budget_before_seconds"] >= 964.8426388893276:
            commands.extend(
                [
                    f"# {row['label']}: {row['charged_seconds']:.6f} s; returncode={row['returncode']}",
                    shlex.join(row["command"]),
                ]
            )
    (OUT / "commands.sh").write_text("\n".join(commands) + "\n")
    (OUT / "EVIDENCE.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "charged_seconds": charged,
                "remaining_seconds": 3600 - charged,
                "runs": len(result["runs"]),
                "artifacts": len(result["artifacts"]),
            }
        )
    )


if __name__ == "__main__":
    main()
