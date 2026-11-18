"""Package the approved LR experiment evidence without modifying training state."""

import hashlib
import json
import shlex
import shutil
from pathlib import Path

ROOT = Path("logs/hoi_validation_20261114")
OUT = Path("docs/hoi/force_contact/p7/validation_20261114/critic_lr_comparison")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def record(path):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}


def main():
    authorization = read(ROOT / "budget_authorization_critic_lr_v10.json")
    ledger = rows(ROOT / "autoresearch.jsonl")
    used = sum(r["charged_seconds"] for r in ledger)
    assert used <= authorization["cumulative_limit_seconds"]
    result = {
        "authorization": authorization,
        "conservative_cumulative_seconds": used,
        "extension_used_seconds": used - authorization["prior_charged_seconds"],
        "extension_remaining_seconds": authorization["cumulative_limit_seconds"] - used,
        "runs": {},
        "artifacts": [],
    }
    for name in ("longer_default_v6", "critic_lr2e5_v11", "critic_lr2e5_resume_v11"):
        d = ROOT / name
        if not (d / "learning.jsonl").exists():
            continue
        learning = rows(d / "learning.jsonl")
        p = [r for r in learning if "critic_loss" in r["policy"]]
        result["runs"][name] = {
            "config": read(d / "config.json"),
            "identity": read(d / "identity.json"),
            "last_learning": learning[-1],
            "critic_loss_peak": max(p, key=lambda r: r["policy"]["critic_loss"]) if p else None,
            "checkpoints": [record(f) for f in sorted(d.glob("hoi_*.pt"))],
            "resource": next((r for r in ledger if r["label"] == name), None),
        }
        for filename in (
            "learning.jsonl",
            "prediction.jsonl",
            "checkpoints.jsonl",
            "guard.json",
            "operator_stop.json",
            "startup.json",
            "updates.json",
        ):
            f = d / filename
            if f.exists():
                shutil.copyfile(f, OUT / f"{name}.{filename}")
                result["artifacts"].append(record(f))
    copies = {
        "runtime_physics_comparison_v11.json": "runtime_physics_comparison_v11.json",
        "critic_lr_actual_config_difference_v11.json": "critic_lr_actual_config_difference_v11.json",
        "runtime_tests_v11.xml": "runtime_tests_v11.xml",
        "runtime_provenance_tests_v11.log": "runtime_provenance_tests_v11.log",
        "replay_audit_lr_final_v11.json": "replay_audit_lr_final_v11.json",
        "critic_lr_optimizer_audit_v11.json": "critic_lr_optimizer_audit_v11.json",
        "resume_state_lr_v11/resume_state.json": "resume_state_lr_v11.json",
        "play_lr_v11/policy_play.json": "play_lr_v11.json",
        "play_lr350_v11/policy_play.json": "play_lr350_v11.json",
        "critic_td_lr_v11/critic_diagnosis.json": "critic_td_lr_v11.json",
        "replay_audit_lr_scratch500_v11.json": "replay_audit_lr_scratch500_v11.json",
        "value_feedback_lr_v11/value_feedback.json": "value_feedback_lr_v11.json",
        "critic_lr_resume_operator_stop_v11.json": "critic_lr_resume_operator_stop_v11.json",
    }
    for source, target in copies.items():
        f = ROOT / source
        if f.exists():
            shutil.copyfile(f, OUT / target)
            result["artifacts"].append(record(f))
    shutil.copyfile(ROOT / "autoresearch.jsonl", OUT / "autoresearch.jsonl")
    lines = [
        "#!/usr/bin/env bash",
        "# Historical commands. Use fresh run names and the remaining authorized budget to rerun.",
        "exit 0",
    ]
    for row in ledger:
        if row["budget_before_seconds"] >= authorization["prior_charged_seconds"]:
            lines.extend(
                [
                    f"# {row['label']}: exit={row['returncode']}; {row['charged_seconds']:.6f} seconds",
                    shlex.join(row["command"]),
                ]
            )
    (OUT / "autoresearch.sh").write_text("\n".join(lines) + "\n")
    (OUT / "EVIDENCE.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("runs", "artifacts")}))


if __name__ == "__main__":
    main()
