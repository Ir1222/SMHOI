"""Estimate imagined-reward sampling noise with weights and Replay frozen.

Restores an exact checkpoint in a new diagnostic directory. Never calls the
training loop, environment step, backward, or an optimizer step.
"""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=40)
    args = p.parse_args()
    if args.repeats < 2:
        p.error("At least two frozen draws required")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = _restore_config(HOITrainConfig(), saved["config"])
    del saved
    cfg = replace(cfg, log_root=args.output.parent, run_name=args.output.name,
                  resume=args.checkpoint, initialize_from=None, initial_wm=None, check_only=True)
    with SolverGuard() as guard:
        trainer = HOITrainer(cfg, guard)
        try:
            before = dict(trainer.learning_safety.steps)
            iteration = trainer.iteration
            for module in (trainer.wm, trainer.policy, trainer.critic):
                module.eval()
                module.requires_grad_(False)
            rows = []
            for _ in range(args.repeats):
                start = trainer.buffer.sample_starts(cfg.policy_trainer.batch_size, cfg.policy_trainer.history)
                _, _, rollout, _, _ = trainer.policy_trainer.actor_loss(start)
                keys = ("motion_global_root_pos", "motion_global_root_ori", "motion_body_lin_vel",
                        "motion_body_ang_vel", "robot_positive", "box_total", "total")
                row = {k: rollout.reward_terms[k] for k in keys}
                row["contact_on_fraction"] = (rollout.reward_terms["on_count"] /
                    (rollout.reward_terms["on_count"] + rollout.reward_terms["off_count"]))
                rows.append(row)
            assert trainer.learning_safety.steps == before and trainer.iteration == iteration
            updates_per_log = cfg.schedule.log_interval * cfg.schedule.updates_per_env_step
            summary = {}
            for key in rows[0]:
                values = np.array([row[key] for row in rows])
                summary[key] = {"mean": float(values.mean()), "batch_std": float(values.std(ddof=1)),
                                "min": float(values.min()), "max": float(values.max()),
                                "frozen_log_mean_std_estimate": float(values.std(ddof=1) / math.sqrt(updates_per_log))}
            result = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
                      "script_sha256": sha256(Path(__file__)), "iteration": iteration,
                      "repeats": args.repeats, "batch_size": cfg.policy_trainer.batch_size,
                      "horizon": cfg.policy_trainer.horizon, "updates_per_log": updates_per_log,
                      "summary": summary, "records": rows, "physical_rollout_steps": 0,
                      "optimizer_updates": {k: trainer.learning_safety.steps[k] - v for k, v in before.items()},
                      "scope": "Independent Replay-start draws at one fixed checkpoint and fixed buffer. "
                      "Estimated log-mean standard deviation assumes independent frozen draws; actual training "
                      "also changes model weights, Replay states and reset distribution. This is not a "
                      "hyperparameter ablation or an explanation of every training fluctuation."}
            with (args.output / "sampling_variance.json").open("x") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
            print(json.dumps(summary), flush=True)
        finally:
            trainer.close()


if __name__ == "__main__":
    main()
