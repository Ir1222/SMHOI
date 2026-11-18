"""Frozen-checkpoint attribution of TD targets and imagined-state extrapolation."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from supermimic.hoi.play import _restore_config
from supermimic.hoi.policy_features import CRITIC_SLICES
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard
from supermimic.imagination.objective import gae_targets


def stats(x):
    x = x.detach().float().flatten().cpu()
    return {
        "min": float(x.min()),
        "median": float(x.median()),
        "mean": float(x.mean()),
        "p99": float(x.quantile(0.99)),
        "max": float(x.max()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    saved = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    cfg = _restore_config(HOITrainConfig(), saved["config"])
    cfg = replace(cfg, log_root=a.output.parent, run_name=a.output.name, resume=a.checkpoint)
    with SolverGuard() as guard:
        t = HOITrainer(cfg, guard)
        try:
            before = dict(t.learning_safety.steps)
            with torch.no_grad():
                start = t.buffer.sample_starts(cfg.policy_trainer.batch_size, 10)
                _, _, ro, inputs, xi = t.policy_trainer.actor_loss(start)
                X, Y, values, targets = t.policy_trainer.critic_batch(ro, xi, inputs)
                reward_targets = gae_targets(
                    ro.rewards,
                    ro.dhat[1:],
                    torch.zeros_like(values),
                    cfg.policy_trainer.gamma,
                    cfg.policy_trainer.gae_lambda,
                    valid=ro.valid,
                    lengths=ro.lengths,
                    bootstrap=ro.bootstrap,
                    continuation=ro.continuation,
                )
                vector = t.critic.input_tensor(*X)
                groups = {k: stats(vector[:, s].abs()) for k, s in CRITIC_SLICES.items()}
                step = []
                for i in (i for i in (0, 1, 4, 8, 16, 32) if i <= cfg.policy_trainer.horizon):
                    valid = ro.lengths >= i
                    state = ro.states[i, valid]
                    step.append(
                        {
                            "step": i,
                            "count": int(valid.sum()),
                            "value": stats(values[i, valid]),
                            "robot_joint_velocity_abs": stats(state[:, 42:71].abs()),
                            "box_linear_velocity_abs": stats(state[:, 78:81].abs()),
                            "joint_position_abs": stats(state[:, 7:36].abs()),
                            "reward": stats(ro.rewards[i, ro.valid[i]])
                            if i < cfg.policy_trainer.horizon
                            else None,
                        }
                    )
                result = {
                    "checkpoint": str(a.checkpoint),
                    "strict_restored_code_sha256": t.identity["code_sha256"],
                    "optimizer_updates": 0,
                    "physical_steps": 0,
                    "full_td_target": stats(Y),
                    "reward_only_td_target": stats(reward_targets[ro.valid]),
                    "value_bootstrap_contribution": stats((targets - reward_targets)[ro.valid]),
                    "critic_input_groups_abs": groups,
                    "imagined_steps": step,
                    "real_replay_robot_joint_velocity_abs": stats(
                        t.buffer.s[t.buffer.valid][:, 42:71].abs()
                    ),
                    "real_replay_box_linear_velocity_abs": stats(
                        t.buffer.s[t.buffer.valid][:, 78:81].abs()
                    ),
                    "real_start_value": stats(values[0]),
                    "scope": "Diagnostic zero-value recurrence decomposes existing targets; no loss, algorithm, LR, optimizer, model state, or physical training trajectory changed.",
                }
            assert t.learning_safety.steps == before
            (a.output / "value_feedback.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result))
        finally:
            t.close()


if __name__ == "__main__":
    main()
