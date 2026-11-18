"""Bounded anchor transfer/physical rollout/BPTT/resume check; no optimizer steps."""

import argparse
import copy
import json
from pathlib import Path

import torch

from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.policy_features import policy_goal
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_metrics import global_tracking_metrics
from supermimic.hoi.training_safety import SolverGuard, finite
from supermimic.imagination.policy_trainer import frozen_parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = HOITrainConfig(log_root=args.output, run_name="physical", execution="integration",
                         initialize_from=args.checkpoint, reset_frames=(350, 430))
    cfg.env.anchor_obs = True
    cfg.env.num_envs = 2
    cfg.env.sampling_mode = "start"
    cfg.env.replay_capacity = 32
    cfg.schedule.total_iterations = 16
    cfg.schedule.updates_per_env_step = 0
    cfg.policy_trainer.horizon = 3
    cfg.policy_trainer.batch_size = 2
    cfg.policy_trainer.critic_minibatches = 2
    report = {"optimizer_updates": 0, "physical_vector_steps": 16, "envs": 2,
              "scope": "interface and gradient validation, not task success"}
    with SolverGuard() as guard:
        trainer = HOITrainer(cfg, guard)
        try:
            obs, _ = trainer.env.reset()
            assert obs["goal"].shape == (2, 839)
            for _ in range(16):
                with torch.no_grad():
                    obs, *_ = trainer.env.step(trainer.act(obs))
            report["global_tracking"] = global_tracking_metrics(trainer)
            starts = trainer.buffer.sample_starts(2, 10)
            with frozen_parameters(trainer.wm, trainer.critic):
                loss, _, ro, inputs, _ = trainer.policy_trainer.actor_loss(starts)
                differences = []
                for t in range(len(ro.states)):
                    valid = t <= ro.lengths
                    if valid.any():
                        physical = policy_goal(trainer.recorder.registry, starts.clip_id[valid],
                                               ro.context.local_frames[t, valid], ro.states[t, valid],
                                               trainer.wm, anchor_obs=True)
                        differences.append((physical - inputs[1][t, valid]).abs().max())
                torch.testing.assert_close(torch.stack(differences), torch.zeros_like(torch.stack(differences)), atol=1e-6, rtol=0)
                loss.backward()
            gradient = trainer.policy.decoder.net[0].weight.grad[:, 1058:]
            finite("anchor physical-data BPTT", loss, gradient)
            assert gradient.norm() > 0
            assert all(value == 0 for value in trainer.learning_safety.steps.values())
            report.update(goal_max_abs_parity_error=float(torch.stack(differences).max()),
                          anchor_weight_gradient_norm=float(gradient.norm()),
                          actor_loss=float(loss.detach()))
            report["actor_gradient_norms"] = {
                name: float(torch.sqrt(sum(p.grad.square().sum() for p in module.parameters() if p.grad is not None)))
                for name, module in (("robot_encoder", trainer.policy.robot_encoder),
                                     ("decoder", trainer.policy.decoder))
            }
            with torch.no_grad():
                latent = trainer.policy.robot_encoder(inputs[1][0, :, :680])
                report["robot_latent_saturated_fraction_abs_gt_0_9999"] = float((latent.abs() > .9999).float().mean())
            # Full new-schema snapshot must restore observations and learned weights.
            trainer.policy.zero_grad(set_to_none=True)
            checkpoint = args.output / "anchor_interface_test.pt"
            ck.save_exclusive(trainer, checkpoint)
            expected_obs = ck.cpu_tree(trainer.env.observations())
            expected_state = trainer.recorder.state.cpu().clone()
            with torch.no_grad():
                expected_action = trainer.act(trainer.env.observations()).cpu()
            report["guard"] = guard.evidence()
        finally:
            trainer.close()
        resumed_cfg = copy.deepcopy(cfg)
        resumed_cfg.initialize_from = None
        resumed_cfg.resume = checkpoint
        resumed_cfg.run_name = "resume"
        resumed = HOITrainer(resumed_cfg, guard)
        try:
            obs, _ = resumed.env.reset()
            torch.testing.assert_close(resumed.recorder.state.cpu(), expected_state, atol=0, rtol=0)
            for key in expected_obs:
                # The reference goal table is rebuilt at construction. GPU float32
                # construction can vary by an ulp; stored history/state stays exact.
                torch.testing.assert_close(obs[key].cpu(), expected_obs[key], atol=1e-6 if key == "goal" else 0, rtol=0)
            report["resume_goal_max_abs_difference"] = float((obs["goal"].cpu() - expected_obs["goal"]).abs().max())
            with torch.no_grad():
                actual_action = resumed.act(obs).cpu()
                torch.testing.assert_close(actual_action, expected_action, atol=1e-6, rtol=0)
            report["resume_action_max_abs_difference"] = float((actual_action - expected_action).abs().max())
            assert resumed.initialization["source_sha256"] == trainer.initialization["source_sha256"]
            report["new_checkpoint_resume"] = "exact stored state/history; rebuilt goal/action within 1e-6; provenance retained"
        finally:
            resumed.close()
    report["status"] = "PASS"
    (args.output / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "guard"}, indent=2))


if __name__ == "__main__":
    main()
