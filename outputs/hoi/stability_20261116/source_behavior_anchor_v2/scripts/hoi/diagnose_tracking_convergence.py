"""Frozen reward/value/model audit on saved physical evaluations; no updates.

Phase windows are descriptive reference-frame ranges. Open-loop WM errors use
recorded actions, not a counterfactual closed-loop policy or gradient validation.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from supermimic.hoi.play import PlayConfig, load_play_source, validate_play_identity
from supermimic.hoi.policy_features import critic_features
from supermimic.hoi.reference import sha256
from supermimic.hoi.tracking_reward import safe_squared_orientation_error
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard


PHASES = {"all": (0, 839), "before_contact": (0, 259),
          "carry_260_489": (260, 489), "place_490_549": (490, 549),
          "release_550_619": (550, 619), "tail_620_839": (620, 839)}


def summarize(frames, columns):
    result = {}
    for name, (lo, hi) in PHASES.items():
        mask = (frames >= lo) & (frames <= hi)
        if mask.any():
            result[name] = {"count": int(mask.sum()), **{
                key: {"mean": float(v[mask].mean()), "p90": float(v[mask].quantile(.9))}
                for key, v in columns.items()}}
    return result


@torch.no_grad()
def audit(trainer, evaluation, checkpoint_hash):
    report = json.loads(evaluation.read_text())
    payload_path = evaluation.parent / "trajectories.pt"
    payload = torch.load(payload_path, map_location="cpu", weights_only=True)
    assert payload["source_checkpoint_sha256"] == report["checkpoint_sha256"] == checkpoint_hash
    assert payload["reference_sha256"] == trainer.identity["reference_sha256"]
    assert not any(report["optimizer_updates_during_evaluation"].values())
    registry, heads = trainer.recorder.registry, trainer.wm.heads
    results = []
    for episode, summary in zip(payload["episodes"], report["episodes"], strict=True):
        assert summary["start_frame"] == episode["start_frame"]
        rows = episode["transitions"]
        def stack(key):
            return torch.stack([r[key] for r in rows]).to(trainer.device)
        states, reached = stack("state"), stack("next_state")
        actions, previous, xi = stack("executed_action"), stack("previous_clean_action"), stack("xi")
        frames = torch.arange(len(rows), device=trainer.device) + episode["start_frame"]
        clips = torch.zeros_like(frames)
        ref = registry.gather(clips, frames + 1)
        terms = trainer.recorder.reward(reached, actions, previous, ref.robot, ref.box)
        measured = stack("reward")
        torch.testing.assert_close(terms["total"], measured, atol=2e-6, rtol=2e-6)
        bodies = heads.robot_bodies(reached[:, :71])
        ai = heads.anchor_index
        columns = {
            "torso_position_error_m": (bodies["pos"][:, ai] - ref.robot.body_pos_w[:, ai]).norm(dim=-1),
            "torso_orientation_error_rad": safe_squared_orientation_error(
                bodies["quat"][:, ai], ref.robot.body_quat_w[:, ai]).sqrt(),
            "pelvis_xy_error_m": (reached[:, :2] - ref.robot.root_pos_w[:, :2]).norm(dim=-1),
            "pelvis_yaw_error_rad": heads.root_error_features(reached[:, :71], ref.robot)[:, 3].abs(),
            "box_position_error_m": (reached[:, 71:74] - ref.box.position).norm(dim=-1),
            **{k: terms[k] for k in ("motion_global_root_pos", "motion_global_root_ori",
                "robot_positive", "regularization", "box_total", "total")},
        }
        values = trainer.recorder.value(states, previous, clips, frames, xi)
        if summary["end_reason"] not in ("clip_end", "robot_failure", "object_failure",
                                         "robot_failure+object_failure"):
            raise ValueError("Value audit requires an observed absorbing episode end")
        returns = torch.zeros_like(measured)
        discounted = measured.new_zeros(())
        for i in range(len(rows) - 1, -1, -1):
            discounted = measured[i] + trainer.cfg.policy_trainer.gamma * discounted
            returns[i] = discounted
        columns["critic_start_value"] = values
        columns["measured_return_from_start"] = returns
        columns["critic_minus_measured_return"] = values - returns
        remaining = registry.lengths(clips) - 1 - frames
        gamma = trainer.cfg.policy_trainer.gamma
        cap = trainer.recorder.reward.max_step_reward
        upper = cap * (-torch.expm1(remaining.float() * math.log(gamma))) / (1 - gamma)
        assert torch.all(returns <= upper + 1e-4)
        columns["maximum_possible_return_before_clip_end"] = upper
        columns["critic_excess_over_return_upper_bound"] = (values - upper).clamp_min(0)
        # Hold state, action and physical context fixed; vary only reference time.
        # This probes representational ambiguity, not a physical counterfactual.
        length = int(registry.lengths(clips[:1])[0])
        probe_frames = torch.tensor([length - 40, length - 2], device=trainer.device)
        fixed_index = min(max(int(probe_frames[0]) - episode["start_frame"], 0), len(rows) - 1)
        fixed_state = states[fixed_index:fixed_index + 1].expand(2, -1)
        fixed_action = previous[fixed_index:fixed_index + 1].expand(2, -1)
        fixed_xi = xi[fixed_index:fixed_index + 1].expand(2, -1)
        probe_clips = torch.zeros_like(probe_frames)
        probe_ref = registry.gather(probe_clips, probe_frames)
        vector = trainer.critic.input_tensor(
            critic_features(fixed_state, fixed_action, probe_ref, trainer.wm.spec, trainer.wm.support),
            trainer.recorder.goals(probe_clips, probe_frames, fixed_state),
            trainer.wm.spec.normalize_xi(fixed_xi),
            heads.root_error_features(fixed_state[:, :71], probe_ref.robot))
        probe_values = trainer.critic.mlp(vector).squeeze(-1)
        alias = {"fixed_state_source_frame": int(frames[fixed_index]),
                 "reference_frames": probe_frames.tolist(),
                 "remaining_transitions": (length - 1 - probe_frames).tolist(),
                 "critic_input_max_abs_difference": float((vector[0] - vector[1]).abs().max()),
                 "critic_values": probe_values.tolist()}
        wm_results = {}
        for horizon in (1, 8, 16):
            if len(rows) < horizon:
                continue
            starts = torch.arange(len(rows) - horizon + 1, device=trainer.device)
            predicted = states[starts]
            for step in range(horizon):
                predicted = trainer.wm.predict(predicted, actions[starts + step], xi[starts])
            target = reached[starts + horizon - 1]
            rb, pb = heads.robot_bodies(target[:, :71]), heads.robot_bodies(predicted[:, :71])
            error_columns = {
                "torso_position_prediction_error_m": (rb["pos"][:, ai] - pb["pos"][:, ai]).norm(dim=-1),
                "torso_orientation_prediction_error_rad": safe_squared_orientation_error(
                    rb["quat"][:, ai], pb["quat"][:, ai]).sqrt(),
                "box_position_prediction_error_m": (target[:, 71:74] - predicted[:, 71:74]).norm(dim=-1),
            }
            wm_results[str(horizon)] = summarize(frames[starts], error_columns)
        cpu = {key: value.cpu().tolist() for key, value in columns.items()}
        results.append({"start_frame": episode["start_frame"], "steps": len(rows),
                        "critic_return_bound_violation_count": int((values > upper + 1e-5).sum()),
                        "max_step_reward_upper_bound": cap, "terminal_time_alias_probe": alias,
                        "physical_reward_reconstruction_max_abs_error": float((terms["total"] - measured).abs().max()),
                        "phase_by_reached_frame": summarize(frames + 1, columns),
                        "wm_open_loop_errors_by_start_frame": wm_results,
                        "records": [{"reached_frame": int(frame), **{k: v[i] for k, v in cpu.items()}}
                                    for i, frame in enumerate((frames + 1).tolist())]})
    return {"evaluation": str(evaluation), "evaluation_sha256": sha256(evaluation),
            "trajectories_sha256": sha256(payload_path), "episodes": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evaluations", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg, saved = load_play_source(PlayConfig(args.checkpoint, args.output))
    checkpoint_hash = sha256(args.checkpoint)
    with SolverGuard() as guard:
        trainer = HOITrainer(cfg, guard)
        try:
            validate_play_identity(saved, trainer.identity)
            for key in ("wm", "policy", "critic"):
                getattr(trainer, key).load_state_dict(saved["models"][key], strict=True)
                getattr(trainer, key).eval()
            del saved
            result = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_hash,
                      "script_sha256": sha256(Path(__file__)),
                      "scope": "Frozen inference on saved physical trajectories. Each value is compared "
                      "with one observed noise-free continuation, not the stochastic training expectation. "
                      "WM uses recorded actions, and low state error does not validate action Jacobians. "
                      "Reward/geometry columns use reached frames; Critic columns use the corresponding "
                      "transition start (one frame earlier). No causal hyperparameter ablation.",
                      "evaluations": [audit(trainer, path, checkpoint_hash) for path in args.evaluations],
                      "optimizer_updates": dict(trainer.learning_safety.steps), "physical_rollout_steps": 0}
            assert not any(trainer.learning_safety.steps.values())
            with (args.output / "tracking_convergence.json").open("x") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
            print(json.dumps({"output": str(args.output / "tracking_convergence.json")}))
        finally:
            trainer.close()


if __name__ == "__main__":
    main()
