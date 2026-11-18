"""Evaluate an unchanged trained Robot Actor through the actual HOI interface.

This is an isolation diagnostic, never a HOI training checkpoint or success claim.
The Robot sees only the existing Robot930 history and Robot680 future goal.
Reference, native physics, Box, support assets and failure thresholds stay intact.
"""

import argparse
import json
from pathlib import Path

import torch

from supermimic.eval.benchmark import load_policy_from_checkpoint
from supermimic.hoi.contact_validation import actual_contact
from supermimic.hoi.play import PlayConfig, load_play_source, validate_play_identity
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard, finite
from supermimic.hoi.training_scene import CALIBRATION


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--robot-checkpoint', type=Path, required=True)
    parser.add_argument('--hoi-checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg, saved = load_play_source(PlayConfig(args.hoi_checkpoint, args.output))
    cfg.seed = 2026
    policy, source_config = load_policy_from_checkpoint(args.robot_checkpoint, cfg.device)
    assert source_config['policy']['goal_dim'] == 680
    assert source_config['policy']['history'] == 10
    assert not source_config['env']['anchor_obs']
    policy.eval()
    policy.requires_grad_(False)
    before = {key: value.cpu().clone() for key, value in policy.state_dict().items()}
    rows = []
    calibration = json.loads(CALIBRATION.read_text())
    with SolverGuard() as guard:
        trainer = HOITrainer(cfg, guard)
        try:
            validate_play_identity(saved, trainer.identity)
            # Only the external Robot policy drives actions; no HOI policy transfer.
            obs, _ = trainer.env.reset()
            reason = 'step_limit'
            for step in range(839):
                assert obs['policy'].shape == (1, 1080) and obs['goal'].shape == (1, 830)
                action = policy(obs['policy'][:, :930], obs['goal'][:, :680])
                finite('frozen original Robot action', action)
                obs, reward, term, timeout, _ = trainer.env.step(action)
                recorder = trainer.recorder
                last = recorder.last
                frame = int(last['frame'][0]) + 1
                reference = recorder.registry.gather(recorder.clip, last['frame'] + 1)
                actual = last['next_state']
                robot_features = trainer.wm.heads.termination_features(
                    actual[:, :3], actual[:, 3:7], reference.robot)
                index = int(last['row'][0])
                fields = trainer.buffer.fields
                measured = actual_contact(fields['force_raw_world'][0, index][None].cpu().numpy(),
                                          calibration['thresholds_N_LR'], calibration['occupancy_cutoffs_LR'])
                bodies = trainer.wm.heads.robot_bodies(actual[:, :71])
                body_error = (bodies['pos']-reference.robot.body_pos_w).norm(dim=-1)
                root_error = (actual[:, :3]-reference.robot.root_pos_w).norm(dim=-1)
                reasons = {key: bool(fields[key][0, index])
                           for key in ('robot_failure', 'object_failure', 'clip_end', 'timeout')}
                rows.append({
                    'frame': frame, 'reward': float(reward[0]),
                    'robot_height_error_m': float(robot_features[0, 0]),
                    'robot_tilt_error': float(robot_features[0, 1]),
                    'box_position_error_m': float((actual[0, 71:74]-reference.box.position[0]).norm()),
                    'peak_net_hand_force_N_LR': measured['magnitude_N'][0].max(axis=0).tolist(),
                    'actual_contact_LR': measured['hands'][0].tolist(),
                    'robot_body_position_mean_error_m': float(body_error.mean()),
                    'robot_root_position_error_m': float(root_error[0]),
                    'robot_reward': float(recorder.last_terms['robot_positive'][0]+recorder.last_terms['regularization'][0]),
                    'action_abs_mean': float(action.abs().mean()), **reasons,
                })
                if term[0] or timeout[0]:
                    reason = '+'.join(key for key, value in reasons.items() if value)
                    break
            for key, value in policy.state_dict().items():
                assert torch.equal(value.cpu(), before[key]), key
            assert not any(trainer.learning_safety.steps.values())
            result = {
                'robot_checkpoint': str(args.robot_checkpoint),
                'robot_checkpoint_sha256': sha256(args.robot_checkpoint),
                'hoi_scene_config_checkpoint': str(args.hoi_checkpoint),
                'hoi_scene_config_checkpoint_sha256': sha256(args.hoi_checkpoint),
                'script_sha256': sha256(Path(__file__)),
                'reference_sha256': trainer.identity['reference_sha256'],
                'seed': cfg.seed, 'start_frame': 0, 'steps': len(rows),
                'end_reason': reason, 'reward_sum_hoi': sum(row['reward'] for row in rows),
                'robot_reward_sum': sum(row['robot_reward'] for row in rows),
                'robot_body_position_mean_error_m': sum(row['robot_body_position_mean_error_m'] for row in rows)/len(rows),
                'robot_root_position_mean_error_m': sum(row['robot_root_position_error_m'] for row in rows)/len(rows),
                'unchanged_robot_actor_tensors': len(before),
                'optimizer_updates': dict(trainer.learning_safety.steps),
                'task_success': None,
                'meaning': 'Original trained Robot Actor evaluated without training in unchanged HOI physics, '
                           'via Robot930/680 slices of the actual HOI collection interface. '
                           'HOI joint policy weights are not loaded or migrated; reward is HOI, '
                           'not directly comparable with the Robot-only reward sum.',
                'records': rows, 'guard': guard.evidence(),
            }
            (args.output/'robot_in_hoi.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            print(json.dumps({key: value for key, value in result.items() if key not in ('records', 'guard')}))
        finally:
            trainer.close()


if __name__ == '__main__':
    main()
