"""Reconstruct unchanged production reward terms on saved physical evaluations.

CPU-only, all seven starts retained, no fitting or physical rollout. Summaries
show actual reward allocation; they are not Actor gradient magnitudes.
"""

import argparse
import json
from pathlib import Path

import torch

from supermimic.data.motion_convert import load_g1_model
from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import ReferenceClip, sha256
from supermimic.hoi.reward_reference import RewardReferenceCache
from supermimic.hoi.rewards import ProximityReward
from supermimic.hoi.tracking_reward import HOI_TERM_NAMES, HOITrackingReward
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_scene import profile_manifest
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.world_model.heads import AnalyticHeads, ReferenceFrame


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.evaluation.read_text())
    evaluation_cfg = json.loads((args.evaluation.parent/'config.json').read_text())
    assert evaluation_cfg['env']['action_noise_std'] == 0
    data_path = args.evaluation.parent/'trajectories.pt'
    payload = torch.load(data_path, map_location='cpu', weights_only=True)
    checkpoint = Path(report['checkpoint'])
    assert sha256(checkpoint) == report['checkpoint_sha256'] == payload['source_checkpoint_sha256']
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    cfg = _restore_config(HOITrainConfig(), saved['config'])
    robot = saved['runtime']['entity/robot']
    limits = robot['soft_joint_pos_limits'][0].clone()
    q0 = robot['default_joint_pos'][0].clone()
    del robot, saved
    reference = ReferenceClip(cfg.reference)
    assert payload['reference_sha256'] == sha256(cfg.reference)
    fk = G1Kinematics(load_g1_model(), device='cpu')
    heads = AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, limits, q0)
    manifest = profile_manifest(cfg.profile)
    proximity = ProximityReward(fk, ('left_wrist_yaw_link', 'right_wrist_yaw_link'),
        manifest['contact']['target_root_m'], manifest['contact']['eef_offset_wrist_m'],
        sigma_pos=cfg.reward.sigma_pos)
    reward = HOITrackingReward(heads, proximity, cfg.reward)
    box_reference = RewardReferenceCache(reference, dt=.02, device='cpu', dtype=torch.float32)
    names = reference.arrays['body_names'].tolist()
    indices = [names.index(name) for name in TRACKED_BODIES]
    root = names.index(ROOT_BODY)
    outputs = []
    for episode, summary in zip(payload['episodes'], report['episodes'], strict=True):
        assert episode['start_frame'] == summary['start_frame']
        rows = episode['transitions']
        states = torch.stack([row['next_state'] for row in rows])
        actions = torch.stack([row['executed_action'] for row in rows])
        previous = torch.stack([row['previous_clean_action'] for row in rows])
        assert torch.equal(previous[0], torch.zeros(29))
        assert torch.equal(previous[1:], actions[:-1])
        frames = torch.arange(episode['start_frame']+1, episode['start_frame']+len(rows)+1)
        arrays = {key: torch.tensor(reference.arrays[key][frames.numpy()].copy()) for key in
                  ('body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w')}
        robot_reference = ReferenceFrame(*(arrays[key][:, indices] for key in arrays),
            arrays['body_pos_w'][:, root], arrays['body_quat_w'][:, root])
        terms = reward(states, actions, previous, robot_reference, box_reference.gather(frames))
        measured = torch.stack([row['reward'] for row in rows])
        torch.testing.assert_close(terms['total'], measured, atol=2e-6, rtol=2e-6)
        assert abs(float(measured.double().sum())-summary['reward_sum']) < 1e-8
        details = {key: {'sum': float(terms[key].double().sum()), 'mean': float(terms[key].double().mean())}
                   for key in (*HOI_TERM_NAMES, 'robot_positive', 'regularization', 'box_total', 'total')}
        outputs.append({'start_frame': episode['start_frame'], 'steps': len(rows),
                        'end_reason': summary['end_reason'], 'terms': details,
                        'reference_contact_intervals': int(box_reference.gather(frames).contact.sum()),
                        'reconstructed_total_max_abs_difference': float((terms['total']-measured).abs().max())})
    assert not torch.cuda.is_initialized()
    output = {'evaluation': str(args.evaluation), 'evaluation_sha256': sha256(args.evaluation),
              'trajectories_sha256': sha256(data_path), 'checkpoint_sha256': report['checkpoint_sha256'],
              'script_sha256': sha256(Path(__file__)), 'reference_sha256': sha256(cfg.reference),
              'actor_updates': report['source_actor_updates'], 'episodes': outputs,
              'per_step_positive_upper_bounds': {'robot': heads.reward_cfg.max_step_reward,
                  'robot_global_position': heads.reward_cfg.dt*heads.reward_cfg.w_root_pos,
                  'box': cfg.reward.dt*sum(cfg.reward.box_weights), 'proximity': cfg.reward.dt*cfg.reward.beta_c},
              'gpu_initialized': False, 'physical_steps': 0, 'optimizer_updates': 0,
              'meaning': 'Original production reward reconstructed on actual noise-free physical transitions and '
                         'checked against saved scalar rewards. Unequal episode lengths; positive rewards do not '
                         'prove tracking. These values are not gradients or a causal reward-weight ablation.'}
    with args.output.open('x') as stream:
        stream.write(json.dumps(output, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'output': str(args.output), 'frame0': outputs[0]}))


if __name__ == '__main__':
    main()
