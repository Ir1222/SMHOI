"""CPU-only Robot tracking measurements on saved fixed physical evaluations.

Adds descriptive errors without changing survival, rewards, thresholds or any
trajectory. Full-episode means have different lengths; compare survival too.
"""

import argparse
import json
from pathlib import Path

import torch

from supermimic.data.motion_convert import load_g1_model
from supermimic.envs.tracking_env_cfg import ROOT_BODY, TRACKED_BODIES
from supermimic.hoi.reference import ReferenceClip, sha256
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.kinematics.rotations import quat_conjugate, quat_mul, rotvec_from_quat


def stats(values):
    assert values.ndim == 1 and len(values) > 0 and torch.isfinite(values).all()
    return {'count': len(values), 'mean': float(values.mean()),
            'median': float(values.median()), 'p95': float(values.quantile(.95)),
            'max': float(values.max())}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.evaluation.read_text())
    path = args.evaluation.parent/'trajectories.pt'
    data = torch.load(path, map_location='cpu', weights_only=True)
    reference = ReferenceClip(args.reference)
    assert data['reference_sha256'] == sha256(args.reference)
    assert data['source_checkpoint_sha256'] == report['checkpoint_sha256']
    model = load_g1_model()
    fk = G1Kinematics(model, device='cpu')
    assert model.jnt_qposadr[1:].tolist() == list(range(7, 36))
    body_names = reference.arrays['body_names'].tolist()
    joint_names = reference.arrays['joint_names'].tolist()
    body_indices = fk.body_indices(TRACKED_BODIES)
    ref_indices = [body_names.index(name) for name in TRACKED_BODIES]
    joint_indices = [joint_names.index(name) for name in fk.joint_names[1:]]
    root = body_names.index(ROOT_BODY)
    outputs = []
    assert len(data['episodes']) == len(report['episodes'])
    for episode, summary in zip(data['episodes'], report['episodes']):
        assert episode['start_frame'] == summary['start_frame']
        transitions = episode['transitions']
        assert len(transitions) == summary['steps']
        states = torch.stack([row['next_state'] for row in transitions])
        frames = torch.arange(episode['start_frame']+1, episode['start_frame']+len(states)+1)
        assert int(frames[-1]) < reference.n_frames
        poses = fk(states[:, :36])
        ref_pos = torch.tensor(reference.arrays['body_pos_w'][frames.numpy()].copy())
        ref_quat = torch.tensor(reference.arrays['body_quat_w'][frames.numpy()].copy())
        ref_joints = torch.tensor(reference.arrays['joint_pos'][frames.numpy()].copy())[:, joint_indices]
        errors = {
            'root_position_m': (states[:, :3]-ref_pos[:, root]).norm(dim=-1),
            'root_orientation_rad': rotvec_from_quat(quat_mul(quat_conjugate(ref_quat[:, root]), states[:, 3:7])).norm(dim=-1),
            'tracked_body_position_mean_m': (poses['pos'][:, body_indices]-ref_pos[:, ref_indices]).norm(dim=-1).mean(-1),
            'joint_position_rmse_rad': (states[:, 7:36]-ref_joints).square().mean(-1).sqrt(),
        }
        outputs.append({'start_frame': episode['start_frame'], 'steps': len(states),
                        'end_reason': summary['end_reason'],
                        'full_recorded_episode': {key: stats(value) for key, value in errors.items()},
                        'first_20_or_available_steps': {key: stats(value[:20]) for key, value in errors.items()}})
    assert not torch.cuda.is_initialized()
    output = {'evaluation': str(args.evaluation), 'evaluation_sha256': sha256(args.evaluation),
              'trajectories_sha256': sha256(path), 'reference_sha256': sha256(args.reference),
              'script_sha256': sha256(Path(__file__)), 'source_actor_updates': report['source_actor_updates'],
              'gpu_initialized': False, 'physical_steps': 0, 'optimizer_updates': 0,
              'tracked_bodies': list(TRACKED_BODIES), 'episodes': outputs,
              'meaning': 'Additional descriptive Robot errors against the exact reached reference frame on existing physical evaluations. '
                         'No trajectory filtering or new pass threshold. Short failed episodes cannot be ranked by mean error alone; '
                         'the first20 summary is a post-hoc common-prefix diagnostic, not an independent test.'}
    with args.output.open('x') as stream:
        stream.write(json.dumps(output, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'output': str(args.output), 'source_actor_updates': output['source_actor_updates'],
                      'frame0': outputs[0]}, allow_nan=False))


if __name__ == '__main__':
    main()
