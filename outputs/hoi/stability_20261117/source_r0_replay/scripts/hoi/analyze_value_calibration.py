"""Recompute phase-wise physical value calibration from frozen recorded rollouts.

No policy evaluation, optimizer update, fitting, or simulator step is performed.
The output distinguishes each policy's own state distribution and terminal horizon.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

PHASES = {'approach': (0, 260), 'carry': (260, 490), 'place': (490, 550),
          'release': (550, 620), 'return': (620, 839), 'last_50': (789, 839)}


def absorbing(reason):
    parts = set(reason.split('+'))
    return bool(parts & {'clip_end', 'robot_failure', 'object_failure'}) and parts <= {
        'clip_end', 'robot_failure', 'object_failure'}


def discounted_returns(rewards, gamma):
    if not 0 < gamma < 1:
        raise ValueError('Discount must be in (0,1)')
    result = np.empty(len(rewards), dtype=np.float64)
    value = 0.
    for i in range(len(rewards)-1, -1, -1):
        value = float(rewards[i]) + gamma * value
        result[i] = value
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite observed rewards/returns')
    return result


def measure_episode(episode, summary, gamma):
    rows = episode['transitions']
    if not absorbing(summary['end_reason']):
        return {'available': False, 'reason': 'No observed absorbing terminal'}
    if len(rows) != summary['steps'] or not rows:
        raise ValueError('Trajectory length differs from evaluation evidence')
    returns = discounted_returns([r['reward'] for r in rows], gamma)
    predicted = np.array([float(r['critic_value_start']) for r in rows])
    if not np.isfinite(predicted).all():
        raise ValueError('Nonfinite frozen value prediction')
    frames = np.arange(len(rows)) + episode['start_frame']
    error = predicted - returns
    phases = {}
    for name, (lo, hi) in PHASES.items():
        mask = (frames >= lo) & (frames < hi)
        phases[name] = {'states': int(mask.sum()), 'complete': bool((frames == lo).any() and (frames == hi-1).any())}
        if mask.any():
            phases[name].update(value_mean=float(predicted[mask].mean()),
                return_mean=float(returns[mask].mean()), bias=float(error[mask].mean()),
                rmse=float(np.sqrt((error[mask]**2).mean())),
                max_abs_error=float(np.abs(error[mask]).max()))
    markers = []
    for frame in (0, 260, 490, 530, 550, 600, 620, 700, 789, 800, 820, 838):
        index = frame - episode['start_frame']
        if 0 <= index < len(rows):
            markers.append({'frame': frame, 'value': float(predicted[index]),
                'observed_return': float(returns[index]), 'error': float(error[index]),
                'observed_remaining_transitions': len(rows)-index})
    return {'available': True, 'start_frame': episode['start_frame'], 'steps': len(rows),
            'end_reason': summary['end_reason'], 'task_success': summary.get('task_success'),
            'gamma': gamma, 'phases': phases, 'markers': markers,
            'rmse': float(np.sqrt((error**2).mean()))}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evaluations', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = {'protocol': 'observed-phase-value-calibration-v1', 'physical_steps': 0,
              'optimizer_updates': 0, 'evaluations': [],
              'scope': 'Each frozen policy on its own observed trajectory, not common-state or causal model comparison. '
                       'Frames are correlated and phase samples are not independent repetitions. '
                       'MC returns are discounted rewards, not physical task/tracking success.'}
    for path in args.evaluations:
        report = json.loads(path.read_text())
        trajectory = path.with_name('trajectories.pt')
        payload = torch.load(trajectory, map_location='cpu', weights_only=True)
        if payload['source_checkpoint_sha256'] != report['checkpoint_sha256']:
            raise ValueError('Checkpoint provenance mismatch')
        if payload.get('dataset_role', 'evaluation') != 'evaluation' or report.get('dataset_role', 'evaluation') != 'evaluation':
            raise ValueError('This diagnostic expects evaluation data')
        if len(payload['episodes']) != len(report['episodes']):
            raise ValueError('Episode count mismatch')
        episodes = []
        for episode, summary in zip(payload['episodes'], report['episodes']):
            if episode['start_frame'] != summary['start_frame'] or episode.get('scenario') != summary.get('scenario'):
                raise ValueError('Episode order mismatch')
            if not summary.get('critic_physical_return_calibration', {}).get('available'):
                continue
            gamma = summary['critic_physical_return_calibration']['gamma']
            episodes.append(measure_episode(episode, summary, gamma))
        result['evaluations'].append({'evaluation': str(path), 'evaluation_sha256': digest(path),
            'trajectory_sha256': digest(trajectory), 'checkpoint_sha256': report['checkpoint_sha256'],
            'scenario_split': report.get('scenario_split'), 'episodes': episodes})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'evaluations': len(result['evaluations']), 'physical_steps': 0, 'optimizer_updates': 0}))


if __name__ == '__main__':
    main()
