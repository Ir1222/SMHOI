"""Audit real return/tracking rankings from existing trajectories, without fitting."""
import json
from pathlib import Path

import numpy as np
import torch

from supermimic.hoi.reference import sha256


GAMMAS = (.99, .995, .997, .999, 1.)
PHASES = {'approach': (0, 260), 'carry': (260, 490), 'place': (490, 550),
          'release': (550, 620), 'return': (620, 839)}


def read(path):
    evaluation = json.loads((path / 'evaluation.json').read_text())
    payload = torch.load(path / 'trajectories.pt', map_location='cpu', weights_only=True)
    if payload.get('scenario_split') == 'final_test':
        raise ValueError('This investigation must not consume final_test')
    if any(evaluation['optimizer_updates_during_evaluation'].values()):
        raise ValueError('Expected a frozen policy')
    episode = payload['episodes'][0]
    if episode['start_frame'] != 0:
        raise ValueError('Expected frame0')
    summary = evaluation['episodes'][0]
    if summary['end_reason'] != 'clip_end' or len(episode['transitions']) != 839:
        raise ValueError('This paired audit expects the six recorded complete episodes')
    reward = np.array([float(r['reward']) for r in episode['transitions']], dtype=np.float64)
    g0 = float(np.dot(.99 ** np.arange(len(reward)), reward))
    if abs(g0 - summary['critic_physical_return_calibration']['initial_measured_discounted_return']) > 1e-8:
        raise ValueError('Saved calibration disagrees with measured return')
    result = {
        'path': str(path), 'trajectory_sha256': sha256(path / 'trajectories.pt'),
        'evaluation_sha256': sha256(path / 'evaluation.json'),
        'checkpoint_sha256': evaluation['checkpoint_sha256'], 'seed': evaluation['seed'],
        'source_actor_updates': evaluation['source_actor_updates'],
        'task_success': summary['task_success'], 'steps': len(reward),
        'box_mean_m': summary['tracking']['all']['box_position_m']['mean'],
        'box_p95_m': summary['tracking']['all']['box_position_m']['p95'],
        'root_mean_m': summary['tracking']['all']['root_xy_m']['mean'],
        'root_p95_m': summary['tracking']['all']['root_xy_m']['p95'],
        'bilateral_recall': summary['contact_bilateral']['recall'],
        'reward_sum': float(reward.sum()),
        'discounted_return': {str(g): float(np.dot(g ** np.arange(len(reward)), reward)) for g in GAMMAS},
        'phase_contribution_gamma099': {k: float(np.dot(.99 ** np.arange(lo, hi), reward[lo:hi])) for k, (lo, hi) in PHASES.items()},
        'phase_undiscounted_reward': {k: float(reward[lo:hi].sum()) for k, (lo, hi) in PHASES.items()}}
    return result


def main():
    root = Path('outputs/hoi/stability_20261117/r2e')
    episodes = {}
    for seed in range(3):
        episodes[f'original_seed{seed}'] = read(Path(f'outputs/hoi/stability_20261116/baseline_eval_10000_seed{seed}'))
        episodes[f'continued_u250_seed{seed}'] = read(root / f'eval_u250_seed{seed}')
    changes = {}
    for seed in range(3):
        old, new = episodes[f'original_seed{seed}'], episodes[f'continued_u250_seed{seed}']
        changes[str(seed)] = {key: {k: new[key][k] - v for k, v in old[key].items()} for key in
                             ('discounted_return', 'phase_contribution_gamma099', 'phase_undiscounted_reward')}
    path = Path('logs/hoi_stability_20261117/r2e_original10000_capture/learning.jsonl')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [r for r in rows if 3784 < r['optimizer_steps']['actor'] <= 4034]
    if len(rows) != 250:
        raise ValueError('Expected the exact first250 completed Actor updates')
    training = {
        'actor_updates': 250, 'first_iteration': rows[0]['iteration'], 'last_iteration': rows[-1]['iteration'],
        'max_abs_target': max(max(abs(r['policy']['target/min']), abs(r['policy']['target/max'])) for r in rows),
        'max_value': max(r['policy']['value/max'] for r in rows),
        'max_raw_critic_mse': max(r['policy']['critic_raw_mse_max'] for r in rows),
        'first250_records_sha256': __import__('hashlib').sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}
    result = {
        'protocol': 'historical-original10000-vs-current-original-continuation-u250',
        'new_evaluation_physical_steps': 3 * 839, 'analysis_additional_physical_steps': 0,
        'evaluation_optimizer_updates': 0, 'script_sha256': sha256(Path(__file__)),
        'training_first250': training, 'episodes': episodes, 'paired_descriptive_changes': changes,
        'discount_weights_at_frame_start': {str(f): .99 ** f for f in (0, 260, 490, 550, 620)},
        'limitations': [
            'Three repetitions of one training seed, not independent training replicates.',
            'Original references are historical recordings, not a simultaneous no-update control.',
            'Frame0 true return ranking is not the replay-start training objective; it proves a ranking mismatch for these trajectories, not that gamma alone caused degradation.',
            'Alternative-gamma scores rescore identical saved rewards; no policy trained with those gammas and no claim that increasing gamma fixes learning.',
            'Training failure occurs without large target/MSE in this observed250-update segment; this does not establish historical negative spikes are harmless.'],
        'decision': 'retain mechanism evidence; no new best or automatic candidate promotion'}
    (root / 'intermediate_u250_tradeoff.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'training': training, 'changes': changes}, indent=2))


if __name__ == '__main__':
    main()
