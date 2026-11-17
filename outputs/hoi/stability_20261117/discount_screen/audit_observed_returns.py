"""Rescore stored control/G1 physics trajectories; no simulation or fitting."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GAMMAS = (.99, .999, 1.)
PHASES = {'approach': (0, 260), 'carry': (260, 490), 'place': (490, 550),
          'release': (550, 620), 'return': (620, 839), 'last50': (789, 839)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def returns(reward, gamma):
    result = np.empty_like(reward)
    value = 0.
    for i in range(len(reward) - 1, -1, -1):
        value = float(reward[i]) + gamma * value
        result[i] = value
    return result


def read(path):
    evaluation = json.loads(path.read_text())
    trajectory = path.with_name('trajectories.pt')
    payload = torch.load(trajectory, map_location='cpu', weights_only=True)
    for obj in (evaluation, payload):
        if obj.get('scenario_split') == 'final_test':
            raise ValueError('final_test is excluded')
        if obj.get('dataset_role', 'evaluation') != 'evaluation':
            raise ValueError('Expected evaluation data')
    if any(evaluation['optimizer_updates_during_evaluation'].values()):
        raise ValueError('Expected a frozen policy')
    if payload['source_checkpoint_sha256'] != evaluation['checkpoint_sha256']:
        raise ValueError('Checkpoint provenance mismatch')
    if len(payload['episodes']) != 1 or len(evaluation['episodes']) != 1:
        raise ValueError('Expected one registered frame0 episode')
    episode, summary = payload['episodes'][0], evaluation['episodes'][0]
    if episode['start_frame'] != 0 or summary['start_frame'] != 0:
        raise ValueError('Expected frame0')
    if episode.get('scenario') != summary.get('scenario'):
        raise ValueError('Scenario mismatch')
    reasons = set(summary['end_reason'].split('+'))
    if not reasons or not reasons <= {'clip_end', 'robot_failure', 'object_failure'}:
        raise ValueError('Require observed absorbing terminal')
    rows = episode['transitions']
    if len(rows) != summary['steps'] or not 0 < len(rows) <= 839:
        raise ValueError('Unexpected trajectory length')
    reward = np.array([float(r['reward']) for r in rows], dtype=np.float64)
    value = np.array([float(r['critic_value_start']) for r in rows], dtype=np.float64)
    if not np.isfinite(reward).all() or not np.isfinite(value).all():
        raise ValueError('Nonfinite saved rewards/values')
    if reward.max() > .18 + 1e-6:
        raise ValueError('Saved reward violates audited per-step positive bound')
    calibration = summary['critic_physical_return_calibration']
    gamma = calibration['gamma']
    measured = returns(reward, gamma)
    error = value - measured
    for actual, key in [(measured[0], 'initial_measured_discounted_return'),
                        (error.mean(), 'mean_signed_error'),
                        (np.sqrt(np.mean(error ** 2)), 'rmse')]:
        if not np.isclose(actual, calibration[key], rtol=1e-10, atol=1e-8):
            raise ValueError(f'Saved calibration mismatch: {key}')
    frames = np.arange(len(rows))
    upper = .18 * (1. - gamma ** (839 - frames)) / (1. - gamma)
    # Exact telescoping decomposition on observed physical transitions. The last
    # next-state value is zero because an absorbing terminal was verified above.
    residual = value - reward - gamma * np.r_[value[1:], 0.]
    weighted_residual = gamma ** frames * residual
    if not np.isclose(weighted_residual.sum(), error[0], rtol=1e-10, atol=1e-8):
        raise ValueError('Physical Bellman residual decomposition does not telescope')
    phases = {}
    for name, (lo, hi) in PHASES.items():
        mask = (frames >= lo) & (frames < hi)
        n = int(mask.sum())
        phases[name] = {'states': n, 'complete': n == hi - lo}
        if n:
            phases[name].update(value_mean=float(value[mask].mean()),
                true_return_mean=float(measured[mask].mean()),
                signed_bias=float(error[mask].mean()),
                rmse=float(np.sqrt(np.mean(error[mask] ** 2))),
                reward_sum=float(reward[mask].sum()),
                bound_violation_states=int((value[mask] > upper[mask] + 1e-5).sum()))
    return {
        'evaluation': str(path), 'evaluation_sha256': digest(path),
        'trajectory_sha256': digest(trajectory),
        'checkpoint_sha256': evaluation['checkpoint_sha256'],
        'actor_updates': evaluation['source_actor_updates'], 'seed': evaluation['seed'],
        'scenario': episode.get('scenario'), 'steps': len(rows),
        'end_reason': summary['end_reason'], 'task_success': summary['task_success'],
        'trained_gamma': gamma, 'calibration_verified': True,
        'actual_gamma_calibration': calibration,
        'frame0_returns_common_gamma': {str(g): float(returns(reward, g)[0]) for g in GAMMAS},
        'physical_bellman_decomposition': {
            'frame0_value_error': float(error[0]),
            'discounted_residual_sum': float(weighted_residual.sum()),
            'terminal_transition_contribution': float(weighted_residual[-1]),
            'nonterminal_contribution': float(weighted_residual[:-1].sum()),
            'last50_contribution': float(weighted_residual[-50:].sum()),
            'terminal_pretransition_value': float(value[-1]),
            'terminal_reward': float(reward[-1]),
            'terminal_discount_weight': float(gamma ** frames[-1]),
            'scope': 'Algebraic decomposition of observed V0-minus-return; no '
                     'counterfactual training or claim that this determines Actor gradients.'},
        'phases_at_trained_gamma': phases,
        'natural_horizon_bound': {'reward_max': .18, 'terminal_frame': 839,
            'violation_states': int((value > upper + 1e-5).sum()),
            'max_excess': float(np.maximum(value - upper, 0).max()),
            'scope': 'Physical visited-state raw Critic, each at its trained gamma; '
                     'finite natural-horizon upper bound, including after earlier failure.'}}


def main():
    comparison = json.loads((HERE / 'comparison.json').read_text())
    stages = {name: {e['label']: read(Path(e['source'])) for e in s['evaluations']}
              for name, s in comparison['stages'].items()}
    differences = {}
    for label in sorted(stages['control'].keys() & stages['g1'].keys()):
        old, new = stages['control'][label], stages['g1'][label]
        for key in ('actor_updates', 'seed', 'scenario'):
            if old[key] != new[key]:
                raise ValueError(f'Unmatched {key} for {label}')
        differences[label] = {
            'complete_839_pair': old['steps'] == new['steps'] == 839,
            'g1_minus_control_common_gamma': {
                g: new['frame0_returns_common_gamma'][g] - v
                for g, v in old['frame0_returns_common_gamma'].items()}}
    result = {'protocol': 'g1-observed-common-discount-and-calibration-v1',
        'analysis_physical_steps': 0, 'analysis_optimizer_steps': 0,
        'script_sha256': digest(Path(__file__)),
        'comparison_sha256': digest(HERE / 'comparison.json'),
        'stages': stages, 'matched_descriptive_changes': differences,
        'limitations': [
            'Each policy visits its own states; this is not a same-state causal comparison.',
            'Frame0 return is not the entire Replay-start imagined training objective.',
            'Repeated evaluation seeds are not independent training seeds.',
            'Rescoring at a common gamma is necessary to compare rewards across trained gammas.',
            'A large scalar value error does not identify the error in its action derivative.',
            'Do not interpret truncated episode averages as complete tracking success.']}
    (HERE / 'observed_return_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(differences))


if __name__ == '__main__':
    main()
