"""Prove positive tail overestimation against the natural-task reward ceiling."""
import json
from pathlib import Path

import torch

from supermimic.hoi.reference import sha256
from supermimic.hoi.value_bounds import discounted_upper_bound


def main():
    root = Path('outputs/hoi/stability_20261117/r2d')
    old = Path('outputs/hoi/stability_20261116')
    context_path = old / 'c1_actor_update_response/native_initial_context.pt'
    prediction_path = old / 'c1_actor_same_start/per_world_components.pt'
    context = torch.load(context_path, map_location='cpu', weights_only=True)
    prediction = torch.load(prediction_path, map_location='cpu', weights_only=True)
    frames = context['initial']['frame']
    # Natural horizon only: earlier failure can only lower this upper bound.
    remaining = (839 - frames - 16).clamp_min(0)
    upper = .99 ** 16 * discounted_upper_bound(remaining, .18, .99, dtype=torch.float64)
    result = {'gamma': .99, 'max_step_reward': .18, 'last_reference_frame': 839,
              'physical_steps': 0, 'optimizer_updates': 0,
              'context_sha256': sha256(context_path), 'prediction_sha256': sha256(prediction_path),
              'formula': 'gamma^16 * r_max * (1-gamma^(839-initial_frame-16))/(1-gamma); zero after natural end',
              'scope': 'Conservative imagined-tail bound uses survival<=1. Violations prove impossible positive estimates; absence does not prove calibration or gradient correctness. Native tail bound is evaluated at observed hard-surviving step16 states.',
              'branches': {}}
    for name in ('baseline', 'full'):
        native_path = root / 'native_remaining_v2' / (name + '_remaining.pt')
        native = torch.load(native_path, map_location='cpu', weights_only=True, mmap=True)
        if not torch.equal(native['initial']['frame'], frames):
            raise ValueError('Initial frames differ')
        max_reward = float(native['rows']['reward'][native['rows']['valid']].max())
        if max_reward > .18 + 1e-6:
            raise ValueError('Production maximum contradicted by observed reward')
        entry = {'native_sha256': sha256(native_path), 'observed_max_reward': max_reward}
        for label, value in [('imagined_tail', prediction[name]['vectors']['imagined_tail']),
                             ('native_critic_tail', native['vectors']['native_critic_tail'])]:
            excess = value.double() - upper
            violated = excess > 1e-5
            entry[label] = {'violations': int(violated.sum()), 'total_worlds': len(frames),
                'return_phase_violations': int((violated & (frames >= 620)).sum()),
                'violation_initial_frame_range': [int(frames[violated].min()), int(frames[violated].max())] if violated.any() else None,
                'mean_excess_on_violations': float(excess[violated].mean()) if violated.any() else 0.,
                'max_excess': float(excess.clamp_min(0).max())}
        result['branches'][name] = entry
    (root / 'finite_value_bound_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result['branches'], indent=2))


if __name__ == '__main__':
    main()
