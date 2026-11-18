"""CPU diagnostic: fixed-trajectory WM versus an unconditioned gravity baseline.

This additional baseline does not model contacts, rotation-induced root-origin
motion, support, or actions. It complements the predeclared zero-residual prior;
no evaluation cases are removed and no model is trained or checkpoint changed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fixed-data', type=Path, required=True)
    p.add_argument('--evaluations', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    digest = hashlib.sha256(args.fixed_data.read_bytes()).hexdigest()
    payload = torch.load(args.fixed_data, map_location='cpu', weights_only=True)
    comparisons = []
    for path in args.evaluations:
        result = json.loads(path.read_text())
        assert result['fixed_data_sha256'] == digest
        comparisons.append((result['source_actor_updates'], result['prediction_fixed_trajectories']))
    episodes = []
    dt_control, dt_physics, gravity_z = 0.02, 0.005, -9.81
    for episode in payload['episodes']:
        rows = episode['transitions']
        if len(rows) < 8:
            episodes.append({'start_frame': episode['start_frame'], 'windows': 0})
            continue
        states = torch.stack([row['state'] for row in rows])
        targets = torch.stack([row['next_state'] for row in rows])
        starts = torch.arange(len(rows) - 7)
        moving = (targets[starts + 7, 71:74] - states[starts, 71:74]).norm(dim=-1) > .005
        errors = {}
        for steps in (1, 8):
            elapsed = steps * dt_control
            predicted = states[starts, 71:74] + states[starts, 78:81] * elapsed
            # Semi-implicit Euler point-mass acceleration at the actual physics dt.
            predicted[:, 2] += .5 * gravity_z * elapsed * (elapsed + dt_physics)
            error = (predicted - targets[starts + steps - 1, 71:74]).norm(dim=-1)
            errors[f'{steps}step/box_position_m'] = float(error.mean())
            if moving.any():
                errors[f'{steps}step/moving_box_position_m'] = float(error[moving].mean())
        models = []
        for updates, results in comparisons:
            entry = next(x for x in results if x['start_frame'] == episode['start_frame'])
            assert entry['windows'] == len(starts)
            models.append({'actor_updates': updates, 'errors': entry['errors']})
        episodes.append({'start_frame': episode['start_frame'], 'windows': len(starts),
                         'moving_windows': int(moving.sum()), 'ballistic': errors,
                         'checkpoints': models})
    output = {
        'diagnostic_only': True, 'fixed_data_sha256': digest,
        'evaluation_files': [str(x) for x in args.evaluations],
        'gravity_z_m_s2': gravity_z, 'control_dt_s': dt_control, 'physics_dt_s': dt_physics,
        'formula': 'p0+v0*t+(0,0,0.5*g*t*(t+physics_dt)); no contact/action/rotation model',
        'scope': 'Additional post-hoc diagnostic; same fixed windows, no training or threshold changes. '
                 'A poor ballistic result on supported objects is expected; report every region.',
        'episodes': episodes,
    }
    assert not torch.cuda.is_initialized()
    with args.output.open('x') as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write('\n')
    for e in episodes:
        if e['windows']:
            print({'frame': e['start_frame'], 'windows': e['windows'],
                   'ballistic8_mm': round(e['ballistic']['8step/box_position_m'] * 1000, 2),
                   'learned8_mm': [(x['actor_updates'], round(x['errors']['learned/8step/box_position_m']*1000, 2)) for x in e['checkpoints']]})


if __name__ == '__main__':
    main()
