"""Read-only compact progress report for the bounded training experiment ledger."""

import argparse
import json
import re
import statistics
from pathlib import Path


def rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('logs/hoi_autoresearch_20261114'))
    p.add_argument('--budget', type=float, default=21600)
    a = p.parse_args()
    ledger = rows(a.root/'autoresearch.jsonl')
    used = sum(r['charged_seconds'] for r in ledger)
    print(json.dumps({'charged_seconds': used, 'remaining_seconds': a.budget-used,
                      'completed_commands': len(ledger)}))
    for path in sorted(a.root.glob('*/learning.jsonl')):
        run = path.parent.name
        learning = rows(path)
        if not learning:
            continue
        policy = [r for r in learning if 'critic_loss' in r.get('policy', {})]
        recent = policy[-100:]
        logs = (a.root/(run+'.log'))
        timings = re.findall(r'it \d+[^\n]+', logs.read_text())[-3:] if logs.exists() else []
        summary = {'run': run, 'last_iteration': learning[-1]['iteration'],
                   'optimizer_steps': learning[-1]['optimizer_steps'], 'recent_timing': timings}
        if recent:
            summary.update(critic_peak=max(r['policy']['critic_loss'] for r in policy),
                           critic_recent_median=statistics.median(r['policy']['critic_loss'] for r in recent),
                           critic_last=recent[-1]['policy']['critic_loss'],
                           value_last=recent[-1]['policy'].get('critic_value_mean'),
                           target_last=recent[-1]['policy'].get('critic_target_mean'),
                           imagined_return_last=recent[-1]['policy'].get('imag_return_undisc'))
        print(json.dumps(summary, allow_nan=False))
    for path in sorted(a.root.glob('*/evaluation.json')):
        evaluation = json.loads(path.read_text())
        print(json.dumps({'evaluation': path.parent.name, 'actor_updates': evaluation['source_actor_updates'],
                          'episodes': [{k:r[k] for k in ('start_frame','steps','reward_sum','box_position_error_mean_m')}
                                       for r in evaluation['episodes']]}))


if __name__ == '__main__':
    main()
