"""Read-only learning/physical-evaluation curves for an explicit strict-resume chain."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('logs/hoi_autoresearch_20261114'))
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--evaluations', nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rows, provenance = [], {}
    for name in a.runs:
        path = a.root/name/'learning.jsonl'
        raw = path.read_bytes()
        provenance[str(path)] = hashlib.sha256(raw).hexdigest()
        # A live writer may have started its last line; only complete JSONL records count.
        lines = raw.splitlines() if raw.endswith(b'\n') else raw.splitlines()[:-1]
        rows.extend(r for line in lines if (r := json.loads(line))['policy'])
    x = np.array([r['optimizer_steps']['actor'] for r in rows])
    assert len(x) and (np.diff(x) > 0).all(), 'Explicit resume chain must have increasing updates'
    evaluations = []
    for name in a.evaluations:
        path = a.root/name/'evaluation.json'
        raw = path.read_bytes()
        provenance[str(path)] = hashlib.sha256(raw).hexdigest()
        evaluations.append(json.loads(raw))
    evaluations.sort(key=lambda r:r['source_actor_updates'])
    assert len({r['fixed_data_sha256'] for r in evaluations}) == 1
    assert all(r['protocol'] == 'fixed-start-v1' for r in evaluations)
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#332288', '#882255']
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    get = lambda key: [r['policy'][key] for r in rows]
    ax = axes[0, 0]
    ax.semilogy(x, get('critic_loss'), color=colors[0], lw=.8)
    ax.set(title='Critic fit loss: every recorded update', ylabel='Last minibatch MSE (log)')
    ax = axes[0, 1]
    for prefix, color in [('critic_value',colors[0]), ('critic_target',colors[1])]:
        ax.fill_between(x,get(prefix+'_min'),get(prefix+'_max'),color=color,alpha=.16)
        ax.plot(x,get(prefix+'_mean'),color=color,lw=.9,label=prefix.removeprefix('critic_')+' mean + min/max')
    ax.set(title='All valid value / TD target tails', ylabel='Estimate (symlog)')
    ax.set_yscale('symlog',linthresh=1)
    ax.legend(fontsize=7)
    ax = axes[0, 2]
    ax.plot(x,[r['wm']['weighted_component_mean_kstep'] for r in rows],color=colors[0],lw=.8)
    ax.set(title='Online WM fit (training Replay)',ylabel='Weighted 8-step component error')
    for ax in axes[0]:
        ax.set_xlabel('Cumulative Actor optimizer updates')
    ex = [r['source_actor_updates'] for r in evaluations]
    zero = [next(e for e in r['episodes'] if e['start_frame']==0) for r in evaluations]
    ax = axes[1, 0]
    ax.plot(ex,[r['steps'] for r in zero],'-o',color=colors[0],label='Survival intervals')
    ax.set(title='Fixed frame-0 physical evaluation (full task: 839)',xlabel='Actor updates',ylabel='Survival intervals',ylim=(0,839))
    for step, row in zip(ex, zero):
        ax.annotate(f"return={row['reward_sum']:.2f}", (step, row['steps']),
                    xytext=(0, -18 if row['steps'] > 750 else 12), textcoords='offset points', fontsize=8, ha='center')
    ax.legend(loc='upper left',fontsize=7)
    ax = axes[1, 1]
    frames = [e['start_frame'] for e in evaluations[0]['episodes']]
    for i,r in enumerate(evaluations):
        assert [e['start_frame'] for e in r['episodes']] == frames
        ax.plot(range(len(frames)),[e['steps'] for e in r['episodes']],'-o',color=colors[i%len(colors)],label=f"{r['source_actor_updates']} updates" + (' repeat' if i and r['source_actor_updates'] == evaluations[i-1]['source_actor_updates'] else ''))
    ax.set(title='All fixed starts (nonzero starts are regional)',xlabel='Reference start frame',ylabel='Survival intervals',xticks=range(len(frames)),xticklabels=frames)
    ax.legend(fontsize=7)
    ax = axes[1, 2]
    for i,r in enumerate(evaluations):
        pred=r['prediction_fixed_trajectories']
        assert [e['start_frame'] for e in pred]==frames
        ax.plot(range(len(frames)),[1000*e['errors']['learned/8step/box_position_m'] for e in pred],'-o',color=colors[i%len(colors)],label=f"{r['source_actor_updates']} updates" + (' repeat' if i and r['source_actor_updates'] == evaluations[i-1]['source_actor_updates'] else ''))
    ax.plot(range(len(frames)),[1000*e['errors']['prior/8step/box_position_m'] for e in pred],':x',color='#333333',label='Zero-residual prior')
    ax.set(title='Frozen fixed-data Box prediction, 8 steps',xlabel='Reference start frame',ylabel='Mean position error (mm)',xticks=range(len(frames)),xticklabels=frames)
    ax.legend(fontsize=7)
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Measured HOI learning and fixed evaluation; no task-success inference',fontsize=14)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=160)
    plt.close(fig)
    a.output.with_suffix('.json').write_text(json.dumps({'source_sha256':provenance,'actor_updates':int(x[-1]),'learning_records':len(rows),'fixed_data_sha256':evaluations[0]['fixed_data_sha256'],'curves':'all complete recorded updates, no smoothing or sample removal'},indent=2)+'\n')


if __name__=='__main__':
    main()
