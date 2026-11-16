"""Plot measured short-screen losses and complete/failed physical rollouts."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[2]
out=root/'outputs/hoi/stability_20261116'
fig,axes=plt.subplots(1,3,figsize=(15,4.4),layout='constrained')
colors={'b0':'#787d87','s1':'#d18b28','s2':'#1679b1'}
for variant,color in colors.items():
    rows=[json.loads(line) for line in (root/f'logs/hoi_stability_20261116/{variant}_seed0_u500/learning.jsonl').read_text().splitlines()]
    values=np.array([r['policy']['critic_loss'] for r in rows if r['policy']])
    window=10
    axes[0].plot(np.arange(window,len(values)+1),np.convolve(values,np.ones(window)/window,mode='valid'),
                 color=color,label=variant.upper()+(' (Huber)' if variant=='s2' else ' (MSE)'))
axes[0].set(title='Training loss stays finite',xlabel='New Actor updates',ylabel='Critic loss, 10-update mean')
axes[0].legend(frameon=False,fontsize=9)

baseline=[]
for seed in (0,1):
    baseline.append(json.loads((out/f'baseline_score_5000_seed{seed}/tracking.json').read_text())['episodes'][0])
baseline.append(json.loads((out/'baseline_eval_5000_seed2/evaluation.json').read_text())['episodes'][0]['tracking'])
for axis,key,title,limit in ((axes[1],'root_xy_m','Robot global tracking',.15),
                            (axes[2],'box_position_m','Box tracking',.06)):
    base=np.array([m['all'][key]['mean'] for m in baseline])*100
    axis.scatter(np.zeros(len(base)),base,color='#363d47',marker='s',s=36,label='Frozen 5000 baseline',zorder=4)
    axis.axhline(limit*100,color='#397c48',linestyle=':',linewidth=1.2,label='Mean-error target')
    for variant,color in colors.items():
        for seed in (0,1,2):
            x=[];y=[]
            for step in (250,500):
                path=out/f'{variant}_u{step}_eval_seed{seed}/evaluation.json'
                if not path.exists():continue
                e=json.loads(path.read_text())['episodes'][0]
                value=e['tracking']['all'][key]['mean']*100
                failed=e['end_reason']!='clip_end'
                axis.scatter(step+(seed-1)*9,value,color=color,marker='x' if failed else 'o',s=42,zorder=4)
                x.append(step);y.append(value)
            if seed==0 and x:
                axis.plot([0,*x],[base[0],*y],color=color,alpha=.7,label=variant.upper())
    axis.set(title=title,xlabel='New Actor updates',ylabel='Frame-0 rollout mean error (cm)',xticks=[0,250,500])
    axis.legend(frameon=False,fontsize=8)
axes[2].set_yscale('log')
for axis in axes:
    axis.grid(alpha=.18);axis.spines[['top','right']].set_visible(False)
fig.suptitle('Short-screen evidence: S2 improves early, then loses rollout consistency',fontsize=14)
fig.text(.5,-.055,'Dots: repeated evaluations of one training seed. Cross: early physical termination. '
         'MSE and Huber loss magnitudes are different objectives; physical errors use the same protocol.',
         ha='center',fontsize=9)
directory=out/'figures';directory.mkdir(exist_ok=True)
for extension in ('png','svg'):
    fig.savefig(directory/f'short_screen.{extension}',dpi=180,bbox_inches='tight')
plt.close(fig)
