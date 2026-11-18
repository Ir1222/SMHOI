"""Plot actual WM/Actor batches, distinguishing reset quotas from sample fractions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from summarize_stability_screen import complete_jsonl


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    config=json.loads((args.run/'config.json').read_text())
    offset=config['stability']['actor_update_offset']
    rows=complete_jsonl(args.run/'learning.jsonl')
    phases=['approach','carry','place','release','return']
    colors=['#809caf','#237fa7','#39a58c','#dda643','#a16c95']
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True,layout='constrained')
    for ax,stream,title in zip(axes,('wm','policy'),('World model batches','Actor start batches')):
        available=[r for r in rows if r.get(stream) and 'sampled/from_frame0_fraction' in r[stream]]
        if not available:raise ValueError('No measured coverage in '+stream)
        x=np.array([r['optimizer_steps']['actor']-offset for r in available])
        values=np.array([[r[stream][f'sampled/{phase}/fraction'] for phase in phases] for r in available])
        full=np.array([r[stream]['sampled/from_frame0_fraction'] for r in available])
        if not np.allclose(values.sum(1),1.,atol=1e-5):raise ValueError('Phase fractions do not sum to one')
        window=min(20,len(available));kernel=np.ones(window)/window
        averaged=np.array([np.convolve(v,kernel,mode='valid') for v in values.T])
        ax.stackplot(x[window-1:],averaged*100,labels=phases,colors=colors,alpha=.8)
        ax.plot(x[window-1:],np.convolve(full,kernel,mode='valid')*100,color='#17232d',
                linestyle='--',linewidth=1.8,label='From frame-0 episodes (all phases)')
        ax.set(title=title,xlabel='New Actor updates',ylim=(0,100))
        ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Actual batch samples (%)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=9)
    fig.suptitle(args.run.name+' — 20-batch trailing means\n'
                 f"Frame-0 reset quota: {config['coverage']['full_start_ratio']:.0%}; "
                 'actual sample fractions depend on episode lengths.',fontsize=12)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    for extension in ('png','svg'):
        path=args.output.with_suffix('.'+extension);fig.savefig(path,dpi=180,bbox_inches='tight')
        if extension=='svg':path.write_text('\n'.join(s.rstrip() for s in path.read_text().splitlines())+'\n')
    plt.close(fig)


if __name__=='__main__':main()
