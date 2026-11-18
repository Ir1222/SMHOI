"""Show rare failure-boundary prediction errors hidden by average WM metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_value_calibration import digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--reports',type=Path,nargs='+',required=True)
    p.add_argument('--labels',nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if len(a.reports)!=len(a.labels):p.error('One label per report required')
    fig,axes=plt.subplots(2,len(a.reports),figsize=(4.4*len(a.reports),6.8),squeeze=False,layout='constrained')
    evidence=[];colors={1:'#89a9bf',8:'#167e88',16:'#c66a20'}
    for column,(path,label) in enumerate(zip(a.reports,a.labels)):
        report=json.loads(path.read_text());episode=report['episodes'][0]
        if 'robot_failure' not in episode['end_reason']:raise ValueError('Plot expects a recorded Robot failure')
        component=0 if abs(episode['oracle_terminal']['features'][0])>.25 else 1
        threshold=.25 if component==0 else .8
        first=episode['horizons']['1']['last_40_observed_endpoints'];x=np.array([r['reached_frame'] for r in first])
        axes[0,column].plot(x,[abs(r['actual_features'][component]) for r in first],color='#202a33',label='Observed pose',linewidth=2)
        axes[0,column].axhline(threshold,color='#a83535',linestyle='--',label='Physical failure threshold',linewidth=1)
        axes[1,column].plot(x,[r['learned_probability_on_actual_pose'] for r in first],color='#202a33',label='Head on observed pose',linewidth=2)
        for horizon,color in colors.items():
            rows=episode['horizons'][str(horizon)]['last_40_observed_endpoints'];frames=[r['reached_frame'] for r in rows]
            axes[0,column].plot(frames,[abs(r['predicted_features'][component]) for r in rows],color=color,label=f'WM {horizon} steps',linewidth=1.5)
            axes[1,column].plot(frames,[r['learned_probability_on_predicted_pose'] for r in rows],color=color,label=f'Head on WM {horizon} steps',linewidth=1.5)
        axes[1,column].scatter([x[-1]],[1.],color='#a83535',s=25,label='Observed terminal')
        axes[0,column].set_title(label)
        axes[0,column].set_ylabel('Absolute height error (m)' if component==0 else 'Absolute tilt feature (dimensionless)')
        axes[1,column].set(ylabel='Predicted one-step failure probability',xlabel='Observed reference endpoint frame',ylim=(-.025,1.05))
        for ax in axes[:,column]:
            ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=7,frameon=False,loc='upper left')
        evidence.append({'report':str(path),'sha256':digest(path),'selected_feature':component})
    fig.suptitle('Recorded failure windows: dynamics and termination errors\n'
                 'Each prediction starts H steps earlier with the recorded future controls; no new physical rollout',fontsize=12)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    for suffix in ('.png','.svg'):
        target=a.output.with_suffix(suffix);fig.savefig(target,dpi=180,bbox_inches='tight')
        if suffix=='.svg':target.write_text('\n'.join(s.rstrip() for s in target.read_text().splitlines())+'\n')
    plt.close(fig)
    with a.output.with_suffix('.json').open('x') as f:f.write(json.dumps({'evidence':evidence,'physical_steps':0,'optimizer_updates':0},indent=2)+'\n')


if __name__=='__main__':main()
