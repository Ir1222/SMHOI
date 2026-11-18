"""Measured tracking and value calibration, aligned by actual reference frame."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from analyze_value_calibration import absorbing, discounted_returns, digest
from supermimic.kinematics.rotations import quat_conjugate, quat_mul, rotvec_from_quat


def load(path):
    report=json.loads(path.read_text())
    payload=torch.load(path.with_name('trajectories.pt'),map_location='cpu',weights_only=True)
    reference_path=Path(json.loads(path.with_name('config.json').read_text())['reference'])
    if report.get('dataset_role','evaluation')!='evaluation' or payload.get('dataset_role','evaluation')!='evaluation':
        raise ValueError('Expected evaluation trajectories')
    if payload['source_checkpoint_sha256']!=report['checkpoint_sha256'] or payload['reference_sha256']!=digest(reference_path):
        raise ValueError('Trajectory provenance mismatch')
    candidates=[(e,s) for e,s in zip(payload['episodes'],report['episodes'],strict=True) if e['start_frame']==0]
    if len(candidates)!=1:raise ValueError('Select exactly one frame0 episode')
    ep,summary=candidates[0]
    if summary['start_frame']!=0 or ep.get('scenario')!=summary.get('scenario') or not absorbing(summary['end_reason']):
        raise ValueError('Episode alignment or observed terminal differs')
    rows=ep['transitions']
    if not rows or len(rows)!=summary['steps']:raise ValueError('Recorded episode length differs')
    states=torch.stack([r['next_state'] for r in rows]);frames=np.arange(1,len(rows)+1)
    ref=np.load(reference_path,allow_pickle=False);root_index=list(ref['body_names']).index('pelvis')
    root=(states[:,:2]-torch.from_numpy(ref['body_pos_w'][frames,root_index,:2])).norm(dim=-1)
    box=(states[:,71:74]-torch.from_numpy(ref['object_pos_w'][frames])).norm(dim=-1)
    orientation=rotvec_from_quat(quat_mul(quat_conjugate(torch.from_numpy(ref['object_quat_w'][frames])),states[:,74:78])).norm(dim=-1)
    for metric,values in [('root_xy_m',root),('box_position_m',box),('box_orientation_rad',orientation)]:
        if not np.isclose(float(values.mean()),summary['tracking']['all'][metric]['mean'],atol=1e-6,rtol=1e-6):
            raise ValueError('Reconstructed metric differs: '+metric)
    gamma=summary['critic_physical_return_calibration']['gamma']
    measured=discounted_returns([r['reward'] for r in rows],gamma)
    predicted=np.array([float(r['critic_value_start']) for r in rows])
    evidence={'evaluation':str(path),'evaluation_sha256':digest(path),'trajectory_sha256':digest(path.with_name('trajectories.pt')),
              'checkpoint_sha256':report['checkpoint_sha256'],'steps':len(rows),'task_success':summary['task_success']}
    return frames,root.numpy()*100,box.numpy()*100,orientation.numpy()*180/np.pi,predicted-measured,evidence


def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluations',type=Path,nargs='+',required=True)
    p.add_argument('--labels',nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if len(args.labels)!=len(args.evaluations):p.error('One label per evaluation required')
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,layout='constrained')
    axes=axes.ravel();colors=['#146c94','#d56a25','#4e8c51','#955a9c'];evidence=[]
    for i,(path,label) in enumerate(zip(args.evaluations,args.labels)):
        frames,root,box,orientation,bias,record=load(path);evidence.append(record)
        for ax,x,y in zip(axes,(frames,frames,frames,frames-1),(root,box,orientation,bias)):
            ax.plot(x,y,label=label,color=colors[i%len(colors)],linewidth=1.5,alpha=.9)
    for ax,title,ylabel in zip(axes,['Robot position','Box position','Box orientation','Frozen value minus observed return'],
                             ['Pelvis XY error (cm)','Position error (cm)','Geodesic angle (degrees)','Discounted reward units']):
        for frame in (260,490,550,620):ax.axvline(frame,color='#9da9b0',linewidth=.6,alpha=.5)
        ax.set(title=title,ylabel=ylabel,xlim=(0,839));ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[3].axhline(0,color='#555555',linewidth=.7)
    for ax in axes[2:]:ax.set_xlabel('Reference frame')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=len(args.labels),frameon=False)
    fig.suptitle('Saved physical rollouts: tracking and finite-horizon calibration\n'
                 'One trajectory per model; own state distributions; value error is not task success',fontsize=12)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.png','.svg'):
        target=args.output.with_suffix(suffix);fig.savefig(target,dpi=180,bbox_inches='tight')
        if suffix=='.svg':target.write_text('\n'.join(line.rstrip() for line in target.read_text().splitlines())+'\n')
    plt.close(fig)
    result={'evaluations':evidence,'physical_steps':0,'optimizer_updates':0,
            'frame_semantics':'Tracking is evaluated next-state frame; value error is pretransition frame.',
            'scope':'Recorded physical comparisons, not common-state or causal gradient evidence.'}
    with args.output.with_suffix('.json').open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
