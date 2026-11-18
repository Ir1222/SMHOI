"""Plot an observed low-LR counterexample: return rises while task quality falls."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch

from supermimic.hoi.contact_validation import actual_contact,confusion
from supermimic.hoi.reference import ReferenceClip,sha256
from supermimic.hoi.training_config import REFINED_REFERENCE
from supermimic.hoi.training_scene import CALIBRATION


root=Path(__file__).resolve().parents[2]/'outputs/hoi/stability_20261116'
reference=ReferenceClip(REFINED_REFERENCE);arrays=reference.arrays
pelvis=list(arrays['body_names']).index('pelvis');cal=json.loads(CALIBRATION.read_text())
data=[]
for update in (2034,2284):
    path=root/f'l1_c1_mc_fork_seed0_u500/actor_{update:07d}_seed0/evaluation.json'
    report=json.loads(path.read_text());ep=report['episodes'][0]
    payload=torch.load(path.with_name('trajectories.pt'),map_location='cpu',weights_only=True)
    if payload['source_checkpoint_sha256']!=report['checkpoint_sha256'] or payload['reference_sha256']!=reference.manifest['sha256']:
        raise ValueError('Plot source identities differ')
    rows=payload['episodes'][0]['transitions'];state=torch.stack([r['next_state'] for r in rows]).numpy()
    if ep['start_frame']!=0 or len(rows)!=839:raise ValueError('Expected complete frame0 trajectory')
    frames=np.arange(1,840)
    root_error=np.linalg.norm(state[:,:2]-arrays['body_pos_w'][frames,pelvis,:2],axis=1)
    box_error=np.linalg.norm(state[:,71:74]-arrays['object_pos_w'][frames],axis=1)
    for name,x in [('root_xy_m',root_error),('box_position_m',box_error)]:
        if abs(float(x.mean())-ep['tracking']['all'][name]['mean'])>1e-5:raise ValueError('Plot metric reconstruction differs')
    forces=torch.stack([r['force_raw_world'] for r in rows]).numpy()
    contacts=actual_contact(forces,cal['thresholds_N_LR'],cal['occupancy_cutoffs_LR'])
    desired=arrays['object_contact'][frames]
    if confusion(desired,contacts['bilateral'])!=ep['contact_bilateral']:raise ValueError('Plot contact reconstruction differs')
    rewards=np.array([float(r['reward']) for r in rows]);pred=np.array([float(r['critic_value_start']) for r in rows]);actual=np.empty(839);value=0.
    for i in range(838,-1,-1):value=rewards[i]+.99*value;actual[i]=value
    if abs(actual[0]-ep['critic_physical_return_calibration']['initial_measured_discounted_return'])>1e-7:raise ValueError('Return reconstruction differs')
    data.append(dict(update=update-1784,path=str(path),evaluation_sha256=sha256(path),trajectory_sha256=sha256(path.with_name('trajectories.pt')),
        root=root_error,box=box_error,contact=contacts['bilateral'],desired=desired,predicted=pred,observed=actual,
        initial_return=float(actual[0]),task_success=ep['task_success'],bilateral_recall=ep['contact_bilateral']['recall']))

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
colors=['#286f9a','#ba6846'];fig,axes=plt.subplots(2,2,figsize=(12,7.2),layout='constrained')
for d,c in zip(data,colors):
    label=f"+{d['update']} Actor updates"
    axes[0,0].plot(frames,d['root']*100,color=c,label=label,lw=1.5)
    axes[0,1].plot(frames,d['box']*100,color=c,label=label,lw=1.5)
    select=frames>=620
    axes[1,1].plot(frames[select]-1,d['predicted'][select],color=c,ls='--',lw=1.5)
    axes[1,1].plot(frames[select]-1,d['observed'][select],color=c,lw=1.5,label=label)
axes[0,0].set(title='A  Robot root XY error',ylabel='Error (cm)',xlabel='Reached reference frame')
axes[0,1].set(title='B  Box position error',ylabel='Error (cm)',xlabel='Reached reference frame')
axes[0,0].legend(frameon=False)
select=data[0]['desired'];active=frames[select]
if not np.array_equal(active,np.arange(260,550)):raise ValueError('Unexpected desired-contact interval')
axes[1,0].imshow(np.stack([d['contact'][select] for d in data]).astype(float),aspect='auto',interpolation='nearest',
    extent=[259.5,549.5,1.5,-.5],cmap=ListedColormap(['#c76550','#8bb59e']),vmin=0,vmax=1)
axes[1,0].set(title='C  Measured bilateral contact during intended contact',xlabel='Reached reference frame',
    yticks=[0,1],yticklabels=[f"+{d['update']}: {d['bilateral_recall']:.1%}" for d in data])
axes[1,0].text(.02,-.23,'Green: measured contact. Red: missing contact.',transform=axes[1,0].transAxes,fontsize=9)
axes[1,1].set(title='D  Late Critic predictions versus observed returns',xlabel='Pre-action reference frame',ylabel='Discounted value')
axes[1,1].text(.03,.48,'Dashed: frozen Critic\nSolid: observed remaining return',transform=axes[1,1].transAxes,fontsize=9)
fig.suptitle('More training can improve discounted return while losing task contact',fontsize=14,fontweight='bold')
fig.supxlabel(f"Same low-LR training seed; evaluation seed0. Initial real return: {data[0]['initial_return']:.3f} → {data[1]['initial_return']:.3f}.\n"
              'Task gate: pass → fail. Both episodes complete 839 steps. Repeated validation data, not independent training trials.',fontsize=9)
out=root/'figures/contact_return_regression';fig.savefig(out.with_suffix('.png'),dpi=180);fig.savefig(out.with_suffix('.svg'))
out.with_suffix('.json').write_text(json.dumps(dict(physical_steps=0,optimizer_updates=0,
    inputs=[{k:d[k] for k in ('update','path','evaluation_sha256','trajectory_sha256','initial_return','task_success','bilateral_recall')} for d in data],
    scope='Observed counterexample from two checkpoints, not causal isolation of discount factor or proof of a unique degradation mechanism.'),indent=2)+'\n')
