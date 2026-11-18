"""Zero-new-step R2-D analysis; historical trajectories retain their data roles."""
import json
from pathlib import Path
import numpy as np
import torch
from tracking_metrics import PHASES
from supermimic.hoi.reference import ReferenceClip, sha256
from supermimic.hoi.training_config import REFINED_REFERENCE
from supermimic.hoi.contact_validation import actual_contact
from supermimic.hoi.training_scene import CALIBRATION

BASE=Path('outputs/hoi/stability_20261116')
OUT=Path('outputs/hoi/stability_20261117/r2d')

def first_sustained(x,threshold,n=10):
    hits=np.convolve((x>threshold).astype(int),np.ones(n,dtype=int),'valid')
    return int(np.flatnonzero(hits==n)[0]+1) if (hits==n).any() else None

def main():
    paths={f's3_final_seed{s}':BASE/'s3_c1_frozen_starts_fork_seed0_u500'/f'actor_0002284_seed{s}' for s in range(3)}
    paths['s3_final_seed2']=BASE/'s3_c1_frozen_starts_fork_u500_eval_seed2'
    paths['s3_mid_seed0']=BASE/'s3_c1_frozen_starts_fork_seed0_u500/actor_0002034_seed0'
    paths.update({f'r2_{a}_seed{s}':BASE/f'r2_c1_{a}_seed{s}' for a in ('baseline','quarter','full') for s in range(2)})
    ref=ReferenceClip(REFINED_REFERENCE);arrays=ref.arrays
    root=arrays['body_names'].tolist().index('pelvis')
    calibration=json.loads(CALIBRATION.read_text());results={};states={}
    for name,path in paths.items():
        data=torch.load(path/'trajectories.pt',map_location='cpu',weights_only=True)
        assert data['reference_sha256']==ref.manifest['sha256']
        assert data.get('scenario_split')!='final_test'
        episode=data['episodes'][0];rows=episode['transitions'];assert episode['start_frame']==0
        summary=json.loads((path/'evaluation.json').read_text())['episodes'][0]
        config=json.loads((path/'config.json').read_text());gamma=config['policy_trainer']['gamma']
        s=torch.stack([r['next_state'] for r in rows]).numpy();states[name]=s
        rew=np.array([float(r['reward']) for r in rows]);v=np.array([float(r['critic_value_start']) for r in rows])
        ret=np.zeros_like(rew);running=0.
        for i in reversed(range(len(rew))):running=rew[i]+gamma*running;ret[i]=running
        err=np.linalg.norm(s[:,71:74]-arrays['object_pos_w'][1:len(s)+1],axis=1)
        root_err=np.linalg.norm(s[:,:2]-arrays['body_pos_w'][1:len(s)+1,root,:2],axis=1)
        contact=actual_contact(torch.stack([r['force_raw_world'] for r in rows]).numpy(),calibration['thresholds_N_LR'],calibration['occupancy_cutoffs_LR'])
        desired=torch.stack([r['desired_contact'] for r in rows]).numpy().astype(bool)
        assert abs(err.mean()-summary['box_position_error_mean_m'])<1e-6
        assert abs(ret[0]-summary['critic_physical_return_calibration']['initial_measured_discounted_return'])<1e-5
        phases={}
        for phase,(lo,hi) in PHASES.items():
            a,b=lo-1,min(hi,len(s));d=desired[a:b]
            phases[phase]={'frames':[lo,b],'box_mean_m':float(err[a:b].mean()),'box_max_m':float(err[a:b].max()),
                           'root_mean_m':float(root_err[a:b].mean()),'reward_sum':float(rew[a:b].sum()),
                           'real_return_at_phase_start':float(ret[a]),'critic_at_phase_start':float(v[a]),
                           'value_minus_real_return':float(v[a]-ret[a]),
                           'bilateral_recall':float(contact['bilateral'][a:b][d].mean()) if d.any() else None}
        results[name]={'path':str(path),'sha256':sha256(path/'trajectories.pt'),'dataset_role':data['dataset_role'],
                       'task_success':summary['task_success'],'steps':len(s),'return_frame0':float(ret[0]),
                       'box_mean_m':float(err.mean()),'box_final_m':float(err[-1]),'root_mean_m':float(root_err.mean()),'phases':phases}
    divergences={}
    for name in ('s3_final_seed0','s3_final_seed2'):
        delta=np.linalg.norm(states[name][:,71:74]-states['s3_final_seed1'][:,71:74],axis=1)
        divergences[name]={'control':'same final policy seed1 successful trajectory',
                           'first_10_consecutive_frames_over_1cm':first_sustained(delta,.01),
                           'first_10_consecutive_frames_over_5cm':first_sustained(delta,.05)}
    report={'protocol':'R2-D-saved-trajectories-v1','new_physical_steps':0,'new_optimizer_steps':0,
            'episodes':results,'divergences':divergences,
            'limitation':'Different reached states/full trajectories; not a causal estimate of terminal-value direction from one shared reached state.'}
    (OUT/'saved_task_divergence.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'divergences':divergences,'rows':{k:{a:v[a] for a in ('task_success','return_frame0','box_mean_m')} for k,v in results.items()}},indent=2))
if __name__=='__main__':main()
