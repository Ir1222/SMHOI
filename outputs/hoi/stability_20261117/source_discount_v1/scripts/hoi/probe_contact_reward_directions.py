"""Local left-arm reward directions versus exact native collision geometry."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.hoi.contact_validation import actual_contact,confusion
from supermimic.hoi.play import PlayConfig,load_play_source,validate_play_identity
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard,finite
from supermimic.hoi.training_scene import CALIBRATION,profile_manifest


def stats(x):
    return {'mean':float(x.mean()),'p95':float(torch.quantile(x,.95)),'min':float(x.min()),'max':float(x.max())}


def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();report=json.loads(args.evaluation.read_text())
    payload=torch.load(args.evaluation.with_name('trajectories.pt'),map_location='cpu',weights_only=True)
    if payload.get('dataset_role','evaluation')!='evaluation' or report.get('dataset_role','evaluation')!='evaluation':raise ValueError('Need evaluation data')
    if payload['source_checkpoint_sha256']!=report['checkpoint_sha256']:raise ValueError('Checkpoint binding differs')
    cfg,saved=load_play_source(PlayConfig(Path(report['checkpoint']),args.output/'runtime'))
    if sha256(Path(report['checkpoint']))!=report['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    if payload['reference_sha256']!=saved['identity']['reference_sha256']:raise ValueError('Reference changed')
    args.output.mkdir(exist_ok=False,parents=True);calibration=json.loads(CALIBRATION.read_text())
    result={'evaluation':str(args.evaluation),'evaluation_sha256':sha256(args.evaluation),
            'trajectory_sha256':sha256(args.evaluation.with_name('trajectories.pt')),'checkpoint_sha256':report['checkpoint_sha256'],
            'joint_step_l2_rad':.01,'physical_steps':0,'optimizer_updates':0,'episodes':[],
            'scope':'Local kinematic left-arm perturbations at recorded reached states. All other state coordinates and actions fixed. '
                    'Spatial reward partials, NOT Actor/WM gradients or physically achievable motion. '
                    'Geometry separation is NOT force contact; recorded force covers the preceding four solves.'}
    with SolverGuard() as guard:
        owner=HOITrainer(cfg,guard)
        try:
            validate_play_identity(saved,owner.identity)
            names=('wm','policy','critic')+(('target_critic',) if hasattr(owner,'target_critic') else ())
            for name in names:getattr(owner,name).load_state_dict(saved['models'][name],strict=True)
            model=owner.env.raw.sim.mj_model;data=mujoco.MjData(model);io=owner.recorder.io
            manifest=profile_manifest(cfg.profile)
            hand=[model.geom('robot/left_'+n+'_collision').id for n in ('wrist','hand')]
            box=[model.geom('box/'+g['name']).id for g in manifest['object']['geoms']]
            joints=[7+i for i,n in enumerate(io.joint_names) if n.startswith('left_') and any(t in n for t in ('shoulder','elbow','wrist'))]
            if len(joints)!=7:raise ValueError('Expected seven named left arm joints')
            result['left_arm_joints']=[io.joint_names[i-7] for i in joints]
            robot_q=io.robot_q.cpu().numpy();box_q=io.box_q.cpu().numpy()
            left_wrist=model.body('robot/left_wrist_yaw_link').id
            offset=np.asarray(manifest['contact']['eef_offset_wrist_m'][0]);max_fk_error=0.

            def geometry(states,expected_eef=None):
                nonlocal max_fk_error
                gaps=[]
                for i,state in enumerate(states.detach().cpu().numpy()):
                    data.qpos[robot_q]=state[:36];data.qpos[box_q]=state[71:78]
                    mujoco.mj_kinematics(model,data)
                    gaps.append(min(mujoco.mj_geomDistance(model,data,h,b,1.0,np.zeros(6)) for h in hand for b in box))
                    if expected_eef is not None:
                        native=data.xpos[left_wrist]+data.xmat[left_wrist].reshape(3,3)@offset
                        max_fk_error=max(max_fk_error,float(np.linalg.norm(native-expected_eef[i])))
                return torch.tensor(gaps,dtype=torch.float64)

            for ep,summary in zip(payload['episodes'],report['episodes'],strict=True):
                rows=ep['transitions'];n=len(rows)
                if n!=summary['steps'] or ep['start_frame']!=summary['start_frame']:raise ValueError('Episode alignment differs')
                desired=np.array([bool(r['desired_contact']) for r in rows])
                measured=actual_contact(torch.stack([r['force_raw_world'] for r in rows]).numpy(),calibration['thresholds_N_LR'],calibration['occupancy_cutoffs_LR'])
                if confusion(desired,measured['bilateral'])!=summary['contact_bilateral']:raise ValueError('Force definition differs')
                selected=np.flatnonzero(desired)
                if not len(selected):continue
                state=torch.stack([rows[i]['next_state'] for i in selected]).to(owner.device).requires_grad_(True)
                action=torch.stack([rows[i]['executed_action'] for i in selected]).to(owner.device)
                previous=torch.stack([rows[i]['previous_clean_action'] for i in selected]).to(owner.device)
                frames=torch.tensor(selected+ep['start_frame']+1,device=owner.device);ref=owner.recorder.registry.gather(torch.zeros_like(frames),frames)
                terms=owner.recorder.reward(state,action,previous,ref.robot,ref.box)
                # No action noise in these recorded evaluations, so reward uses the executed clean action.
                expected_reward=torch.tensor([rows[i]['reward'] for i in selected],device=owner.device)
                reward_error=float((terms['total'].detach()-expected_reward).abs().max())
                if reward_error>1e-5:raise ValueError('Analytic reward does not reproduce recorded reward')
                gradients={}
                for name in ('proximity_weighted','robot_positive','total'):
                    gradients[name]=torch.autograd.grad(terms[name].sum(),state,retain_graph=True)[0][:,joints].detach()
                base_gap=geometry(state,terms['eef_pos'][:,0].detach().cpu().numpy());directions={}
                for name,gradient in gradients.items():
                    finite('Local reward gradient',gradient)
                    direction=gradient/gradient.norm(dim=-1,keepdim=True).clamp_min(1e-12)
                    changed=state.detach().clone();changed[:,joints]+=.01*direction
                    with torch.no_grad():changed_terms=owner.recorder.reward(changed,action,previous,ref.robot,ref.box)
                    directions[name]={'gap_delta':geometry(changed)-base_gap,
                        'cue_delta':(changed_terms['proximity_weighted']-terms['proximity_weighted']).detach().cpu(),
                        'total_delta':(changed_terms['total']-terms['total']).detach().cpu()}
                gp,gr=gradients['proximity_weighted'],gradients['robot_positive']
                cosine=((gp*gr).sum(-1)/(gp.norm(dim=-1)*gr.norm(dim=-1)).clamp_min(1e-12)).cpu()
                masks={'all_desired':torch.ones(len(selected),dtype=torch.bool),
                       'left_missing':torch.from_numpy(~measured['hands'][selected,0]),
                       'bilateral_present':torch.from_numpy(measured['bilateral'][selected])}
                item={'start_frame':ep['start_frame'],'reward_reconstruction_max_error':reward_error,'subsets':{}}
                for label,mask in masks.items():
                    r={'frames':int(mask.sum())}
                    if mask.any():
                        r.update(native_left_gap_m=stats(base_gap[mask]),positive_gap_fraction=float((base_gap[mask]>0).double().mean()),
                            robot_proximity_gradient_cosine=stats(cosine[mask]),
                            gradient_norms={name:stats(g.norm(dim=-1).cpu()[mask]) for name,g in gradients.items()},directions={})
                        for name,v in directions.items():r['directions'][name]={'gap_delta_m':stats(v['gap_delta'][mask]),
                            'fraction_gap_decreased':float((v['gap_delta'][mask]<-1e-7).double().mean()),
                            'weighted_cue_delta':stats(v['cue_delta'][mask]),'total_reward_delta':stats(v['total_delta'][mask])}
                    item['subsets'][label]=r
                result['episodes'].append(item)
            if max_fk_error>2e-5:raise ValueError('Torch/native EEF geometry differs')
            result['max_torch_native_eef_difference_m']=max_fk_error
            for name in names:
                for key,value in getattr(owner,name).state_dict().items():
                    if not torch.equal(value.cpu(),saved['models'][name][key]):raise ValueError('Modified saved model')
            if any(owner.learning_safety.steps.values()):raise ValueError('Unexpected optimization')
            (args.output/'contact_directions.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            print(json.dumps({'episodes':len(result['episodes']),'max_fk_difference_m':max_fk_error,'optimizer_updates':0,'physical_steps':0}))
        finally:owner.close()


if __name__=='__main__':main()
