"""One-step native response to a frozen WM's preferred local action direction.

This is a local finite intervention, not an H16 Actor gradient or task score.
Every branch restores the same complete native state; no optimizer is stepped.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch

from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard, finite
from supermimic.imagination.policy_trainer import frozen_parameters

EPSILONS=(.01,.05)
PHASES={'all':(0,839),'approach':(0,260),'carry':(260,490),'place':(490,550),
        'release':(550,620),'return':(620,839)}


def state_reward(terms):
    """Keep all state-dependent production terms, remove only direct action rate."""
    return terms['total']-terms['action_rate_l2']


def normalized_ascent(objective,template):
    delta=torch.zeros_like(template,requires_grad=True)
    score=objective(delta)
    if score.shape!=template.shape[:-1]:raise ValueError('One separate score per world required')
    score.sum().backward()
    gradient=delta.grad
    if gradient is None:raise ValueError('No action dependency in diagnostic objective')
    finite('native response gradient',score,gradient)
    norm=gradient.norm(dim=-1)
    direction=torch.where(norm[...,None]>1e-12,gradient/norm[...,None].clamp_min(1e-12),torch.zeros_like(gradient))
    return direction.detach(),norm.detach(),score.detach()


def stats(value):
    value=value.detach().double().flatten()
    if not value.numel():return None
    return {'mean':float(value.mean()),'p05':float(value.quantile(.05)),
            'p50':float(value.quantile(.5)),'p95':float(value.quantile(.95)),
            'min':float(value.min()),'max':float(value.max())}


def response_stats(predicted,native,repeat_difference,mask):
    p,n,r=predicted[mask],native[mask],repeat_difference[mask]
    floor=2*r.abs()+1e-7
    resolved=(n.abs()>floor)&(p.abs()>1e-7)
    same=(p.sign()==n.sign())
    return {'worlds':len(p),'predicted_plus_minus':stats(p),'native_plus_minus':stats(n),
        'baseline_repeat_difference':stats(r),'all_sign_agreement':float(same.double().mean()) if len(p) else None,
        'resolved_worlds':int(resolved.sum()),
        'resolved_sign_agreement':float(same[resolved].double().mean()) if resolved.any() else None,
        'scope':'Descriptive finite response and one repeat; not independent samples or a confidence bound.'}


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def assert_models_unchanged(owner,saved):
    for name,values in saved['models'].items():
        for key,value in getattr(owner,name).state_dict().items():
            if not torch.equal(value.cpu(),values[key]):raise ValueError('Probe changed model '+name+'/'+key)
    if owner.learning_safety.steps!=saved['optimizer_steps']:
        raise ValueError('Probe changed optimizer update counters')


@torch.no_grad()
def native_branch(owner,saved,clean=None,expected=None,step_rng=None):
    ck.restore(owner,saved)
    observation,_=owner.env.reset()
    recorder=owner.recorder
    initial={name:getattr(recorder,name).detach().cpu().clone() for name in ('state','xi','previous_action','clip','frame')}
    history={name:tensor_sha(getattr(recorder,name)) for name in ('history_states','history_actions','history_observations')}
    if expected is not None:
        for key,value in initial.items():
            if not torch.equal(value,expected['initial'][key]):raise ValueError('Initial native mismatch: '+key)
        if history!=expected['history_sha256']:raise ValueError('Initial histories differ')
    action=owner.act(observation) if clean is None else clean.to(owner.device)
    action=action.detach().clone()
    if step_rng is not None:ck.restore_rng(step_rng)
    rng=ck.rng_state()
    _,_,terminated,timeout,_=owner.env.step(action)
    last=recorder.last
    if not torch.equal(last['frame'].cpu(),initial['frame']):raise ValueError('Recorded transition frame differs')
    if not torch.equal(last['state'].cpu(),initial['state']):raise ValueError('Recorded pre-state differs')
    clip=initial['clip'].to(owner.device);frame=initial['frame'].to(owner.device)
    ref=recorder.registry.gather(clip,frame+1)
    previous=initial['previous_action'].to(owner.device)
    terms=recorder.reward(last['next_state'],action,previous,ref.robot,ref.box)
    error=float((terms['total']-last['reward']).abs().max())
    torch.testing.assert_close(terms['total'],last['reward'],rtol=2e-5,atol=2e-6)
    from supermimic.hoi.contact_validation import actual_contact
    from supermimic.hoi.training_scene import CALIBRATION
    calibration=json.loads(CALIBRATION.read_text())
    ids=torch.arange(owner.env.num_envs,device=owner.device)
    force=owner.buffer.fields['force_raw_world'][ids,last['row']].cpu().numpy()
    contact=actual_contact(force,calibration['thresholds_N_LR'],calibration['occupancy_cutoffs_LR'])
    result={'initial':initial,'history_sha256':history,'step_rng':rng,'clean_action':action.cpu(),
        'executed_action':last['executed_action'].cpu().clone(),'next_state':last['next_state'].cpu().clone(),
        'reward':last['reward'].cpu().clone(),'state_reward':state_reward(terms).cpu(),
        'physical_failure':owner.buffer.fields['physical_failure'][ids,last['row']].cpu().clone(),
        'terminated':terminated.cpu().clone(),'timeout':timeout.cpu().clone(),
        'bilateral_contact':torch.from_numpy(contact['bilateral']),
        'desired_contact':ref.box.contact.cpu().clone(),'reward_reconstruction_max_abs_error':error}
    assert_models_unchanged(owner,saved)
    return result


def predicted(owner,initial,clean,executed,delta):
    device=owner.device
    state=initial['state'].to(device);xi=initial['xi'].to(device)
    ref=owner.recorder.registry.gather(initial['clip'].to(device),initial['frame'].to(device)+1)
    reached=owner.wm.predict(state,executed.to(device)+delta,xi)
    terms=owner.recorder.reward(reached,clean.to(device)+delta,initial['previous_action'].to(device),ref.robot,ref.box)
    return reached,state_reward(terms)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    # Reuses the checked lossless archive loader; no original checkpoint edit.
    from probe_teacher_actions import checkpoint
    args.output.mkdir(parents=True,exist_ok=False)
    with checkpoint(args.checkpoint) as (saved,source_sha):
        cfg=_restore_config(HOITrainConfig(),saved['config'])
        if cfg.env.num_envs!=4096:raise ValueError('This declared diagnostic requires4096 saved worlds')
        cfg=replace(cfg,log_root=args.output,run_name='runtime',resume=None)
        with SolverGuard() as guard:
            owner=HOITrainer(cfg,guard)
            try:
                for name in saved['models']:getattr(owner,name).eval()
                branches={}
                base=native_branch(owner,saved);branches['baseline']=base
                torch.save(base,args.output/'baseline.pt')
                repeat=native_branch(owner,saved,base['clean_action'],base,base['step_rng'])
                branches['baseline_repeat']=repeat;torch.save(repeat,args.output/'baseline_repeat.pt')
                initial=base['initial'];clean=base['clean_action'];executed=base['executed_action']
                with frozen_parameters(owner.wm):
                    direction,norm,predicted_base=normalized_ascent(
                        lambda delta:predicted(owner,initial,clean,executed,delta)[1],clean.to(owner.device))
                assert_models_unchanged(owner,saved)
                direction=direction.cpu();norm=norm.cpu();prediction={}
                with torch.no_grad():
                    for eps in EPSILONS:
                        for sign,label in ((1.,'plus'),(-1.,'minus')):
                            name=f'{label}_{eps:g}';delta=sign*eps*direction
                            branch=native_branch(owner,saved,clean+delta,base,base['step_rng'])
                            branches[name]=branch
                            reached,reward=predicted(owner,initial,clean,executed,delta.to(owner.device))
                            prediction[name]={'next_state':reached.cpu(),'state_reward':reward.cpu()}
                            torch.save(branch,args.output/(name+'.pt'))
                            print(json.dumps({'branch':name,'native_vector_steps':1}),flush=True)
                    zero=torch.zeros_like(clean,device=owner.device)
                    baseline_state,_=predicted(owner,initial,clean,executed,zero)
                torch.save({'direction':direction,'gradient_norm':norm,'predicted_base':predicted_base.cpu(),
                            'branches':prediction},args.output/'model_predictions.pt')
                noise=executed-clean
                noise_error={name:float(((b['executed_action']-b['clean_action'])-noise).abs().max()) for name,b in branches.items()}
                if max(noise_error.values())>1e-6:raise ValueError('Native action noise did not match')
                frame=initial['frame'];repeat_error=repeat['state_reward']-base['state_reward'];phases={}
                for name,(lo,hi) in PHASES.items():
                    mask=(frame>=lo)&(frame<hi)
                    phases[name]={'worlds':int(mask.sum()),'gradient_norm':stats(norm[mask]),'responses':{},
                        'baseline_box_prediction_error_m':stats((baseline_state.cpu()[mask,71:74]-base['next_state'][mask,71:74]).norm(dim=-1)),
                        'baseline_root_xy_prediction_error_m':stats((baseline_state.cpu()[mask,:2]-base['next_state'][mask,:2]).norm(dim=-1)),
                        'native_branches':{label:{'physical_failures':int(b['physical_failure'][mask].sum()),
                            'terminations':int(b['terminated'][mask].sum()),'timeouts':int(b['timeout'][mask].sum()),
                            'bilateral_contacts':int(b['bilateral_contact'][mask].sum())} for label,b in branches.items()}}
                    for eps in EPSILONS:
                        plus,minus=f'plus_{eps:g}',f'minus_{eps:g}'
                        model_delta=prediction[plus]['state_reward']-prediction[minus]['state_reward']
                        native_delta=branches[plus]['state_reward']-branches[minus]['state_reward']
                        phases[name]['responses'][str(eps)]={**response_stats(model_delta,native_delta,repeat_error,mask),
                            'analytic_linear_plus_minus':stats(2*eps*norm[mask]),
                            'wm_finite_minus_linear':stats((model_delta-2*eps*norm)[mask])}
                assert_models_unchanged(owner,saved)
                result={'checkpoint':str(args.checkpoint),'restored_checkpoint_sha256':source_sha,
                    'script_sha256':sha256(Path(__file__)),'source_actor_updates':saved['optimizer_steps']['actor'],
                    'physical_vector_steps':len(branches),'physical_environment_transitions':len(branches)*cfg.env.num_envs,
                    'optimizer_updates':0,'models_unchanged_after_each_branch_and_gradient':True,
                    'action_noise_max_difference':noise_error,'action_noise_std':cfg.env.action_noise_std,
                    'reward_reconstruction_max_abs_error':max(b['reward_reconstruction_max_abs_error'] for b in branches.values()),
                    'cuda_matmul_fp32_precision':torch.backends.cuda.matmul.fp32_precision,
                    'epsilons_raw_action_l2':EPSILONS,'phases':phases,'automatic_promotion':False,
                    'scope':'One-step finite action response from saved training states with matched noise; no H16 Actor-parameter gradient or full-task claim. '
                            'Contact is nonsmooth; one baseline repeat does not establish a confidence interval. Direct action-rate penalty removed from both objectives; all failures retained.'}
                assert result['physical_environment_transitions']==24576
                (args.output/'action_response.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
                print(json.dumps({'output':str(args.output),'physical_steps':24576,'optimizer_updates':0}),flush=True)
            finally:owner.close()


if __name__=='__main__':main()
