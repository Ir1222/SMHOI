"""Raw production BPTT gradients on fixed observed phase starts; no training."""
import argparse
from dataclasses import fields
import json
from pathlib import Path

import torch

from diagnose_actor_gradient_sources import CaptureStep
from supermimic.hoi.imagination import HOIStartBatch
from supermimic.hoi.play import PlayConfig, load_play_source, validate_play_identity
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard, finite
from supermimic.imagination.policy_trainer import frozen_parameters


def phase_starts(ep,owner,lo,hi,count,seed):
    rows=ep['transitions'];indices=torch.arange(max(lo,0),min(hi,len(rows)))
    if not len(indices):raise ValueError('Requested phase was not observed')
    indices=indices[torch.randperm(len(indices),generator=torch.Generator().manual_seed(seed))[:count]]
    histories=(indices[None]+torch.arange(-9,1)[:,None]).clamp_min(0)
    states=torch.stack([r['state'] for r in rows]);actions=torch.stack([r['previous_clean_action'] for r in rows])
    xis=torch.stack([r['xi'] for r in rows]);frame=indices.to(owner.device);clip=torch.zeros_like(frame)
    provenance={'episode_start_frame':clip} if 'episode_start_frame' in {f.name for f in fields(HOIStartBatch)} else {}
    start=HOIStartBatch(state=states[indices].to(owner.device),xi=xis[indices].to(owner.device),frame=frame,
        prev_action=actions[indices].to(owner.device),hist_states=states[histories].to(owner.device),
        hist_actions=actions[histories].to(owner.device),clip_id=clip,local_frame=frame,global_frame=frame,
        reference_sha256=owner.recorder.registry.hashes(clip),env_id=clip,episode_id=clip,**provenance)
    return start,indices


def gradients(owner,start):
    trainer=owner.policy_trainer;original=trainer.step_fn;capture=CaptureStep(original);trainer.step_fn=capture
    try:
        with frozen_parameters(owner.wm,owner.critic):
            _,objective,ro,_,_=trainer.actor_loss(start)
            parts={name:objective.new_zeros(()) for name in capture.term_names}
            if len(capture.terms)!=owner.cfg.policy_trainer.horizon:raise ValueError('Incomplete production capture')
            for step,terms in enumerate(capture.terms):
                ids=ro.valid[step].nonzero().squeeze(-1)
                weight=owner.cfg.policy_trainer.gamma**step*ro.survival[step,ids]/len(start.frame)
                for column,name in enumerate(parts):parts[name]=parts[name]+(terms[column]*weight).sum()
            immediate=sum(parts.values())
            expected=(owner.cfg.policy_trainer.gamma**torch.arange(len(ro.rewards),device=owner.device)[:,None]*
                      torch.where(ro.valid,ro.survival[:-1]*ro.rewards,0)).sum(0).mean()
            torch.testing.assert_close(immediate,expected,atol=2e-6,rtol=2e-6)
            parts.update(immediate=immediate,bootstrap=objective-immediate,total=objective)
            parameters=list(owner.policy.parameters());vectors={};result={}
            for i,(name,value) in enumerate(parts.items()):
                owner.policy.zero_grad(set_to_none=True);value.backward(retain_graph=True)
                vector=torch.cat([(p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)).flatten() for p in parameters])
                finite('Observed-phase Actor gradient',vector)
                vectors[name]=vector
                result[name]={'objective':float(value.detach()),'gradient_l2':float(vector.double().norm())}
            primary=tuple(capture.term_names)+('bootstrap',)
            residual=(vectors['total']-sum(vectors[k] for k in primary)).norm()/vectors['total'].norm().clamp_min(1e-12)
            owner.policy.zero_grad(set_to_none=True);objective.backward()
            repeated=torch.cat([(p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)).flatten() for p in parameters])
            finite('Repeated total Actor gradient',repeated)
            repeat_error=(repeated-vectors['total']).norm()/vectors['total'].norm().clamp_min(1e-12)
            grouped_error=(vectors['total']-vectors['immediate']-vectors['bootstrap']).norm()/vectors['total'].norm().clamp_min(1e-12)
            keys=['motion_global_root_pos','motion_global_root_ori','box_pos','box_ori','immediate','bootstrap','total']
            cos={a:{b:float(torch.dot(vectors[a],vectors[b])/(vectors[a].norm()*vectors[b].norm()).clamp_min(1e-20)) for b in keys} for a in keys}
            return {'components':result,'cosine':cos,'gradient_sum_relative_l2_error':float(residual),
                    'immediate_plus_bootstrap_relative_l2_error':float(grouped_error),
                    'repeated_total_gradient_relative_l2_error':float(repeat_error),
                    'additivity_within_1e_minus4':float(residual)<=1e-4,
                    'numerical_scope':'Actual GPU backward residuals retained; repeated total quantifies one self-repeat, not a statistical noise bound.'}
    finally:
        trainer.step_fn=original;owner.policy.zero_grad(set_to_none=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--evaluation',type=Path,required=True,help='Common source of observed starts, with its own bound checkpoint')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--phases',nargs='+',choices=['carry','place','return'],default=['carry','place','return'])
    p.add_argument('--ieee-matmul-check',action='store_true',help='Diagnostic-only precision check; changes this process, not training')
    p.add_argument('--seed',type=int,default=20261117);args=p.parse_args()
    if args.batch_size<1:p.error('Positive phase batch required')
    cfg,saved=load_play_source(PlayConfig(args.checkpoint,args.output/'runtime'))
    if cfg.policy_trainer.history!=10:raise ValueError('This recorded-history probe requires the native 10-frame contract')
    model_names=('wm','policy','critic')+(('target_critic',) if cfg.stability.target_critic_tau is not None else ())
    if any(name not in saved['models'] for name in model_names):
        raise ValueError('Checkpoint is missing the configured diagnostic model state')
    report=json.loads(args.evaluation.read_text())
    payload=torch.load(args.evaluation.with_name('trajectories.pt'),map_location='cpu',weights_only=True)
    if report.get('dataset_role','evaluation')!='evaluation' or payload.get('dataset_role','evaluation')!='evaluation':
        raise ValueError('Expected diagnostic evaluation data')
    origin=torch.load(report['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    if sha256(Path(report['checkpoint']))!=report['checkpoint_sha256'] or payload['source_checkpoint_sha256']!=report['checkpoint_sha256']:
        raise ValueError('Common trajectory/checkpoint provenance differs')
    for key in saved['identity'].keys()-{'code_sha256','policy_schema','native_model'}:
        if saved['identity'][key]!=origin['identity'][key]:raise ValueError('Common physical identity differs: '+key)
    for key in ('reward','world_model','policy','critic'):
        if saved['config'][key]!=origin['config'][key]:raise ValueError('Common model contract differs: '+key)
    if payload['reference_sha256']!=saved['identity']['reference_sha256']:raise ValueError('Reference differs')
    episodes=[e for e in payload['episodes'] if e['start_frame']==0]
    if len(episodes)!=1:raise ValueError('Expected exactly one frame0 trajectory')
    args.output.mkdir(parents=True,exist_ok=False)
    result={'checkpoint':str(args.checkpoint),'checkpoint_sha256':sha256(args.checkpoint),
        'common_evaluation':str(args.evaluation),'evaluation_sha256':sha256(args.evaluation),
        'trajectory_sha256':sha256(args.evaluation.with_name('trajectories.pt')),'seed':args.seed,
        'remaining_time':cfg.stability.critic_remaining_time,
        'target_critic_tau':cfg.stability.target_critic_tau,
        'actor_value_network':'target_critic' if cfg.stability.actor_use_target_critic else 'critic',
        'physical_steps':0,'optimizer_updates':0,'phases':{},
        'scope':'Identical observed state/history indices when source and seed match; each model supplies its own imagined dynamics. '
                'Raw ascent gradients before clipping/Adam; includes survival derivatives. Not physical control efficacy or causal training evidence.'}
    with SolverGuard() as guard:
        owner=HOITrainer(cfg,guard)
        try:
            validate_play_identity(saved,owner.identity)
            original_matmul=torch.backends.cuda.matmul.fp32_precision
            if args.ieee_matmul_check:torch.backends.cuda.matmul.fp32_precision='ieee'
            result['numerics']={'dtype':str(next(owner.policy.parameters()).dtype),
                'original_cuda_matmul_fp32_precision':original_matmul,
                'cuda_matmul_fp32_precision':torch.backends.cuda.matmul.fp32_precision,
                'diagnostic_precision_override':args.ieee_matmul_check}
            for name in model_names:
                getattr(owner,name).load_state_dict(saved['models'][name],strict=True);getattr(owner,name).eval()
            for name,(lo,hi) in {'carry':(260,490),'place':(490,550),'return':(620,789)}.items():
                if name not in args.phases:continue
                start,indices=phase_starts(episodes[0],owner,lo,hi,args.batch_size,args.seed)
                result['phases'][name]={'observed_row_indices':indices.tolist(),**gradients(owner,start)}
            for name in model_names:
                for key,value in getattr(owner,name).state_dict().items():
                    if not torch.equal(value.cpu(),saved['models'][name][key]):raise ValueError('Probe modified model state')
            if any(owner.learning_safety.steps.values()):raise ValueError('Probe performed optimizer updates')
            (args.output/'phase_gradients.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            print(json.dumps({'output':str(args.output),'physical_steps':0,'optimizer_updates':0}))
        finally:owner.close()


if __name__=='__main__':main()
