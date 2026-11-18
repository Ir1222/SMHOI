"""Physical response to one conditional, production-form Actor Adam proposal.

No learned-model or model-free policy algorithm is introduced. The proposal is
rolled back before native branches. Fractional parameter steps are diagnostic
interventions, never resumable partial Adam states.
"""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import torch

from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.contact_validation import actual_contact
from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard, finite
from supermimic.hoi.training_scene import CALIBRATION
from supermimic.imagination.policy_trainer import frozen_parameters
from supermimic.training.distributed import allreduce_grads

from probe_native_action_response import PHASES, stats, tensor_sha

SCALES={'baseline':0.,'baseline_repeat':0.,'quarter':.25,'full':1.}
HORIZONS=(1,4,8,16)


def assert_tree_equal(actual,expected,where='root'):
    if isinstance(expected,torch.Tensor):
        if not isinstance(actual,torch.Tensor) or not torch.equal(actual.detach().cpu(),expected.cpu()):
            raise ValueError('Changed tensor '+where)
    elif isinstance(expected,dict):
        if actual.keys()!=expected.keys():raise ValueError('Changed keys '+where)
        for key,value in expected.items():assert_tree_equal(actual[key],value,where+'/'+str(key))
    elif isinstance(expected,(list,tuple)):
        if len(actual)!=len(expected):raise ValueError('Changed length '+where)
        for i,(a,b) in enumerate(zip(actual,expected)):assert_tree_equal(a,b,where+'/'+str(i))
    elif actual!=expected:raise ValueError('Changed value '+where)


def interpolate_policy(original,proposed,parameter_names,scale):
    if not 0<=scale<=1:raise ValueError('Scale must be in [0,1]')
    if original.keys()!=proposed.keys():raise ValueError('Policy schema changed')
    result={}
    for key,value in original.items():
        if key not in parameter_names:
            assert_tree_equal(proposed[key],value,'fixed_buffer/'+key)
            result[key]=value.clone()
        elif scale==0:result[key]=value.clone()
        elif scale==1:result[key]=proposed[key].clone()
        else:result[key]=value+scale*(proposed[key]-value)
    return result


def assert_restored(owner,saved,policy=None):
    for name,expected in saved['models'].items():
        assert_tree_equal(getattr(owner,name).state_dict(),policy if name=='policy' and policy is not None else expected,'model/'+name)
    for name,opt in ck.optimizers(owner).items():
        assert_tree_equal(opt.state_dict(),saved['optimizers'][name],'optimizer/'+name)
    if owner.learning_safety.steps!=saved['optimizer_steps']:raise ValueError('Optimizer counters differ')


def propose(owner,saved,out):
    ck.restore(owner,saved)
    trainer=owner.policy_trainer;cfg=trainer.cfg
    # Adam's non-capturable CPU step tensors can alias load_state_dict input.
    # Clone the optimizer payload before stepping; the mmap source stays intact.
    trainer.opt.load_state_dict(ck.cpu_tree(saved['optimizers']['actor']))
    start=owner.buffer.sample_starts(cfg.batch_size,cfg.history)
    imagination_rng=ck.rng_state()
    torch.save({'start':ck.cpu_tree(vars(start)),'imagination_rng':imagination_rng},out/'sampled_actor_batch.pt')
    with frozen_parameters(owner.wm,owner.critic):
        loss,J,ro,inputs,xi=trainer.actor_loss(start)
        finite('Conditional Actor proposal',loss,ro.rewards,ro.actions)
        trainer.opt.zero_grad(set_to_none=True);loss.backward();allreduce_grads(owner.policy)
        norm=torch.nn.utils.clip_grad_norm_(owner.policy.parameters(),cfg.grad_clip_norm)
        finite('Conditional Actor proposal gradient',norm)
        torch.nn.utils.clip_grad_value_(owner.policy.parameters(),cfg.grad_clip_value)
        trainer.opt.step()
    proposed=ck.cpu_tree(owner.policy.state_dict())
    expected=dict(saved['optimizer_steps']);expected['actor']+=1
    if owner.learning_safety.steps!=expected:raise ValueError('Expected exactly one scratch Actor step')
    for name in saved['models'].keys()-{'policy'}:
        assert_tree_equal(getattr(owner,name).state_dict(),saved['models'][name],name)
    metadata={'objective_before':float(J.detach()),'loss_before':float(loss.detach()),
              'gradient_norm_before_clipping':float(norm),'actor_lr':trainer.opt.param_groups[0]['lr'],
              'batch_size':cfg.batch_size,'imagination_horizon':cfg.horizon,
              'tentative_actor_optimizer_steps':1,'tentative_wm_critic_steps':0,
              'conditional_scope':'Saved WM/Critic and Replay. No preceding WM update or new collection; not the next entire alternating training cycle.'}
    del loss,J,ro,inputs,xi
    ck.restore(owner,saved);assert_restored(owner,saved)
    names=set(dict(owner.policy.named_parameters()))
    policies={label:interpolate_policy(saved['models']['policy'],proposed,names,scale) for label,scale in SCALES.items()}
    with torch.no_grad():
        for label in ('baseline','quarter','full'):
            owner.policy.load_state_dict(policies[label]);ck.restore_rng(imagination_rng)
            loss,J,ro,inputs,xi=trainer.actor_loss(start)
            finite('Candidate imagined score',J)
            metadata[label]={'same_batch_imagined_objective':float(J),'same_batch_objective_change':float(J)-metadata['objective_before']}
            del loss,J,ro,inputs,xi
    ck.restore(owner,saved);assert_restored(owner,saved)
    torch.save({'original':saved['models']['policy'],'proposed':proposed,'parameter_names':sorted(names),'metadata':metadata},out/'actor_proposal.pt')
    return policies,metadata


@torch.no_grad()
def native(owner,saved,policy,calibration,baseline=None):
    ck.restore(owner,saved);owner.policy.load_state_dict(policy);observation,_=owner.env.reset()
    r=owner.recorder
    initial={k:getattr(r,k).cpu().clone() for k in ('state','xi','frame','clip','previous_action')}
    initial.update(policy_observation=observation['policy'].cpu().clone(),goal=observation['goal'].cpu().clone())
    history={k:tensor_sha(getattr(r,k)) for k in ('history_states','history_actions','history_observations')}
    goal_difference=0.
    if baseline is not None:
        for key in initial.keys()-{'goal'}:assert_tree_equal(initial[key],baseline['initial'][key],'initial/'+key)
        if history!=baseline['history_sha256']:raise ValueError('Initial histories differ')
        goal_difference=float((initial['goal']-baseline['initial']['goal']).abs().max())
        if goal_difference>1e-5:raise ValueError('Recomputed initial goal differs')
        observation['goal']=baseline['initial']['goal'].to(owner.device)
        initial['goal']=baseline['initial']['goal'].clone()
    alive=torch.ones(owner.env.num_envs,dtype=torch.bool,device=owner.device)
    ids=torch.arange(owner.env.num_envs,device=owner.device);records=[];draws=[];noises=[]
    for t in range(16):
        action=owner.act(observation)
        if baseline is not None:ck.restore_rng(baseline['step_rng'][t])
        draws.append(ck.rng_state());valid=alive.clone()
        observation,_,term,timeout,_=owner.env.step(action)
        last=r.last;ref=r.registry.gather(r.clip,last['frame']+1);state=last['next_state']
        error=owner.wm.heads.root_error_features(state[:,:71],ref.robot)
        contacts=actual_contact(owner.buffer.fields['force_raw_world'][ids,last['row']].cpu().numpy(),calibration['thresholds_N_LR'],calibration['occupancy_cutoffs_LR'])
        records.append({'valid':valid.cpu(),'term':term.cpu().clone(),'timeout':timeout.cpu().clone(),
            'physical_failure':owner.buffer.fields['physical_failure'][ids,last['row']].cpu().clone(),
            'state':state.cpu().clone(),'frame':last['frame'].cpu().clone()+1,
            'root_xy_m':error[:,:2].norm(dim=-1).cpu(),'box_position_m':(state[:,71:74]-ref.box.position).norm(dim=-1).cpu(),
            'reward':last['reward'].cpu().clone(),'bilateral':torch.from_numpy(contacts['bilateral']),
            'desired_contact':ref.box.contact.cpu().clone(),'action':action.cpu().clone()})
        noises.append((last['executed_action']-action).cpu().clone())
        alive &= ~(term|timeout)
    assert_restored(owner,saved,policy)
    return {'initial':initial,'history_sha256':history,'initial_recomputed_goal_max_difference':goal_difference,
            'records':records,'step_rng':draws,'action_noise':torch.stack(noises)}


def expected_bilateral(contact,valid):
    # Production reference has one bilateral-intent bit per world. Accept the
    # explicit two-hand representation too, without reducing the world axis.
    if contact.shape==valid.shape:return contact.bool()
    if contact.shape==(*valid.shape,2):return contact.bool().all(-1)
    raise ValueError('Unexpected contact-intent shape')


def summarize_branch(branch,baseline,gamma):
    frames=baseline['initial']['frame'];result={}
    for phase,(lo,hi) in PHASES.items():
        selected=(frames>=lo)&(frames<hi);phase_result={'worlds':int(selected.sum()),'horizons':{}}
        for horizon in HORIZONS:
            rows=branch['records'][:horizon];base=baseline['records'][:horizon]
            # Sum each original episode up to its own first terminal. Failed
            # branches remain in the return/failure population; no respawn reward.
            own_return=sum(gamma**t*torch.where(x['valid'],x['reward'],0) for t,x in enumerate(rows))
            base_return=sum(gamma**t*torch.where(x['valid'],x['reward'],0) for t,x in enumerate(base))
            common=selected & rows[-1]['valid'] & base[-1]['valid']
            contacts=torch.stack([x['bilateral']&x['valid'] for x in rows])
            desired=torch.stack([expected_bilateral(x['desired_contact'],x['valid'])&x['valid'] for x in rows])
            hits=(contacts&desired)[:,selected].sum();count=desired[:,selected].sum()
            phase_result['horizons'][str(horizon)]={
                'discounted_return_change_all_starts':stats((own_return-base_return)[selected]),
                'physical_failures_all_starts':int(torch.stack([x['physical_failure']&x['valid'] for x in rows])[:,selected].sum()),
                'baseline_physical_failures_all_starts':int(torch.stack([x['physical_failure']&x['valid'] for x in base])[:,selected].sum()),
                'common_reached_worlds':int(common.sum()),
                'root_error_change_common_m':stats((rows[-1]['root_xy_m']-base[-1]['root_xy_m'])[common]),
                'box_error_change_common_m':stats((rows[-1]['box_position_m']-base[-1]['box_position_m'])[common]),
                'bilateral_expected_frames':int(count),'bilateral_contact_recall':float(hits/count) if count else None}
        phase_result['first_action_delta_l2']=stats((branch['records'][0]['action']-baseline['records'][0]['action'])[selected].norm(dim=-1))
        result[phase]=phase_result
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    from probe_teacher_actions import checkpoint
    a.output.mkdir(parents=True,exist_ok=False)
    calibration=json.loads(CALIBRATION.read_text())
    with checkpoint(a.checkpoint) as (saved,source_sha):
        cfg=_restore_config(HOITrainConfig(),saved['config'])
        if cfg.env.num_envs!=4096 or cfg.policy_trainer.horizon!=16:raise ValueError('Declared4096-world H16 diagnostic required')
        cfg=replace(cfg,log_root=a.output,run_name='runtime',resume=None)
        with SolverGuard() as guard:
            owner=HOITrainer(cfg,guard)
            try:
                policies,proposal=propose(owner,saved,a.output)
                branches={}
                for label,policy in policies.items():
                    branches[label]=native(owner,saved,policy,calibration,branches.get('baseline'))
                    torch.save(branches[label],a.output/(label+'_branch.pt'))
                    print(json.dumps({'branch':label,'vector_steps':16}),flush=True)
                baseline=branches['baseline'];noise_error={k:float((b['action_noise']-baseline['action_noise']).abs().max()) for k,b in branches.items()}
                if max(noise_error.values())>2e-6:raise ValueError('Native action noise differs')
                result={'checkpoint':str(a.checkpoint),'source_checkpoint_sha256':source_sha,'script_sha256':sha256(Path(__file__)),
                    'source_actor_updates':saved['optimizer_steps']['actor'],'proposal':proposal,'scales':SCALES,
                    'physical_environment_transitions':262144,'tentative_actor_optimizer_steps':1,'committed_training_optimizer_steps':0,
                    'matched_action_noise_max_difference':noise_error,
                    'branches':{k:summarize_branch(b,baseline,cfg.policy_trainer.gamma) for k,b in branches.items()},
                    'automatic_promotion':False,'scope':'One conditional Adam proposal, short native closed-loop original episodes. No full-task or long-training claim; terminals retained, common reached support reported separately.'}
                ck.restore(owner,saved);assert_restored(owner,saved)
                result['all_models_optimizers_counters_restored']=True
                # Release the temporary3.4GB archive before writing3 evaluation
                # payloads. These artifacts are explicitly diagnostic weights.
                template={'schema':saved['schema'],'features':deepcopy(saved['features']),'artifact_kind':'evaluation weights',
                    'identity':deepcopy(saved['identity']),'config':deepcopy(saved['config']),'models':ck.cpu_tree(saved['models']),
                    'optimizer_steps':deepcopy(saved['optimizer_steps']),'counters':{k:saved['counters'][k] for k in ('iteration','num_updates')},
                    'initialization':deepcopy(saved.get('initialization'))}
                (a.output/'update_response.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            finally:owner.close()
    for label in ('baseline','quarter','full'):
        template['models']['policy']=policies[label]
        template['diagnostic_intervention']={'kind':'fraction of one rolled-back Actor Adam proposal','scale':SCALES[label],
            'source_checkpoint_sha256':source_sha,'committed_training_updates':0,'full_resume_allowed':False}
        path=a.output/(label+'_evaluation.pt')
        with path.open('xb') as f:torch.save(template,f)
    print(json.dumps({'output':str(a.output),'physical_steps':262144,'scratch_actor_steps':1,'committed_steps':0}),flush=True)


if __name__=='__main__':main()
