"""Same-state H16 value/reward decomposition; no native steps or optimization."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from supermimic.hoi.imagination import HOIStartBatch
from supermimic.hoi.play import PlayConfig,load_play_source,validate_play_identity
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard
from supermimic.imagination.rollout import imagine
from supermimic.imagination.objective import policy_objective
from probe_native_action_response import PHASES,stats
from probe_actor_update_response import assert_tree_equal


class ObservedInitialHistory:
    def __init__(self,base,history):self.base,self.history,self.calls=base,history,0
    def observation(self,state,action,xi):
        if self.calls<10:
            result=self.history[self.calls];self.calls+=1;return result
        return self.base.observation(state,action,xi)
    def add_noise(self,value,enabled):
        if enabled:raise ValueError('Only recorded initial noise and clean future observations allowed')
        return value
    def flatten_history(self,history):return self.base.flatten_history(history)


class InitialPolicyInput:
    def __init__(self,policy,observation,goal):self.policy,self.observation,self.goal,self.calls=policy,observation,goal,0
    def __call__(self,observation,goal):
        if self.calls==0:
            torch.testing.assert_close(observation,self.observation,rtol=0,atol=1e-6)
            goal=self.goal
        self.calls+=1
        return self.policy(observation,goal)


def observed_return(branch,gamma):
    return sum(gamma**t*torch.where(r['valid'],r['reward'],0) for t,r in enumerate(branch['records']))


@torch.no_grad()
def analyze(owner,context,branch):
    dev=owner.device;initial={k:v.to(dev) for k,v in context['initial'].items()}
    history={k:v.to(dev) for k,v in context['history'].items()};clip=initial['clip'];frame=initial['frame'];n=len(frame)
    start=HOIStartBatch(state=initial['state'],xi=initial['xi'],frame=frame,prev_action=initial['previous_action'],
        hist_states=history['history_states'],hist_actions=history['history_actions'],clip_id=clip,local_frame=frame,
        global_frame=owner.recorder.registry.global_frames(clip,frame),reference_sha256=owner.recorder.registry.hashes(clip),
        env_id=torch.arange(n,device=dev),episode_id=torch.zeros_like(frame))
    trainer=owner.policy_trainer;cfg=trainer.cfg;gamma=cfg.gamma
    adapter=ObservedInitialHistory(trainer.observation_adapter,history['history_observations'])
    actor=InitialPolicyInput(owner.policy,initial['policy_observation'],initial['goal'])
    ro=imagine(owner.wm,actor,trainer.lib,start,16,cfg.future_frames,obs_noise=False,step_fn=trainer.step_fn,
        anchor_obs=cfg.anchor_obs,context=trainer.rollout_context_factory(start,16),observation_adapter=adapter,
        object_goal_builder=trainer.object_goal_builder)
    first_error=float((ro.actions[0].cpu()-branch['records'][0]['action']).abs().max())
    if first_error>2e-5:raise ValueError('First action does not match native branch')
    discount=gamma**torch.arange(16,device=dev,dtype=ro.rewards.dtype)
    predicted_immediate=(discount[:,None]*torch.where(ro.valid,ro.survival[:-1]*ro.rewards,0)).sum(0)
    feat,goals,roots=trainer._critic_inputs(ro);xi=owner.wm.spec.normalize_xi(start.xi)
    ids=ro.bootstrap.nonzero().squeeze(-1);tail=torch.zeros(n,device=dev)
    if len(ids):tail[ids]=owner.critic(feat[ro.lengths[ids],ids],goals[ro.lengths[ids],ids],xi[ids],roots[ro.lengths[ids],ids])
    predicted_tail=gamma**ro.lengths*ro.survival[ro.lengths,torch.arange(n,device=dev)]*tail
    torch.testing.assert_close((predicted_immediate+predicted_tail).mean(),policy_objective(ro,tail,gamma),rtol=2e-6,atol=2e-6)
    final=branch['records'][-1];native_tail=torch.zeros(n,device=dev)
    eligible=(final['valid']&~final['term']&~final['timeout']).to(dev);ids=eligible.nonzero().squeeze(-1)
    if len(ids):native_tail[ids]=gamma**16*owner.recorder.value(final['state'].to(dev)[ids],final['action'].to(dev)[ids],clip[ids],final['frame'].to(dev)[ids],start.xi[ids])
    # Execute the measured noisy action sequence through WM, with the observed
    # physical terminal mask. This isolates trajectory prediction from feedback.
    state=start.state.clone();open_return=torch.zeros(n,device=dev);prediction_errors={}
    for t,row in enumerate(branch['records']):
        ids=row['valid'].to(dev).nonzero().squeeze(-1)
        action=row['action'].to(dev);executed=action+branch['action_noise'][t].to(dev)
        previous=start.prev_action if t==0 else branch['records'][t-1]['action'].to(dev)
        ref=owner.recorder.registry.gather(clip[ids],row['frame'].to(dev)[ids])
        reached=owner.wm.predict(state[ids],executed[ids],start.xi[ids]);state[ids]=reached
        terms=owner.recorder.reward(reached,action[ids],previous[ids],ref.robot,ref.box)
        open_return[ids]+=gamma**t*terms['total']
        if t+1 in (1,4,8,16):
            delta=state-row['state'].to(dev)
            prediction_errors[str(t+1)]={'valid':row['valid'],'root_xy_m':delta[:,:2].norm(dim=-1).cpu(),'box_position_m':delta[:,71:74].norm(dim=-1).cpu()}
    vectors={'imagined_immediate':predicted_immediate.cpu(),'imagined_tail':predicted_tail.cpu(),
             'native_immediate':observed_return(branch,gamma),'native_critic_tail':native_tail.cpu(),'wm_recorded_action_return':open_return.cpu()}
    return {'vectors':vectors,'open_loop_prediction_errors':prediction_errors,'first_action_max_abs_difference':first_error}


def summary(data,baseline,frames):
    phases={}
    for phase,(lo,hi) in PHASES.items():
        mask=(frames>=lo)&(frames<hi)
        phases[phase]={'worlds':int(mask.sum()),'components':{k:{'value':stats(v[mask]),'change_from_baseline':stats((v-baseline['vectors'][k])[mask])} for k,v in data['vectors'].items()},
            'recorded_action_prediction':{h:{'worlds':int((mask&e['valid']).sum()),'root_xy_m':stats(e['root_xy_m'][mask&e['valid']]),'box_position_m':stats(e['box_position_m'][mask&e['valid']])} for h,e in data['open_loop_prediction_errors'].items()}}
    return phases


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    context=torch.load(a.directory/'native_initial_context.pt',map_location='cpu',weights_only=True)
    cfg,saved=load_play_source(PlayConfig(a.directory/'baseline_evaluation.pt',a.output/'runtime'))
    cfg=replace(cfg,policy_trainer=replace(cfg.policy_trainer,obs_noise=False))
    a.output.mkdir(parents=True,exist_ok=False)
    results={};evidence={}
    with SolverGuard() as guard:
        owner=HOITrainer(cfg,guard)
        try:
            validate_play_identity(saved,owner.identity)
            for name in ('wm','critic'):getattr(owner,name).load_state_dict(saved['models'][name]);getattr(owner,name).eval()
            for label in ('baseline','quarter','full'):
                path=a.directory/(label+'_evaluation.pt');weights=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
                for name in ('wm','critic'):assert_tree_equal(weights['models'][name],saved['models'][name],name)
                owner.policy.load_state_dict(weights['models']['policy']);owner.policy.eval()
                branch_path=a.directory/(label+'_branch.pt');branch=torch.load(branch_path,map_location='cpu',weights_only=True)
                for key,value in context['initial'].items():assert_tree_equal(value,branch['initial'][key],key)
                results[label]=analyze(owner,context,branch)
                for name in ('wm','policy','critic'):assert_tree_equal(getattr(owner,name).state_dict(),weights['models'][name],name)
                evidence[label]={'checkpoint_sha256':sha256(path),'branch_sha256':sha256(branch_path),'first_action_max_abs_difference':results[label]['first_action_max_abs_difference']}
                print(json.dumps({'analyzed':label,'physical_steps':0}),flush=True)
            if any(owner.learning_safety.steps.values()):raise ValueError('Unexpected optimizer step')
            torch.save(results,a.output/'per_world_components.pt')
            report={'source_checkpoint_sha256':context['source_checkpoint_sha256'],'context_sha256':sha256(a.directory/'native_initial_context.pt'),
                'script_sha256':sha256(Path(__file__)),'evidence':evidence,'physical_steps':0,'optimizer_updates':0,
                'phases':{k:summary(v,results['baseline'],context['initial']['frame']) for k,v in results.items()},
                'scope':'Initial physical state/history and first Actor input matched. Imagined future is noise-free with predicted survival; native future has recorded action/observation noise and hard terminals. Recorded-action WM replay uses the exact measured noisy actions and observed terminal masks. Native Critic tail is a prediction, not measured remaining return. No causal gradient or full-task claim.'}
            (a.output/'same_start.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        finally:owner.close()


if __name__=='__main__':main()
