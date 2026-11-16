"""Frozen checkpoint comparisons on common Replay starts; zero optimizer/physics steps."""
import json
from dataclasses import replace
from pathlib import Path

import torch
from supermimic.hoi.play import _restore_config
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard
from supermimic.imagination.policy_trainer import frozen_parameters

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
BASE=ROOT/'logs/hoi_refined_anchor_v2_6h_continuous'

def stats(x):
    x=x.detach().float().reshape(-1).cpu()
    if not x.numel():return None
    return {'n':len(x),'mean':float(x.mean()),'median':float(x.median()),'p99':float(x.quantile(.99)),
            'min':float(x.min()),'max':float(x.max())}

def load(it):return torch.load(BASE/f'hoi_{it:07d}.pt',map_location='cpu',weights_only=True,mmap=True)

@torch.no_grad()
def measure(t,start):
    _,J,ro,inputs,xi=t.policy_trainer.actor_loss(start)
    _,Y,values,targets=t.policy_trainer.critic_batch(ro,xi,inputs)
    gamma=t.cfg.policy_trainer.gamma
    immediate=(gamma**torch.arange(ro.rewards.shape[0],device=t.device)[:,None]*ro.survival[:-1]*ro.rewards).sum(0).mean()
    remaining=839-start.frame
    upper=.18*(1-gamma**remaining)/(.01)
    low=ro.valid & (ro.survival[:-1]<.01)
    return {'J':float(J),'immediate_discounted':float(immediate),'critic_tail':float(J-immediate),
      'tail_fraction_of_J':float((J-immediate)/J),'reward_terms':ro.reward_terms,
      'target':stats(Y),'actions_abs':stats(ro.actions[ro.valid].abs()),
      'survival_H':stats(ro.survival[-1]),'low_survival_valid_rows':int(low.sum()),
      'low_survival_target':stats(targets[low]),'negative_target_below100_count':int((Y < -100).sum()),
      'initial_value':stats(values[0]),'initial_value_upper_bound_violations':int((values[0]>upper+1e-4).sum()),
      'step_state_magnitude':[{'step':s,'jvel_abs':stats(ro.states[s,:,42:71].abs()),
                             'box_velocity_abs':stats(ro.states[s,:,78:81].abs())} for s in [0,8,16]]}

class Capture:
    def __init__(self,fn):self.fn=fn;self.terms=[]
    def __call__(self,*args,**kwargs):
        result=self.fn(*args,**kwargs);self.terms.append(result[2]);return result
    def __getattr__(self,name):return getattr(self.fn,name)

def gradient_parts(t,start):
    original=t.policy_trainer.step_fn;capture=Capture(original);t.policy_trainer.step_fn=capture
    try:
        with frozen_parameters(t.wm,t.critic):
            _,J,ro,_,_=t.policy_trainer.actor_loss(start)
            parts={k:J.new_zeros(()) for k in ['robot','box','proximity','regularization']}
            slices={'robot':slice(0,6),'regularization':slice(6,8),'box':slice(8,12),'proximity':slice(12,13)}
            for i,terms in enumerate(capture.terms):
                ids=ro.valid[i].nonzero().squeeze(-1)
                coef=t.cfg.policy_trainer.gamma**i*ro.survival[i,ids]/len(start.frame)
                for k,s in slices.items():parts[k]=parts[k]+(terms[s].sum(0)*coef).sum()
            parts['immediate']=sum(parts.values());parts['bootstrap']=J-parts['immediate'];parts['total']=J
            parameters=list(t.policy.parameters());gradients={};values={}
            for i,(key,value) in enumerate(parts.items()):
                t.policy.zero_grad(set_to_none=True)
                value.backward(retain_graph=i<len(parts)-1)
                grads=[p.grad.detach().clone() if p.grad is not None else None for p in parameters]
                g=torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x,p in zip(grads,parameters)])
                gradients[key]=g
                values[key]={'objective':float(value.detach()),'gradient_l2':float(g.double().norm())}
            cos={a:{b:float(torch.dot(x,y)/(x.norm()*y.norm()).clamp_min(1e-20)) for b,y in gradients.items()}
                 for a,x in gradients.items()}
            return {'components':values,'gradient_cosine':cos,'batch_size':len(start.frame),
                    'scope':'Raw ascent gradients before clipping/Adam on a fixed common physical Replay batch; not a causal training intervention.'}
    finally:t.policy_trainer.step_fn=original

def main():
    saved=load(10000)
    cfg=_restore_config(HOITrainConfig(),saved['config'])
    dest=OUT/'frozen_runtime_v2'
    cfg=replace(cfg,log_root=dest.parent,run_name=dest.name,resume=BASE/'hoi_0010000.pt',initialize_from=None,check_only=True)
    del saved
    result={'common_start_source_iteration':10000,'optimizer_updates':0,'physical_steps':0,'own_replay':{},'common_replay':{},'gradients':{},'cross_models':[]}
    with SolverGuard() as guard:
        t=HOITrainer(cfg,guard)
        try:
            before=dict(t.learning_safety.steps);torch.manual_seed(20261116)
            common=t.buffer.sample_starts(1024,10);grad_start=t.buffer.sample_starts(256,10)
            for it in [5000,10000,15000,19600]:
                d=load(it)
                for name in ['wm','policy','critic']:
                    getattr(t,name).load_state_dict(d['models'][name]);getattr(t,name).eval()
                result['common_replay'][str(it)]=measure(t,common)
                result['gradients'][str(it)]=gradient_parts(t,grad_start)
                with torch.no_grad():
                    for k,v in d['runtime']['replay'].items():getattr(t.buffer,k).copy_(v)
                    for k,v in d['runtime']['replay_fields'].items():t.buffer.fields[k].copy_(v)
                draws=[];torch.manual_seed(20261116)
                for _ in range(4):draws.append(measure(t,t.buffer.sample_starts(4096,10)))
                result['own_replay'][str(it)]=draws
                (OUT/'frozen_comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
                print('MEASURED',it,'common_J',result['common_replay'][str(it)]['J'],'tail',result['common_replay'][str(it)]['tail_fraction_of_J'],flush=True)
                del d
            models={i:load(i)['models'] for i in [10000,19600]}
            for w in [10000,19600]:
                t.wm.load_state_dict(models[w]['wm'])
                for a in [10000,19600]:
                    t.policy.load_state_dict(models[a]['policy'])
                    for c in [10000,19600]:
                        t.critic.load_state_dict(models[c]['critic'])
                        result['cross_models'].append({'wm':w,'actor':a,'critic':c,'metrics':measure(t,common)})
            assert t.learning_safety.steps==before and t.iteration==10000
            (OUT/'frozen_comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            print('DONE frozen comparisons; zero optimizer/physical steps.',flush=True)
        finally:t.close()

if __name__=='__main__':main()
