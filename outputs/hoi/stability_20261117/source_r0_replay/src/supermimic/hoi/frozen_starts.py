"""Opt-in imagined starts from complete, frozen-policy physical training episodes.

Actor learning remains H16 world-model BPTT. These are training states/history,
not policy-gradient targets or held-out evaluation data.
"""
from dataclasses import dataclass,fields
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import torch


@dataclass
class FrozenStartsCfg:
    ratio: float = 0.0
    collect_interval: int = 100
    max_age_updates: int = 100
    capacity: int = 1024

    def validate(self):
        if not math.isfinite(self.ratio) or not 0<=self.ratio<=1:raise ValueError('Frozen start ratio must be in [0,1]')
        if min(self.collect_interval,self.max_age_updates)<1 or self.capacity<839:
            raise ValueError('Frozen starts need positive intervals and capacity for the full839-step episode')


class FrozenStartCache:
    def __init__(self,cfg,device,*,max_episode_steps=840):
        self.cfg=cfg;self.provenance=None;self.max_episode_steps=max_episode_steps
        if max_episode_steps<839:raise ValueError("Frozen frame0 collector requires a full reference episode budget")
        for name,width in [('state',84),('xi',33),('previous_action',29)]:setattr(self,name,torch.zeros(cfg.capacity,width,device=device))
        self.hist_states=torch.zeros(10,cfg.capacity,84,device=device)
        self.hist_actions=torch.zeros(10,cfg.capacity,29,device=device)
        self.frame=torch.zeros(cfg.capacity,dtype=torch.long,device=device)
        for name,initial in [('count',0),('actor_update',-1),('physical_steps',0),('sampled_starts',0)]:
            setattr(self,name,torch.tensor(initial,dtype=torch.long,device=device))
        self.source_sha256=torch.zeros(32,dtype=torch.uint8,device=device)

    def eligible(self,step):
        if not int(self.count):return False
        age=step-int(self.actor_update)
        if age<0:raise ValueError('Frozen starts come from a future Actor')
        return age<=self.cfg.max_age_updates

    def sample(self,n,step,registry):
        from supermimic.hoi.imagination import HOIStartBatch
        if n<1 or not self.eligible(step):raise ValueError('No eligible frozen start batch')
        ids=torch.randint(int(self.count),(n,),device=self.state.device);frame=self.frame[ids];clip=torch.zeros_like(frame)
        self.sampled_starts.add_(n)
        return HOIStartBatch(state=self.state[ids],xi=self.xi[ids],frame=registry.global_frames(clip,frame),
            prev_action=self.previous_action[ids],hist_states=self.hist_states[:,ids],hist_actions=self.hist_actions[:,ids],
            clip_id=clip,local_frame=frame,global_frame=registry.global_frames(clip,frame),reference_sha256=registry.hashes(clip),
            env_id=torch.full_like(frame,-1),episode_id=torch.full_like(frame,int(self.actor_update)),episode_start_frame=clip,
            remaining_steps=self.max_episode_steps-frame)


def concatenate_starts(a,b):
    values={}
    for field in fields(a):
        x,y=getattr(a,field.name),getattr(b,field.name)
        if x is None and y is None:values[field.name]=None
        elif field.name=='episode_start_frame' and (x is None or y is None):
            values[field.name]=torch.cat((torch.full_like(a.frame,-1) if x is None else x,
                                          torch.full_like(b.frame,-1) if y is None else y))
        elif isinstance(x,torch.Tensor) and isinstance(y,torch.Tensor):
            values[field.name]=torch.cat((x,y),dim=1 if field.name in ('hist_states','hist_actions') else 0)
        elif isinstance(x,tuple) and isinstance(y,tuple):values[field.name]=x+y
        else:raise ValueError('Incompatible mixed start field '+field.name)
    return type(a)(**values)


def sample_policy_starts(trainer,buffer):
    owner=getattr(trainer,'stability_owner',None);cache=getattr(owner,'frozen_start_cache',None)
    n=trainer.cfg.batch_size
    trainer.frozen_start_metrics={}
    if cache is None or cache.cfg.ratio==0:return buffer.sample_starts(n,trainer.cfg.history)
    step=owner.learning_safety.steps['actor'];eligible=cache.eligible(step)
    count=int(n*cache.cfg.ratio) if eligible else 0
    trainer.frozen_start_metrics={'frozen_starts/samples':count,'frozen_starts/cache_count':int(cache.count),
        'frozen_starts/source_age':step-int(cache.actor_update) if int(cache.count) else -1,
        'frozen_starts/eligible':int(eligible)}
    if count==0:return buffer.sample_starts(n,trainer.cfg.history)
    # No shuffle: loss averages over starts, temporal history remains causal.
    online=buffer.sample_starts(n-count,trainer.cfg.history) if count<n else None
    physical=cache.sample(count,step,buffer.registry)
    return physical if online is None else concatenate_starts(online,physical)


@torch.no_grad()
def ingest(owner,payload,evaluation,checkpoint_sha,step):
    from supermimic.hoi.training_safety import finite
    if len(checkpoint_sha)!=64 or any(c not in '0123456789abcdef' for c in checkpoint_sha):
        raise ValueError('Invalid frozen source SHA256')
    if payload.get('dataset_role')!='model_training' or evaluation.get('dataset_role')!='model_training':
        raise ValueError('Frozen starts require dedicated model_training data')
    if any(x.get('policy_intervention') or x.get('scenario_manifest_sha256') for x in (payload,evaluation)):
        raise ValueError('Diagnostic/validation data cannot train frozen starts')
    if payload.get('source_checkpoint_sha256')!=checkpoint_sha or evaluation.get('checkpoint_sha256')!=checkpoint_sha:
        raise ValueError('Frozen start checkpoint identity mismatch')
    if payload.get('reference_sha256')!=owner.identity['reference_sha256']:raise ValueError('Frozen start reference mismatch')
    if evaluation.get('source_actor_updates')!=step or step!=owner.learning_safety.steps['actor']:
        raise ValueError('Frozen collector Actor version mismatch')
    if any(evaluation['optimizer_updates_during_evaluation'].values()):raise ValueError('Collector must be frozen')
    if evaluation.get('collection_policy')!={'action_noise_std':0.0,'obs_noise':False}:raise ValueError('Expected noise-free physical training policy')
    if len(payload['episodes'])!=1 or len(evaluation['episodes'])!=1:raise ValueError('One complete frame0 training episode required')
    ep,summary=payload['episodes'][0],evaluation['episodes'][0]
    if ep['start_frame']!=0 or summary['start_frame']!=0 or ep.get('scenario') or summary.get('scenario'):
        raise ValueError('Only unperturbed frame0 training starts are declared')
    reasons=set(summary['end_reason'].split('+'))
    if not reasons or not reasons<={'clip_end','robot_failure','object_failure'}:raise ValueError('Collector did not reach an observed terminal')
    rows=ep['transitions'];n=len(rows);cache=owner.frozen_start_cache
    if not 0<n<=min(839,cache.cfg.capacity) or summary['steps']!=n:raise ValueError('Invalid frozen trajectory length')
    if 'clip_end' in reasons and n!=839:raise ValueError('Premature clip end')
    values={name:torch.stack([r[key] for r in rows]).to(owner.device) for name,key in [('state','state'),('xi','xi'),('previous_action','previous_clean_action')]}
    finite('Frozen physical starts',values)
    if values['state'].shape!=(n,84) or values['xi'].shape!=(n,33) or values['previous_action'].shape!=(n,29):raise ValueError('Invalid frozen feature widths')
    if n>1:
        previous_next=torch.stack([r['next_state'] for r in rows[:-1]]).to(owner.device)
        torch.testing.assert_close(values['state'][1:],previous_next,rtol=0,atol=1e-6)
    indices=(torch.arange(n,device=owner.device)[None]+torch.arange(-9,1,device=owner.device)[:,None]).clamp_min(0)
    for name,value in values.items():getattr(cache,name).zero_();getattr(cache,name)[:n].copy_(value)
    cache.hist_states.zero_();cache.hist_actions.zero_()
    cache.hist_states[:,:n].copy_(values['state'][indices]);cache.hist_actions[:,:n].copy_(values['previous_action'][indices])
    cache.frame.zero_();cache.frame[:n].copy_(torch.arange(n,device=owner.device))
    cache.count.fill_(n);cache.actor_update.fill_(step);cache.physical_steps.add_(n)
    cache.source_sha256.copy_(torch.tensor(list(bytes.fromhex(checkpoint_sha)),device=owner.device,dtype=torch.uint8))
    cache.provenance={'source_checkpoint_sha256':checkpoint_sha,'actor_updates':step,'samples':n,
        'reference_sha256':payload['reference_sha256'],'dataset_role':'model_training','start_frame':0,'end_reason':summary['end_reason']}


def validate_checkpoint(tensors,provenance,step,reference_sha):
    n=int(tensors['count']);source=int(tensors['actor_update'])
    if not 0<=n<=min(839,len(tensors['state'])) or int(tensors['physical_steps'])<n or int(tensors['sampled_starts'])<0:
        raise ValueError('Invalid frozen start counters')
    if not n:
        if source!=-1 or provenance is not None:raise ValueError('Empty frozen start provenance')
        return
    if not 0<=source<=step:raise ValueError('Future frozen start cache')
    if not torch.equal(tensors['frame'][:n],torch.arange(n,device=tensors['frame'].device)):raise ValueError('Frozen start frame sequence differs')
    expected={'source_checkpoint_sha256':bytes(tensors['source_sha256'].cpu().tolist()).hex(),
        'actor_updates':source,'samples':n,'reference_sha256':reference_sha,'dataset_role':'model_training','start_frame':0,
        'end_reason':None if provenance is None else provenance.get('end_reason')}
    reason=expected['end_reason']
    if provenance!=expected or not isinstance(reason,str) or not reason or not set(reason.split('+'))<={'clip_end','robot_failure','object_failure'}:
        raise ValueError('Frozen start provenance mismatch')
    idx=(torch.arange(n,device=tensors['state'].device)[None]+torch.arange(-9,1,device=tensors['state'].device)[:,None]).clamp_min(0)
    if not torch.equal(tensors['hist_states'][:,:n],tensors['state'][idx]) or not torch.equal(tensors['hist_actions'][:,:n],tensors['previous_action'][idx]):
        raise ValueError('Frozen start history is not causal')


def collect_if_due(owner):
    from supermimic.hoi.reference import REPO,sha256
    from supermimic.hoi.training_checkpoint import save_evaluation_weights
    from supermimic.hoi.training_metrics import append_json
    cache=getattr(owner,'frozen_start_cache',None)
    if cache is None:return
    step=owner.learning_safety.steps['actor'];local=step-owner.cfg.stability.actor_update_offset
    if local<1 or (int(cache.count)>0 and step-int(cache.actor_update)<cache.cfg.collect_interval and local%cache.cfg.collect_interval!=0):return
    directory=owner.log_dir/'frozen_start_collection';directory.mkdir(exist_ok=True)
    checkpoint=owner.log_dir/f'hoi_eval_actor_{step:07d}.pt'
    if not checkpoint.exists():checkpoint=directory/f'actor_{step:07d}.pt';save_evaluation_weights(owner,checkpoint)
    output=directory/f'rollout_{step:07d}';source=Path(__file__).resolve().parents[3]
    cmd=[sys.executable,str(REPO/'scripts/hoi/run_source_snapshot.py'),'--source',str(source),'--script',str(source/'scripts/hoi/evaluate_suite.py'),
         '--checkpoint',str(checkpoint.resolve()),'--output',str(output.resolve()),'--starts','0','--seed',str(830000+owner.cfg.seed*100000+step),'--dataset-role','model_training']
    env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None);start=time.monotonic()
    try:
        with (directory/f'collector_{step:07d}.log').open('x') as log:
            child=subprocess.run(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
        if child.returncode:raise RuntimeError('Frozen training collector failed: '+str(directory))
        report=json.loads((output/'evaluation.json').read_text());payload=torch.load(output/'trajectories.pt',map_location='cpu',weights_only=True)
        ingest(owner,payload,report,sha256(checkpoint),step)
    except BaseException:
        owner.save();raise
    append_json(owner.log_dir/'frozen_starts.jsonl',{**cache.provenance,'iteration':owner.iteration,
        'seconds':time.monotonic()-start,'total_extra_physical_steps':int(cache.physical_steps),'output':str(output),
        'scope':'Frozen complete-policy physical training starts; no evaluation/final_test data.'})
