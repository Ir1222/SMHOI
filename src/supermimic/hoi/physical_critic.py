"""Fresh frozen-policy physical returns for an opt-in Critic auxiliary loss."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch.nn import functional as F


@dataclass
class PhysicalCriticCfg:
    weight: float = 0.0
    collect_interval: int = 250  # Actor updates; independent frozen training rollouts.
    starts: tuple[int, ...] = (0, 490)
    batch_size: int = 256
    capacity: int = 4096
    max_age_updates: int = 250

    def validate(self):
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError('Physical Critic weight must be finite and nonnegative')
        if min(self.collect_interval,self.batch_size,self.capacity,self.max_age_updates) < 1:
            raise ValueError('Physical Critic counts must be positive')
        if not self.starts or len(set(self.starts)) != len(self.starts) or min(self.starts)<0 or max(self.starts)>838:
            raise ValueError('Invalid physical Critic collection starts')
        if sum(839-f for f in self.starts) > self.capacity:
            raise ValueError('Physical Critic cache must retain every collected transition')


def observed_returns(rewards, gamma, end_reason):
    if not set(end_reason.split('+')) <= {'clip_end','robot_failure','object_failure'}:
        raise ValueError('MC supervision requires an observed absorbing terminal')
    result=torch.empty_like(rewards); total=rewards.new_zeros(())
    for i in range(len(rewards)-1,-1,-1):
        total=rewards[i]+gamma*total; result[i]=total
    return result


class PhysicalValueCache:
    """Fixed-shape tensors participate in the full native checkpoint contract."""

    def __init__(self,cfg,goal_width,device,dtype=torch.float32,*,feature_width=148):
        self.cfg=cfg
        for name,width in (('features',feature_width),('goals',goal_width),('xi',33),('root',4)):
            setattr(self,name,torch.zeros(cfg.capacity,width,device=device,dtype=dtype))
        self.targets=torch.zeros(cfg.capacity,device=device,dtype=dtype)
        self.count=torch.zeros((),device=device,dtype=torch.long)
        self.actor_update=torch.full((),-1,device=device,dtype=torch.long)
        self.physical_steps=torch.zeros((),device=device,dtype=torch.long)
        self.source_sha256=torch.zeros(32,device=device,dtype=torch.uint8)
        self.provenance=None

    def sample(self,actor_update):
        n=int(self.count)
        if not n or actor_update-int(self.actor_update)>self.cfg.max_age_updates:
            return None
        if actor_update<int(self.actor_update):
            raise ValueError('Physical data cannot come from a future Actor version')
        idx=torch.randint(n,(min(n,self.cfg.batch_size),),device=self.targets.device)
        return tuple(getattr(self,key)[idx] for key in ('features','goals','xi','root')),self.targets[idx]


@torch.no_grad()
def ingest_training_episodes(owner,payload,evaluation,checkpoint_sha,actor_update):
    from supermimic.hoi.policy_features import critic_features, with_remaining_time
    from supermimic.hoi.training_safety import finite
    if payload.get('dataset_role') != 'critic_training' or evaluation.get('dataset_role') != 'critic_training':
        raise ValueError('Validation/test trajectories cannot be used for Critic training')
    if payload['source_checkpoint_sha256'] != checkpoint_sha or evaluation['checkpoint_sha256'] != checkpoint_sha:
        raise ValueError('Physical training trajectory checkpoint mismatch')
    if payload['reference_sha256'] != owner.identity['reference_sha256']:
        raise ValueError('Physical training reference mismatch')
    if any(evaluation['optimizer_updates_during_evaluation'].values()):
        raise ValueError('Collector Actor must remain frozen')
    if evaluation.get('collection_policy') != {'action_noise_std':0.0,'obs_noise':False}:
        raise ValueError('Physical Critic data must use the declared noise-free Actor')
    if evaluation['source_actor_updates'] != actor_update:
        raise ValueError('Collector Actor update counter mismatch')
    states=[]; actions=[]; xis=[]; frames=[]; returns=[]
    for episode,summary in zip(payload['episodes'],evaluation['episodes'],strict=True):
        if episode['start_frame']!=summary['start_frame']:
            raise ValueError('Collector episode alignment differs')
        rows=episode['transitions']
        reward=torch.tensor([float(r['reward']) for r in rows],device=owner.device)
        target=observed_returns(reward,owner.cfg.policy_trainer.gamma,summary['end_reason'])
        states.append(torch.stack([r['state'] for r in rows])); actions.append(torch.stack([r['previous_clean_action'] for r in rows]))
        xis.append(torch.stack([r['xi'] for r in rows]))
        frames.append(torch.arange(episode['start_frame'],episode['start_frame']+len(rows)))
        returns.append(target)
    state=torch.cat(states).to(owner.device); action=torch.cat(actions).to(owner.device)
    xi=torch.cat(xis).to(owner.device); frame=torch.cat(frames).to(owner.device)
    clip=torch.zeros_like(frame); reference=owner.recorder.registry.gather(clip,frame)
    features=critic_features(state,action,reference,owner.wm.spec,owner.wm.support)
    if owner.critic.remaining_time:
        features=with_remaining_time(features,frame,owner.recorder.registry.lengths(clip))
    inputs=(features,
            owner.recorder.goals(clip,frame,state,obs_noise=False),owner.wm.spec.normalize_xi(xi),
            owner.wm.heads.root_error_features(state[:,:71],reference.robot))
    target=torch.cat(returns)
    finite('Physical Critic training inputs',inputs,target)
    cache=owner.physical_value_cache; n=len(target)
    if not 0<n<=cache.cfg.capacity:
        raise ValueError('Physical dataset exceeds declared cache capacity')
    for name,value in zip(('features','goals','xi','root'),inputs):
        tensor=getattr(cache,name); tensor.zero_(); tensor[:n].copy_(value)
    cache.targets.zero_(); cache.targets[:n].copy_(target)
    cache.count.fill_(n); cache.actor_update.fill_(actor_update); cache.physical_steps.add_(n)
    cache.source_sha256.copy_(torch.tensor(list(bytes.fromhex(checkpoint_sha)),device=owner.device,dtype=torch.uint8))
    cache.provenance={'source_checkpoint_sha256':checkpoint_sha,'actor_updates':actor_update,
                      'samples':n,'reference_sha256':payload['reference_sha256'],'dataset_role':'critic_training'}


def validate_cache_checkpoint(tensors,provenance,actor_updates,reference_sha):
    n=int(tensors['count']); source_step=int(tensors['actor_update'])
    if not 0<=n<=len(tensors['targets']) or int(tensors['physical_steps'])<n:
        raise ValueError('Invalid physical Critic cache count')
    if n==0:
        if source_step!=-1 or provenance is not None:
            raise ValueError('Empty physical Critic cache has provenance')
        return
    if not 0<=source_step<=actor_updates:
        raise ValueError('Physical Critic cache comes from a future Actor')
    sha=bytes(tensors['source_sha256'].cpu().tolist()).hex()
    expected={'source_checkpoint_sha256':sha,'actor_updates':source_step,'samples':n,
              'reference_sha256':reference_sha,'dataset_role':'critic_training'}
    if provenance!=expected:
        raise ValueError('Physical Critic cache provenance mismatch')


def physical_auxiliary_loss(trainer):
    owner=getattr(trainer,'stability_owner',None)
    cache=None if owner is None else getattr(owner,'physical_value_cache',None)
    if cache is None:
        return None
    sample=cache.sample(owner.learning_safety.steps['actor'])
    if sample is None:
        return None
    inputs,target=sample
    prediction=trainer.critic(*inputs)
    if trainer.stability.critic_loss=='huber':
        return F.huber_loss(prediction,target,delta=trainer.stability.huber_delta)
    return F.mse_loss(prediction,target)


def collect_if_due(owner):
    """Pause at a complete update boundary; collector never touches training RNG."""
    from supermimic.hoi.reference import REPO, sha256
    from supermimic.hoi.training_checkpoint import save_evaluation_weights
    from supermimic.hoi.training_metrics import append_json
    cache=getattr(owner,'physical_value_cache',None)
    if cache is None:
        return
    step=owner.learning_safety.steps['actor']
    experiment_step=step-owner.cfg.stability.actor_update_offset
    if experiment_step<1 or (int(cache.count)>0 and step-int(cache.actor_update)<cache.cfg.collect_interval
                             and experiment_step%cache.cfg.collect_interval!=0):
        return
    directory=owner.log_dir/'critic_collection'; directory.mkdir(exist_ok=True)
    checkpoint=owner.log_dir/f'hoi_eval_actor_{step:07d}.pt'
    if not checkpoint.exists():
        checkpoint=directory/f'actor_{step:07d}.pt'
        save_evaluation_weights(owner,checkpoint)
    output=directory/f'rollout_{step:07d}'
    source=Path(__file__).resolve().parents[3]
    command=[sys.executable,str(REPO/'scripts/hoi/run_source_snapshot.py'),'--source',str(source),
             '--script',str(source/'scripts/hoi/evaluate_suite.py'),'--checkpoint',str(checkpoint.resolve()),
             '--output',str(output.resolve()),'--starts',*(str(f) for f in cache.cfg.starts),
             '--seed',str(730000+owner.cfg.seed*100000+step),'--dataset-role','critic_training']
    env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl'); env.pop('PYTHONPATH',None)
    started=time.monotonic()
    try:
        with (directory/f'collector_{step:07d}.log').open('x') as log:
            child=subprocess.run(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
        if child.returncode:
            raise RuntimeError(f'Physical Critic collector failed; see {directory}')
        evaluation=json.loads((output/'evaluation.json').read_text())
        payload=torch.load(output/'trajectories.pt',map_location='cpu',weights_only=True)
        ingest_training_episodes(owner,payload,evaluation,sha256(checkpoint),step)
    except BaseException:
        # Timeout, process launch, identity and data failures all occur after a
        # complete optimizer/control boundary. Preserve it before stopping.
        owner.save()
        raise
    append_json(owner.log_dir/'physical_critic.jsonl',{
        **cache.provenance,'iteration':owner.iteration,'seconds':time.monotonic()-started,
        'total_extra_physical_steps':int(cache.physical_steps),'output':str(output),
        'scope':'fresh frozen-policy training episodes; not validation/test data',
    })
