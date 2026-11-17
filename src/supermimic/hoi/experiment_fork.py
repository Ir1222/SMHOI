"""Explicit state-preserving experiment fork; ordinary resume remains strict."""

import copy
import json
from pathlib import Path
import random

import numpy as np
import torch

from supermimic.hoi import training_checkpoint as checkpoint
from supermimic.hoi.policy_features import feature_schema, config_feature_schema
from supermimic.hoi.reference import sha256


def reconstruct_reached_frames(sampler, template):
    """Recover an in-flight episode's contiguous reward-frame log on migration."""
    frames = sampler['frame'].to(template.device)
    lengths = sampler['ep_len'].to(template.device)
    if (lengths<0).any() or (lengths>template.shape[1]).any() or (frames<lengths).any():
        raise ValueError('Cannot reconstruct coverage frames from source episode counters')
    time = torch.arange(template.shape[1],device=template.device)[None]
    reached = frames[:,None]-lengths[:,None]+1+time
    return torch.where(time<lengths[:,None],reached,torch.zeros_like(reached)).to(template.dtype)


def validate_fork_config(source,target):
    """Only named learning experiments and operational boundaries may change."""
    fixed=('profile','execution','solver_iterations','env','reward','world_model','policy','critic',
           'data','reset_frames','box_min_height','sampler_g_max','startup')
    for key in fixed:
        if source.get(key)!=target.get(key):
            raise ValueError('Experiment fork changes fixed configuration: '+key)
    if Path(source['reference']).resolve()!=Path(target['reference']).resolve():
        raise ValueError('Experiment fork changes reference path')
    for group,allowed in (('policy_trainer',{'lr','critic_lr'}),('wm_trainer',{'lr'}),
                           ('schedule',{'max_hours','checkpoint_interval','log_interval'})):
        a={k:v for k,v in source[group].items() if k not in allowed}
        b={k:v for k,v in target[group].items() if k not in allowed}
        if a!=b:
            raise ValueError('Experiment fork changes fixed learning contract: '+group)


def fork_training_state(trainer,path):
    saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    from supermimic.hoi.critic_time import source_time_flag, introducing_time, expand_time_weights, expand_time_optimizer
    add_time=introducing_time(saved,trainer.cfg)
    from supermimic.hoi.critic_time import value_parameterization_change
    value_change=value_parameterization_change(saved,trainer.cfg)
    if (saved.get('schema')!=checkpoint.SCHEMA or saved.get('artifact_kind')!='training state'
            or saved.get('features')!=feature_schema(True,source_time_flag(saved)) or not trainer.cfg.env.anchor_obs):
        raise ValueError('Experiment fork requires a full anchor training state')
    current=checkpoint.config_contract(trainer.cfg)
    validate_fork_config(saved['config'],current)
    if trainer.cfg.stability.actor_update_offset!=saved['optimizer_steps']['actor']:
        raise ValueError('Explicit fork Actor offset must match the source update counter')
    if saved['identity'].get('policy_schema') != saved['features']:
        raise ValueError('Source Critic feature identity differs from its schema')
    for key,value in trainer.identity.items():
        if key not in ({'code_sha256','policy_schema'} if add_time else {'code_sha256'}) and saved['identity'].get(key)!=value:
            raise ValueError('Experiment fork changes physical/feature identity: '+key)
    source_replay={k:v for k,v in saved['replay_metadata'].items() if k!='training_identity'}
    target_replay={k:v for k,v in trainer.buffer.metadata.items() if k!='training_identity'}
    if source_replay!=target_replay:
        raise ValueError('Experiment fork changes Replay/reference metadata')

    # Add only named new auxiliary state; every existing native/Replay tensor
    # is still schema-, dtype-, finiteness- and physical-state-checked by restore.
    expected=checkpoint.runtime_tensors(trainer)
    runtime={k:dict(v) for k,v in saved['runtime'].items()}
    additions=[]
    for group,values in expected.items():
        if group not in runtime:
            if group not in {'physical_value_cache','frozen_start_cache'}:
                raise ValueError('Unrecognized added fork state: '+group)
            runtime[group]=checkpoint.cpu_tree(values); additions.append(group)
            continue
        for key,value in values.items():
            if key not in runtime[group]:
                allowed=(group=='sampler' and key in {'bin_score','bin_visits','ep_reached_frames',
                    'reset_draws','last_hard_probabilities','last_reset_bin_probabilities'}) or (
                    group=='sampler_metrics' and key=='normalized_score_min') or (
                    group=='trainer' and key=='target_critic_steps')
                if not allowed:
                    raise ValueError('Unrecognized added fork tensor: '+group+'/'+key)
                if group=='sampler' and key=='ep_reached_frames':
                    # These rows correspond to old rewards already in the saved
                    # episode, not new zero-frame observations.
                    value=reconstruct_reached_frames(runtime[group],value)
                runtime[group][key]=checkpoint.cpu_tree(value); additions.append(group+'/'+key)
    if add_time and 'physical_value_cache' in saved['runtime']:
        cache=dict(runtime['physical_value_cache'])
        if int(cache['count']):
            raise ValueError('Introduce Critic time before physical caching; old cache has no recoverable frame labels')
        cache['features']=torch.nn.functional.pad(cache['features'],(0,1))
        runtime['physical_value_cache']=cache
        additions.append('empty physical_value_cache/features time column')
    migrated=dict(saved)
    models=dict(saved['models'])
    from supermimic.hoi.behavior_anchor import fork_behavior_teacher
    if fork_behavior_teacher(models,saved['config'],trainer):
        additions.append('models/behavior_teacher: frozen SHA-bound external Actor, no optimizer')
    if hasattr(trainer,'target_critic') and 'target_critic' not in models:
        models['target_critic']=checkpoint.cpu_tree(models['critic'])
        additions.append('models/target_critic initialized from source online Critic')
    optimizer_states=saved['optimizers']
    if add_time:
        for name in ('critic','target_critic'):
            if name in models:
                models[name]=expand_time_weights(models[name],getattr(trainer,name).state_dict())
        optimizer_states=dict(optimizer_states)
        optimizer_states['critic']=expand_time_optimizer(optimizer_states['critic'],trainer.policy_trainer.critic_opt,trainer.critic)
        additions.append('Critic remaining-time input: zero weight and Adam columns; old moments and steps preserved')
    migrated.update(features=config_feature_schema(trainer.cfg),optimizers=optimizer_states,identity=copy.deepcopy(trainer.identity),config=current,
                    replay_metadata=copy.deepcopy(trainer.buffer.metadata),runtime=runtime,models=models)
    if 'frozen_start_cache' in additions:
        migrated['frozen_start_provenance']=None
    if 'physical_value_cache' in additions:
        migrated['physical_value_provenance']=None
    provenance={
        'kind':'explicit full-state experiment fork; not ordinary resume',
        'source':str(path.resolve()),'source_sha256':sha256(path),
        'source_iteration':saved['counters']['iteration'],'source_optimizer_steps':saved['optimizer_steps'],
        'source_code_sha256':saved['identity']['code_sha256'],'target_code_sha256':trainer.identity['code_sha256'],
        'source_config':saved['config'],'target_config':current,
        'restored':['models','optimizers','replay','sampler shared state','native simulator','RNG','startup','counters'],
        'new_auxiliary_state':additions,'rng_override_seed':trainer.cfg.fork_rng_seed,
        'value_parameterization_change':value_change,
    }
    checkpoint.restore(trainer,migrated)
    if trainer.cfg.fork_rng_seed is not None:
        seed=trainer.cfg.fork_rng_seed
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        provenance['restored'].remove('RNG')
    trainer.initialization=provenance
    (trainer.log_dir/'initialization.json').write_text(json.dumps(provenance,indent=2,default=str)+'\n')
    print(f'[HOI] explicit experiment fork at iteration {trainer.iteration}, Actor updates {trainer.learning_safety.steps["actor"]}',flush=True)
