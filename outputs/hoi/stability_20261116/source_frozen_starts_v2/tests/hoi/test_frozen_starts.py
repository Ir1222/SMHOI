from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from supermimic.hoi.frozen_starts import FrozenStartsCfg,FrozenStartCache,ingest,validate_checkpoint,sample_policy_starts,concatenate_starts
from supermimic.hoi.training_checkpoint import tensor_attributes
from supermimic.hoi.imagination import HOIStartBatch


class Registry:
    def global_frames(self,clip,frame):return frame
    def hashes(self,clip):return tuple('ref' for _ in clip)


def source(n=12):
    cache=FrozenStartCache(FrozenStartsCfg(ratio=.25),'cpu')
    owner=SimpleNamespace(frozen_start_cache=cache,device='cpu',identity={'reference_sha256':'ref'},learning_safety=SimpleNamespace(steps={'actor':5}))
    states=torch.arange(n+1,dtype=torch.float32)[:,None].expand(n+1,84).clone()
    rows=[{'state':states[i],'next_state':states[i+1],'previous_clean_action':torch.full((29,),float(max(i-1,0))),'xi':torch.ones(33)} for i in range(n)]
    payload={'dataset_role':'model_training','source_checkpoint_sha256':'a'*64,'reference_sha256':'ref','episodes':[{'start_frame':0,'transitions':rows}]}
    report={'dataset_role':'model_training','checkpoint_sha256':'a'*64,'source_actor_updates':5,'optimizer_updates_during_evaluation':{'actor':0,'wm':0,'critic':0},
        'collection_policy':{'action_noise_std':0.,'obs_noise':False},'episodes':[{'start_frame':0,'steps':n,'end_reason':'robot_failure'}]}
    return owner,payload,report


def online(n):
    f=torch.arange(n);clip=torch.zeros_like(f)
    return HOIStartBatch(state=torch.zeros(n,84),xi=torch.zeros(n,33),frame=f,prev_action=torch.zeros(n,29),
        hist_states=torch.zeros(10,n,84),hist_actions=torch.zeros(10,n,29),clip_id=clip,local_frame=f,
        global_frame=f,reference_sha256=tuple('ref' for _ in f),env_id=f,episode_id=clip,remaining_steps=840-f)


def test_failed_full_origin_episode_retains_all_preterminal_states_and_causal_histories():
    owner,payload,report=source();ingest(owner,payload,report,'a'*64,5);c=owner.frozen_start_cache
    assert int(c.count)==12 and c.provenance['end_reason']=='robot_failure'
    torch.testing.assert_close(c.hist_states[:,0],torch.zeros(10,84))
    torch.testing.assert_close(c.hist_states[:,11,0],torch.arange(2.,12.))
    assert c.hist_actions[-1,11,0]==10
    validate_checkpoint(tensor_attributes(c),c.provenance,5,'ref')
    sample=c.sample(40,5,Registry())
    assert torch.equal(sample.remaining_steps,840-sample.local_frame)
    assert sample.hard_failure_step is None  # Observed failure does not prescribe counterfactual failure.
    assert (sample.episode_start_frame==0).all() and sample.hist_states.shape==(10,40,84)
    assert all(x=='ref' for x in sample.reference_sha256)


@pytest.mark.parametrize('role',['evaluation','critic_training','final_test'])
def test_nontraining_data_rejected_without_cache_mutation(role):
    owner,payload,report=source();payload['dataset_role']=role
    with pytest.raises(ValueError,match='model_training'):ingest(owner,payload,report,'a'*64,5)
    assert int(owner.frozen_start_cache.count)==0


@pytest.mark.parametrize('field',['policy_intervention','scenario_manifest_sha256'])
def test_interventions_never_become_training_starts(field):
    owner,payload,report=source();report[field]='x'
    with pytest.raises(ValueError,match='Diagnostic/validation'):ingest(owner,payload,report,'a'*64,5)


@pytest.mark.parametrize('change',['version','reference','checkpoint','timeout','discontinuity','noise','premature_end'])
def test_corrupt_collection_is_rejected_before_ingestion(change):
    owner,payload,report=source()
    if change=='version':report['source_actor_updates']=4
    elif change=='reference':payload['reference_sha256']='other'
    elif change=='checkpoint':payload['source_checkpoint_sha256']='b'*64
    elif change=='timeout':report['episodes'][0]['end_reason']='timeout'
    elif change=='discontinuity':payload['episodes'][0]['transitions'][1]['state']=torch.zeros(84)
    elif change=='noise':report['collection_policy']['obs_noise']=True
    elif change=='premature_end':report['episodes'][0]['end_reason']='clip_end'
    with pytest.raises((ValueError,AssertionError)):ingest(owner,payload,report,'a'*64,5)
    assert int(owner.frozen_start_cache.count)==0


def test_age_boundary_future_rejection_and_checkpoint_history_validation():
    owner,payload,report=source();ingest(owner,payload,report,'a'*64,5);c=owner.frozen_start_cache
    assert c.eligible(105) and not c.eligible(106)
    with pytest.raises(ValueError,match='future'):c.eligible(4)
    with pytest.raises(ValueError,match='Future'):validate_checkpoint(tensor_attributes(c),c.provenance,4,'ref')
    bad=deepcopy(c.provenance);bad['dataset_role']='evaluation'
    with pytest.raises(ValueError,match='provenance'):validate_checkpoint(tensor_attributes(c),bad,5,'ref')
    c.hist_states[0,11,0]=99
    with pytest.raises(ValueError,match='history'):validate_checkpoint(tensor_attributes(c),c.provenance,5,'ref')


def test_zero_ratio_preserves_online_sampler_rng_and_positive_ratio_mixes_real_histories():
    owner,payload,report=source();ingest(owner,payload,report,'a'*64,5)
    calls=[]
    def sample(n,h):calls.append(n);torch.rand(n);return online(n)
    buf=SimpleNamespace(sample_starts=sample,registry=Registry())
    trainer=SimpleNamespace(stability_owner=owner,cfg=SimpleNamespace(batch_size=20,history=10))
    owner.frozen_start_cache.cfg.ratio=0
    torch.manual_seed(7);sample(20,10);expected=torch.get_rng_state()
    torch.manual_seed(7);sample_policy_starts(trainer,buf);assert torch.equal(torch.get_rng_state(),expected)
    owner.frozen_start_cache.cfg.ratio=.25
    mixed=sample_policy_starts(trainer,buf)
    assert calls[-1]==15 and mixed.state.shape==(20,84) and mixed.hist_states.shape==(10,20,84)
    assert (mixed.env_id[-5:]==-1).all() and mixed.reference_sha256==tuple('ref' for _ in range(20))
    assert (mixed.episode_start_frame[:15]==-1).all() and (mixed.episode_start_frame[-5:]==0).all()
    assert trainer.frozen_start_metrics['frozen_starts/samples']==5
    owner.learning_safety.steps['actor']=106
    sample_policy_starts(trainer,buf);assert calls[-1]==20 and trainer.frozen_start_metrics['frozen_starts/samples']==0


@pytest.mark.parametrize('ratio',[-.1,1.1,float('nan'),float('inf')])
def test_invalid_ratios(ratio):
    with pytest.raises(ValueError):FrozenStartsCfg(ratio=ratio).validate()


@pytest.mark.parametrize('step,source_step,due',[(1784,None,False),(1785,None,True),(1883,1785,False),(1884,1785,True),(1885,1884,False),(1984,1884,True)])
def test_collect_boundary_and_failure_preserve_complete_training_state(tmp_path,monkeypatch,step,source_step,due):
    import subprocess
    from supermimic.hoi.frozen_starts import collect_if_due
    from supermimic.hoi import training_checkpoint
    c=FrozenStartCache(FrozenStartsCfg(ratio=.25),'cpu');calls=[];saves=[]
    if source_step is not None:c.count.fill_(10);c.actor_update.fill_(source_step)
    owner=SimpleNamespace(frozen_start_cache=c,log_dir=tmp_path,learning_safety=SimpleNamespace(steps={'actor':step}),
        cfg=SimpleNamespace(seed=0,stability=SimpleNamespace(actor_update_offset=1784)),save=lambda:saves.append(True))
    monkeypatch.setattr(training_checkpoint,'save_evaluation_weights',lambda *a:None)
    def fail(command,**kwargs):calls.append(command);raise RuntimeError('observed collection')
    monkeypatch.setattr(subprocess,'run',fail)
    if due:
        with pytest.raises(RuntimeError,match='observed collection'):collect_if_due(owner)
        assert len(calls)==1 and calls[0][-1]=='model_training' and saves==[True]
    else:collect_if_due(owner);assert not calls and not saves
