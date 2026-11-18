import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

spec=importlib.util.spec_from_file_location('weight_probe',Path(__file__).parents[2]/'scripts/hoi/evaluation_weight_probe.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def setup():
    saved={'artifact_kind':'evaluation weights','diagnostic_intervention':{
        'kind':'fraction of one rolled-back Actor Adam proposal','scale':.25,
        'source_checkpoint_sha256':'a'*64,'committed_training_updates':0,'full_resume_allowed':False}}
    args=SimpleNamespace(dataset_role='evaluation',teacher_checkpoint=None,diagnostic_action_noise_std=None,scenario_file=None)
    return saved,args


def test_normal_and_intervention_evaluations_are_distinguished_without_mutation():
    saved,args=setup()
    assert m.checkpoint_intervention({},args) is None
    result=m.checkpoint_intervention(saved,args)
    assert result['protocol']=='fixed-start-actor-step-probe-v1'
    result['checkpoint_intervention']['scale']=.9
    assert saved['diagnostic_intervention']['scale']==.25


@pytest.mark.parametrize('key,value',[('dataset_role','critic_training'),('teacher_checkpoint','teacher.pt'),('diagnostic_action_noise_std',.1),('scenario_file','final.json')])
def test_no_training_data_or_mixed_interventions(key,value):
    saved,args=setup();setattr(args,key,value)
    with pytest.raises(ValueError,match='isolated'):m.checkpoint_intervention(saved,args)


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-1.,1.1])
def test_nonfinite_or_out_of_range_step_rejected(value):
    saved,args=setup();saved['diagnostic_intervention']['scale']=value
    with pytest.raises(ValueError,match='scale'):m.checkpoint_intervention(saved,args)
