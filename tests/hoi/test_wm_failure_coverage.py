"""Failure coverage must respect terminal offsets, short episodes and ring wrap."""
import importlib.util
from pathlib import Path
import pytest
import torch
from supermimic.hoi.contact import aggregate_interval
from supermimic.hoi.replay import HOIReplayBuffer

spec=importlib.util.spec_from_file_location('failure_coverage',Path(__file__).resolve().parents[2]/'scripts/hoi/audit_wm_failure_coverage.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def episode(length,capacity,reason):
    b=HOIReplayBuffer(1,capacity,'cpu',force_on=1e-3)
    raw=torch.zeros(1,4,2,2,3);quat=torch.zeros(1,4,4);quat[...,0]=1
    labels=aggregate_interval(raw,quat,torch.zeros(1,4,2,2),force_on=1e-3)
    for t in range(length):
        masks={k:torch.tensor([t==length-1 and k==reason]) for k in ['physical_failure','timeout','clip_end']}
        b.append(torch.tensor([0]),state=torch.full((1,84),float(t)),next_state=torch.full((1,84),float(t+1)),
                 action_clean=torch.zeros(1,29),action_exec=torch.zeros(1,29),xi=torch.zeros(1,33),
                 frame=torch.tensor([t]),clip=torch.tensor([0]),labels=labels,intent_ref=torch.zeros(1,2),**masks)
    return b


def test_positive_label_occurs_at_final_offset_only():
    b=episode(8,32,'physical_failure');r=module.population(b,8,2048)
    assert r['eligible_windows']==1
    assert r['failure_labels_at_each_offset']==[0]*7+[1]
    assert r['failure_label_fraction_over_all_targets']==.125
    assert r['expected_failure_labels_per_uniform_minibatch']==2048
    assert r['probability_minibatch_has_no_failure_label']==0


def test_short_failed_episode_cannot_supply_full_training_window():
    b=episode(3,32,'physical_failure')
    assert module.population(b,1,2048)['failure_labels_at_each_offset']==[1]
    r=module.population(b,8,2048)
    assert r['eligible_windows']==0
    assert r['failure_ending_window_fraction'] is None


def test_wrapped_replay_retains_only_eligible_failure_endpoint():
    b=episode(18,13,'physical_failure');r=module.population(b,8,2048)
    assert r['eligible_windows']==5
    assert r['failure_labels_at_each_offset']==[0]*7+[1]
    assert r['failure_ending_window_fraction']==pytest.approx(.2)
    clip=episode(18,13,'clip_end')
    assert module.population(clip,8,2048)['failure_ending_window_fraction']==0
