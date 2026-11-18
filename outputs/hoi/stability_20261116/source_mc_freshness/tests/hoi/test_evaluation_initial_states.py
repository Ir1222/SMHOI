"""Evaluation split isolation and physically bounded initial-state changes."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[2]/'scripts/hoi/evaluation_initial_states.py'
spec = importlib.util.spec_from_file_location('evaluation_initial_states',SCRIPT)
initial = importlib.util.module_from_spec(spec); spec.loader.exec_module(initial)


def test_splits_are_disjoint_and_wrong_split_requests_fail(tmp_path):
    path=tmp_path/'scenarios.json'; path.write_text(json.dumps(initial.make_manifest()))
    validation=initial.load_scenarios(path,'validation')
    final=initial.load_scenarios(path,'final_test')
    assert len(validation)==len(final)==20
    assert not {r['id'] for r in validation}&{r['id'] for r in final}
    with pytest.raises(ValueError,match='absent'):
        initial.load_scenarios(path,'validation',[final[0]['id']])


def test_root_perturbation_preserves_box_joints_twist_and_height():
    state=torch.arange(84,dtype=torch.float64)
    state[3:7]=torch.tensor([1.,0.,0.,0.]); state[74:78]=state[3:7]
    scenario={'root_xy_m':[.01,-.01],'root_yaw_rad':.01}
    changed=initial.perturbed_state(state,scenario)
    assert torch.equal(changed[7:],state[7:])
    assert changed[2]==state[2]
    assert changed[3:7].norm()==pytest.approx(1.)
    assert torch.allclose(changed[:2]-state[:2],torch.tensor([.01,-.01],dtype=torch.float64))
    assert state[3]==1  # The frozen reference was not modified.


def test_out_of_protocol_values_and_duplicate_ids_are_rejected(tmp_path):
    path=tmp_path/'scenarios.json'; manifest=initial.make_manifest()
    manifest['scenarios'][0]['root_xy_m'][0]=.02
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='bounds'):
        initial.load_scenarios(path,'validation')
    manifest=initial.make_manifest(); manifest['scenarios'].append(manifest['scenarios'][0])
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='duplicate'):
        initial.load_scenarios(path,'validation')
