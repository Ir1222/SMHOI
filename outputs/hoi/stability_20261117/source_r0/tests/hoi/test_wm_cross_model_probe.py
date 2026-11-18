"""Cross-model diagnostics may change learned weights, never physical constants."""
import copy
import importlib.util
from pathlib import Path
import pytest
import torch

spec=importlib.util.spec_from_file_location('wm_window_probe',Path(__file__).resolve().parents[2]/'scripts/hoi/probe_wm_failure_windows.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def source():
    return {'config':{'world_model':{'height_threshold':.25}},
            'identity':{'code_sha256':'old','reference_sha256':'fixed','solver':'fixed','policy_schema':'old'},
            'models':{'wm':{'dynamics.weight':torch.ones(2,2),'term_head.mlp.weight':torch.ones(2,2),
                            'term_head.scale':torch.tensor([4.,1.25])}}}


def test_only_learned_weights_and_policy_code_identity_may_differ():
    a=source();b=copy.deepcopy(a);b['identity'].update(code_sha256='new',policy_schema='time_critic')
    b['models']['wm']['dynamics.weight'].zero_();b['models']['wm']['term_head.mlp.weight'].zero_()
    module.validate_wm_data_source(a,b)


@pytest.mark.parametrize('kind',['reference','solver','config','fixed_tensor','layout'])
def test_reject_changed_physical_or_wm_contract(kind):
    a=source();b=copy.deepcopy(a)
    if kind=='reference':b['identity']['reference_sha256']='different'
    if kind=='solver':b['identity']['solver']='different'
    if kind=='config':b['config']['world_model']['height_threshold']=.3
    if kind=='fixed_tensor':b['models']['wm']['term_head.scale'][0]=3.
    if kind=='layout':b['models']['wm']['dynamics.weight']=torch.ones(3,2)
    with pytest.raises(ValueError,match='Cross-model'):module.validate_wm_data_source(a,b)
