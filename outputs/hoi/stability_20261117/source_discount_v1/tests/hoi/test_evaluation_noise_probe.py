"""Noise diagnostics cannot silently become nominal or Critic training data."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from supermimic.hoi.training_config import HOITrainConfig

spec=importlib.util.spec_from_file_location('evaluation_noise_probe',Path(__file__).parents[2]/'scripts/hoi/evaluation_noise_probe.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def args(**kwargs):
    return SimpleNamespace(**(dict(diagnostic_action_noise_std=.1,dataset_role='evaluation',value_calibration=False,scenario_file=None,teacher_checkpoint=None)|kwargs))


def test_disabled_diagnostic_keeps_default_rng_and_config():
    cfg=HOITrainConfig();cfg.env.action_noise_std=0.;rng=torch.get_rng_state().clone()
    assert module.configure_noise_probe(cfg,None,None) is None
    assert cfg.env.action_noise_std==0 and torch.equal(rng,torch.get_rng_state())


def test_explicit_probe_uses_native_action_noise_and_labels_non_nominal_data():
    cfg=HOITrainConfig();rng=torch.get_rng_state().clone()
    module.validate_noise_probe(args())
    meta=module.configure_noise_probe(cfg,{'config':{'env':{'action_noise_std':.1}}},.1)
    assert cfg.env.action_noise_std==.1 and torch.equal(rng,torch.get_rng_state())
    assert meta['protocol']=='fixed-start-action-noise-probe-v1' and not meta['automatic_promotion']
    assert len(meta['helper_sha256'])==64


@pytest.mark.parametrize('override',[{'diagnostic_action_noise_std':float('nan')},{'diagnostic_action_noise_std':-.1},{'diagnostic_action_noise_std':0.},{'diagnostic_action_noise_std':2.},{'dataset_role':'critic_training'},{'value_calibration':True},{'scenario_file':'heldout.json'},{'teacher_checkpoint':'teacher.pt'}])
def test_incompatible_probe_is_rejected_before_loading_models(override):
    with pytest.raises(ValueError): module.validate_noise_probe(args(**override))
