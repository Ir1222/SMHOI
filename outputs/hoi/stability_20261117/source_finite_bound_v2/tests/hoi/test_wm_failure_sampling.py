"""Default parity and bounded rare-event sampling on real Replay contracts."""
import importlib.util
from pathlib import Path

import pytest
import torch
from supermimic.hoi.training_env import TrainingReplay
from supermimic.hoi.wm_failure_sampling import sample_failure_windows,validate_failure_ratio

spec=importlib.util.spec_from_file_location('failure_coverage_fixture',Path(__file__).with_name('test_wm_failure_coverage.py'))
fixtures=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixtures)


def test_disabled_training_sampler_preserves_values_and_rng_exactly():
    source=fixtures.episode(18,32,'physical_failure')
    training=object.__new__(TrainingReplay);training.__dict__.update(vars(source))
    training.wm_failure_window_ratio=0.
    torch.manual_seed(51);a=source.sample_windows(64,8);rng=torch.get_rng_state()
    torch.manual_seed(51);b=training.sample_windows(64,8)
    assert torch.equal(rng,torch.get_rng_state())
    assert a.keys()==b.keys()
    assert all(torch.equal(a[k],b[k]) for k in a)


def test_extra_quota_capped_by_unique_failures_and_has_correct_labels():
    b=fixtures.episode(18,32,'physical_failure')
    w=sample_failure_windows(b,64,8,.25)
    assert w['wm_sampling_quota_fraction']==1/64
    assert w['wm_sampling_failure_pool']==1
    assert w['physical_failure'][-1,-1]
    assert not w['physical_failure'][:-1].any()
    assert torch.equal(w['states'][1:],w['next_state'])
    assert (w['episode_id']==w['episode_id'][0]).all()


def test_empty_failure_pool_keeps_uniform_draws_and_rng():
    b=fixtures.episode(18,32,'clip_end')
    torch.manual_seed(17);a=b.sample_windows(64,8);rng=torch.get_rng_state()
    torch.manual_seed(17);w=sample_failure_windows(b,64,8,.05)
    assert torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(a[k],w[k]) for k in a)
    assert w['wm_sampling_quota_fraction']==0
    assert w['wm_sampling_failure_pool']==0


def test_short_failure_is_not_sampled_across_reset_or_as_padding():
    # Short failed episode has no full 8-step window; all sampling must fail closed.
    b=fixtures.episode(3,32,'physical_failure')
    with pytest.raises(RuntimeError,match='no sampleable rows'):
        sample_failure_windows(b,64,8,.05)


@pytest.mark.parametrize('ratio',[-.01,.251,float('inf'),float('nan')])
def test_invalid_sampling_request_is_rejected(ratio):
    with pytest.raises(ValueError,match='failure-window ratio'):validate_failure_ratio(ratio)


def test_requested_quota_draws_distinct_failure_windows_when_pool_is_large():
    b=fixtures.episode(8,32,'physical_failure')
    for name,x in list(vars(b).items()):
        if isinstance(x,torch.Tensor):
            setattr(b,name,x.repeat((10,)+(1,)*(x.ndim-1)))
    b.fields={name:x.repeat((10,)+(1,)*(x.ndim-1)) for name,x in b.fields.items()}
    b.E=10;b._env_ar=torch.arange(10)
    w=sample_failure_windows(b,32,8,.25)
    assert w['wm_sampling_quota_fraction']==.25
    assert w['wm_sampling_failure_pool']==10
    assert w['env_id'][0,-8:].unique().numel()==8
    assert w['physical_failure'][-1,-8:].all()
