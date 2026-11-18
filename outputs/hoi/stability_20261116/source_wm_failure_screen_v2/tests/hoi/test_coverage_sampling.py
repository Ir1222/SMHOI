"""Natural-horizon normalization and full-task coverage regression tests."""

from types import SimpleNamespace
import pytest
import torch

from supermimic.hoi.coverage import CoverageCfg, CoverageSampler, bounded_hard_probabilities, finite_horizon_upper


def sampler(cfg):
    obj = object.__new__(CoverageSampler)
    obj._env = SimpleNamespace(device='cpu', num_envs=2,
        termination_manager=SimpleNamespace(terminated=torch.ones(2, dtype=torch.bool)))
    obj.cfg = SimpleNamespace(sampling_mode='return', gamma=.99, softmax_temp=25., g_max=18.,
                             uniform_ratio=.5, hard_ratio=.4, memory_ratio=.1, memory_alpha=.01,
                             ema_alpha=.05, min_remaining_steps=16)
    obj.library = SimpleNamespace(num_bins=17, num_frames=840, num_clips=1,
        bin_start=torch.arange(0,840,50), bin_end=torch.arange(50,890,50).clamp_max(840),
        last_frame_of=lambda f: torch.full_like(f,839), frame_clip=torch.zeros(840,dtype=torch.long),
        clip_start=torch.zeros(1,dtype=torch.long))
    obj.coverage, obj.max_reward = cfg, .18
    obj.bin_score = torch.ones(17); obj.bin_visits = torch.full((17,),100.)
    obj.bin_return = torch.full((17,),18.); obj.bin_memory = torch.ones(17)/17
    obj.reset_draws = torch.zeros(4,dtype=torch.long)
    obj.last_hard_probabilities = torch.ones(17)/17
    obj.last_reset_bin_probabilities = obj.last_hard_probabilities.clone()
    obj.metrics = {'sampling_entropy':torch.zeros(2), 'normalized_score_min':torch.ones(2),
                   'episode_return_to_go':torch.zeros(2)}
    return obj


def test_equal_reward_quality_is_equal_after_natural_horizon_normalization():
    horizon = torch.tensor([1,10,40,100,839])
    upper = finite_horizon_upper(horizon,.99,.18)
    assert upper[0] == pytest.approx(.18)
    returns = torch.tensor([sum(.126*.99**i for i in range(t)) for t in horizon],dtype=torch.float64)
    torch.testing.assert_close(returns/upper,torch.full_like(upper,.7))
    # An episode failing immediately at the start cannot normalize by one step.
    assert float(.18/upper[-1]) < .011


def test_softmax_outlier_is_capped_without_erasing_other_bins():
    cfg=CoverageCfg(normalized_hard_ratio=.3)
    score=torch.ones(17); score[-1]=-100000.
    p=bounded_hard_probabilities(score,torch.full((17,),100.),cfg)
    assert p.max() <= .200001 and (p > 0).all()
    assert p.sum() == pytest.approx(1.)
    unknown=bounded_hard_probabilities(score,torch.zeros(17),cfg)
    torch.testing.assert_close(unknown,torch.ones(17)/17)


def test_phase_mixture_contains_explicit_complete_starts_and_bounds_tail():
    torch.manual_seed(72)
    obj=sampler(CoverageCfg(full_start_ratio=.3, phase_uniform_ratio=.4, normalized_hard_ratio=.3))
    obj.bin_score[-1]=-1000.
    frames=obj._sample_frames(100000)
    assert 0 <= frames.min() and frames.max() <= 837
    assert .295 <= float((frames==0).float().mean()) <= .310
    assert obj.last_reset_bin_probabilities.sum() == pytest.approx(1.,abs=1e-6)
    assert obj.last_reset_bin_probabilities[-1] < .08
    assert float((frames>=800).float().mean()) < .08
    assert obj.metrics['sampling_entropy'][0] > 0


def test_full_start_quota_can_be_tested_without_changing_remaining_sampler():
    torch.manual_seed(32)
    obj=sampler(CoverageCfg(full_start_ratio=.3))
    frames=obj._sample_frames(50000)
    assert .29 < float((frames==0).float().mean()) < .32
    assert obj.reset_draws[1] == obj.reset_draws[2] == 0
    assert obj.reset_draws.sum() == 50000
    assert obj.last_reset_bin_probabilities.sum() == pytest.approx(1.)


def test_early_failure_is_not_mistaken_for_short_natural_completion():
    obj=sampler(CoverageCfg(normalized_hard_ratio=.3))
    obj.ep_len=torch.tensor([1,40]); obj.max_ep_steps=40
    obj.ep_rewards=torch.zeros(2,40); obj.ep_rewards[0,0]=.18; obj.ep_rewards[1]=.18
    obj.ep_bins=torch.zeros(2,40,dtype=torch.long); obj.ep_bins[1]=16
    obj.ep_reached_frames=torch.zeros(2,40,dtype=torch.long)
    obj.ep_reached_frames[0,0]=1; obj.ep_reached_frames[1]=torch.arange(800,840)
    obj.clip_end=torch.tensor([False,True]); obj.bootstrap_fn=None
    obj._gamma_pow=.99**torch.arange(40,dtype=torch.float64)
    obj._finalize_episodes(torch.tensor([0,1]))
    assert obj.bin_score[0] < .951
    assert obj.bin_score[-1] == pytest.approx(1.,abs=1e-6)
    assert (obj.ep_len==0).all()


def test_invalid_mixtures_are_rejected():
    with pytest.raises(ValueError,match='sum'):
        CoverageCfg(full_start_ratio=.6,normalized_hard_ratio=.6).validate()


def test_sampled_phase_coverage_is_measured_and_aggregates_by_joint_mass():
    from supermimic.hoi.coverage import sampled_phase_metrics
    first=sampled_phase_metrics(torch.tensor([550,560,20,30]),torch.tensor([0,0,20,30]))
    second=sampled_phase_metrics(torch.tensor([570,40,50,60]),torch.tensor([490,0,0,0]))
    merged={key:(first[key]+second[key])/2 for key in first}
    assert merged['sampled/release/fraction']==pytest.approx(3/8)
    assert merged['sampled/release/from_frame0_joint_fraction']==pytest.approx(2/8)
    assert merged['sampled/release/from_frame0_joint_fraction']/merged['sampled/release/fraction']==pytest.approx(2/3)
    assert merged['sampled/from_frame0_fraction']==pytest.approx(5/8)
    assert sum(merged['sampled/'+phase+'/fraction'] for phase in ('approach','carry','place','release','return'))==pytest.approx(1.)
