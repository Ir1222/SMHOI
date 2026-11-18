"""Actual Actor update progress must control LR independently of WM startup."""

from types import SimpleNamespace
import pytest

from p7_policy_fixtures import fixture
from supermimic.hoi.stability_config import StabilityCfg, actor_update_lr_factor


def test_real_budget_hold_decay_and_plateau():
    cfg=StabilityCfg(enabled=True,actor_hold_updates=1000,actor_decay_updates=8000,actor_final_ratio=.1)
    cfg.validate()
    assert actor_update_lr_factor(cfg,0) == 1
    assert actor_update_lr_factor(cfg,1000) == 1
    assert actor_update_lr_factor(cfg,4500) == pytest.approx(.55)
    assert actor_update_lr_factor(cfg,8000) == pytest.approx(.1)
    assert actor_update_lr_factor(cfg,10000) == pytest.approx(.1)


def test_hoi_schedule_keeps_independent_rates_and_restored_actor_count():
    fx=fixture(anchor=True,horizon=2)
    fx.trainer.cfg.lr=5e-5; fx.trainer.cfg.critic_lr=1e-4
    fx.trainer.stability=StabilityCfg(enabled=True,actor_decay_updates=8000)
    owner=SimpleNamespace(learning_safety=SimpleNamespace(steps={'actor':0,'wm':2000,'critic':0}))
    fx.trainer.stability_owner=owner
    fx.trainer.set_lr(1e-9)  # The old iteration schedule must not overwrite this experiment.
    assert fx.trainer.opt.param_groups[0]['lr'] == 5e-5
    assert fx.trainer.critic_opt.param_groups[0]['lr'] == 1e-4
    owner.learning_safety.steps['actor']=4500  # Also the state restored by full resume.
    fx.trainer.set_lr(1e-9)
    assert fx.trainer.opt.param_groups[0]['lr'] == pytest.approx(5e-5*.55)
    assert fx.trainer.critic_opt.param_groups[0]['lr'] == pytest.approx(1e-4*.55)


def test_invalid_schedule_is_rejected_before_training():
    with pytest.raises(ValueError,match='end after'):
        StabilityCfg(enabled=True,actor_decay_updates=500,actor_hold_updates=1000).validate()
