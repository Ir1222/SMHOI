"""The final 18350 replication must start fresh through the legacy schema adapter."""
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path
import sys

import pytest
import torch

from supermimic.hoi.training_config import HOITrainConfig

path=Path(__file__).resolve().parents[2]/'scripts/hoi/train_stability_candidate.py'
spec=importlib.util.spec_from_file_location('candidate_entry',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


@pytest.mark.parametrize('layout', ['anchor', 'legacy'])
@pytest.mark.parametrize('horizon_scale', [False, True])
def test_cli_routes_weights_without_inheriting_full_training_progress(tmp_path,monkeypatch,layout,horizon_scale):
    cfg=HOITrainConfig();cfg.env.anchor_obs=True
    base=tmp_path/'docs/hoi/best_known_20261116/config.json';base.parent.mkdir(parents=True)
    base.write_text(json.dumps(asdict(cfg),default=str))
    origin=tmp_path/'source.pt';origin.touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys,'argv',['candidate','--output',str(tmp_path/'run'),'--variant','s2',
        '--initialize',str(origin),'--initialization-layout',layout,'--critic-remaining-time',
        '--actor-updates','500','--seed','2','--checkpoint-interval','25000']
        +(['--critic-horizon-scale'] if horizon_scale else []))
    captured=[];monkeypatch.setattr(module,'execute',captured.append)
    module.main();actual=captured[0]
    assert actual.resume is None and actual.fork_from is None
    assert actual.stability.actor_update_offset==0
    assert actual.stability.stop_after_actor_updates==500 and actual.seed==2
    assert actual.stability.critic_remaining_time and actual.env.anchor_obs
    assert actual.stability.critic_horizon_scale==horizon_scale
    assert actual.schedule.checkpoint_interval==25000
    assert actual.stability.evaluation_snapshot_interval==cfg.stability.evaluation_snapshot_interval
    assert actual.startup.wm_only_updates==cfg.startup.wm_only_updates
    assert actual.initialize_from==(origin if layout=='legacy' else None)
    assert actual.initialize_anchor_from==(origin if layout=='anchor' else None)


def test_legacy_layout_cannot_be_silently_ignored_by_full_state_fork(monkeypatch):
    monkeypatch.setattr(sys,'argv',['candidate','--output','unused','--variant','s2',
        '--fork-from','unused.pt','--initialization-layout','legacy'])
    with pytest.raises(SystemExit) as error:module.main()
    assert error.value.code==2


@pytest.mark.parametrize('value,expected', [(None,.05), ('0',0.), ('.1',.1)])
def test_failure_sampling_override_can_explicitly_disable_inherited_option(tmp_path,monkeypatch,value,expected):
    cfg=HOITrainConfig();cfg.env.anchor_obs=True;cfg.wm_failure_window_ratio=.05
    base=tmp_path/'docs/hoi/best_known_20261116/config.json';base.parent.mkdir(parents=True)
    base.write_text(json.dumps(asdict(cfg),default=str))
    origin=tmp_path/'source.pt';origin.touch();monkeypatch.chdir(tmp_path)
    argv=['candidate','--output',str(tmp_path/'run'),'--variant','s2','--initialize',str(origin)]
    if value is not None:argv+=['--wm-failure-window-ratio',value]
    monkeypatch.setattr(sys,'argv',argv)
    captured=[];monkeypatch.setattr(module,'execute',captured.append)
    module.main()
    assert captured[0].wm_failure_window_ratio==expected


@pytest.mark.parametrize('interval,age,expected', [(None,None,(125,80)),(50,None,(50,80)),(50,50,(50,50)),(0,50,None)])
def test_physical_mc_freshness_is_explicit_and_preserves_omitted_options(tmp_path,monkeypatch,interval,age,expected):
    cfg=HOITrainConfig();cfg.env.anchor_obs=True
    cfg.physical_critic.collect_interval=125;cfg.physical_critic.max_age_updates=80
    base=tmp_path/'docs/hoi/best_known_20261116/config.json';base.parent.mkdir(parents=True)
    base.write_text(json.dumps(asdict(cfg),default=str))
    origin=tmp_path/'source.pt';origin.touch();monkeypatch.chdir(tmp_path)
    argv=['candidate','--output',str(tmp_path/'run'),'--variant','s2','--initialize',str(origin),'--physical-critic-weight','.25']
    if interval is not None:argv+=['--physical-critic-interval',str(interval)]
    if age is not None:argv+=['--physical-critic-max-age',str(age)]
    monkeypatch.setattr(sys,'argv',argv)
    captured=[];monkeypatch.setattr(module,'execute',captured.append)
    if expected is None:
        with pytest.raises(ValueError,match='counts must be positive'):module.main()
        assert not captured
    else:
        module.main();actual=captured[0].physical_critic
        assert (actual.collect_interval,actual.max_age_updates)==expected
        assert actual.weight==.25 and actual.batch_size==256 and actual.starts==(0,490)


@pytest.mark.parametrize('ratio,expected',[(None,.25),('0',0.),('.5',.5)])
def test_frozen_start_cli_preserves_or_explicitly_overrides(tmp_path,monkeypatch,ratio,expected):
    cfg=HOITrainConfig();cfg.env.anchor_obs=True;cfg.frozen_starts.ratio=.25
    base=tmp_path/'docs/hoi/best_known_20261116/config.json';base.parent.mkdir(parents=True);base.write_text(json.dumps(asdict(cfg),default=str))
    origin=tmp_path/'source.pt';origin.touch();monkeypatch.chdir(tmp_path)
    argv=['candidate','--output',str(tmp_path/'run'),'--variant','s2','--initialize',str(origin),'--frozen-start-interval','100','--frozen-start-max-age','80']
    if ratio is not None:argv+=['--frozen-start-ratio',ratio]
    monkeypatch.setattr(sys,'argv',argv);captured=[];monkeypatch.setattr(module,'execute',captured.append)
    module.main();c=captured[0].frozen_starts
    assert c.ratio==expected and c.collect_interval==100 and c.max_age_updates==80


@pytest.mark.parametrize('gamma', [None, .999])
def test_policy_discount_cli_keeps_existing_sampler_and_full_state_origin(tmp_path, monkeypatch, gamma):
    cfg = HOITrainConfig(); cfg.env.anchor_obs = True
    source = tmp_path / 'full.pt'
    torch.save({'config': json.loads(json.dumps(asdict(cfg), default=str)),
                'optimizer_steps': {'actor': 2284}}, source)
    argv = ['candidate', '--output', str(tmp_path / 'run'), '--variant', 's2',
            '--fork-from', str(source), '--actor-updates', '500']
    if gamma is not None:
        argv += ['--policy-gamma', str(gamma)]
    monkeypatch.setattr(sys, 'argv', argv)
    captured = []; monkeypatch.setattr(module, 'execute', captured.append)
    module.main(); actual = captured[0]
    assert actual.fork_from == source and actual.resume is None
    assert actual.policy_trainer.gamma == (.99 if gamma is None else gamma)
    assert actual.effective_sampler_gamma == .99
    assert actual.effective_sampler_g_max == cfg.effective_sampler_g_max
    assert actual.stability.policy_discount_experiment == (gamma is not None)
    assert actual.stability.actor_update_offset == 2284
    assert actual.stability.stop_after_actor_updates == 2784
    assert not actual.stability.finite_horizon_value_bound
