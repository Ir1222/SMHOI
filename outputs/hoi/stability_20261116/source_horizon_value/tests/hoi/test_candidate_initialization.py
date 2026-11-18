"""The final 18350 replication must start fresh through the legacy schema adapter."""
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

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
