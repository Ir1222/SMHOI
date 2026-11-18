"""Boundary safety and unchanged production ordering, including real native state."""
import copy
import json
from types import SimpleNamespace

import pytest
import torch
from p7_policy_fixtures import fixture, start_batch
from test_training_stability import tree_equal
from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.event_capture import EventCaptured
from supermimic.hoi.stability import stable_update
from supermimic.hoi.stability_config import StabilityCfg
from supermimic.hoi.training_config import HOITrainConfig


def native_bytes_equal(a, b):
    # Native snapshots include inactive solver workspace. Identical NaN payloads
    # must compare equal, while differing payloads and signed zeros must not.
    assert a.keys() == b.keys()
    for name in a:
        left, right = a[name], b[name]
        assert left.shape == right.shape and left.dtype == right.dtype, name
        assert torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                           right.contiguous().reshape(-1).view(torch.uint8)), name


def snapshot_component_equal(a, b, key):
    if key == 'runtime':
        native_bytes_equal(a['simulator'], b['simulator'])
        tree_equal({k: v for k, v in a.items() if k != 'simulator'},
                   {k: v for k, v in b.items() if k != 'simulator'})
    else:
        tree_equal(a, b)


def test_native_workspace_check_preserves_nan_payload_bytes():
    left = {'workspace': torch.tensor([float('nan'), 0.])}
    native_bytes_equal(left, copy.deepcopy(left))
    right = copy.deepcopy(left)
    right['workspace'].view(torch.int32)[0] ^= 1
    with pytest.raises(AssertionError):
        native_bytes_equal(left, right)


@pytest.mark.parametrize('target', [1e6, float('nan')])
def test_event_stops_before_optimizer_and_links_full_boundary(tmp_path, target, monkeypatch):
    fx = fixture(anchor=True, horizon=2)
    cfg = HOITrainConfig(); cfg.stability = StabilityCfg(enabled=True, capture_events=True)
    fx.trainer.stability = cfg.stability
    owner = SimpleNamespace(log_dir=tmp_path, num_updates=7, iteration=35, cfg=cfg, identity={},
                            learning_safety=SimpleNamespace(steps={'wm': 2, 'actor': 0, 'critic': 0}))
    fx.trainer.stability_owner = owner
    calls = []
    monkeypatch.setattr('supermimic.hoi.event_capture.persist_boundary', lambda *a: calls.append(a))
    original = fx.trainer.critic_batch
    def poisoned(*args):
        x, y, v, targets = original(*args)
        y = y.clone(); y[0] = target
        return x, y, v, targets
    fx.trainer.critic_batch = poisoned
    before = [copy.deepcopy(x.state_dict()) for x in (fx.policy, fx.critic, fx.trainer.opt, fx.trainer.critic_opt)]
    st = start_batch(fx, (350, 430, 650, 838))
    with pytest.raises(EventCaptured if target == 1e6 else FloatingPointError):
        stable_update(fx.trainer, SimpleNamespace(sample_starts=lambda *a: st))
    assert len(calls) == 1
    for a,b in zip(before, (fx.policy, fx.critic, fx.trainer.opt, fx.trainer.critic_opt)):
        tree_equal(a,b.state_dict())
    payload = torch.load(next((tmp_path/'anomalies').glob('*.pt')), weights_only=True)
    assert payload['critic_data']['targets'] is not None


def test_mixed_state_cannot_be_saved_as_complete():
    with pytest.raises(RuntimeError, match='incomplete'):
        ck.snapshot(SimpleNamespace(_update_phase='wm_and_policy'))
    with pytest.raises(RuntimeError, match='incomplete'):
        ck.snapshot(SimpleNamespace(_update_phase='before_wm'))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='native CUDA check')
def test_real_pending_boundary_replays_wm_policy_without_collection(tmp_path):
    from supermimic.hoi.training import HOITrainer
    from supermimic.hoi.training_safety import SolverGuard
    cfg = HOITrainConfig(log_root=tmp_path, run_name='native')
    cfg.env.num_envs, cfg.env.replay_capacity = 2, 32
    cfg.env.obs_noise = cfg.policy_trainer.obs_noise = True
    cfg.wm_trainer.batch_size = cfg.policy_trainer.batch_size = 4
    cfg.wm_trainer.batches_per_update = 1
    cfg.policy_trainer.horizon = 2
    cfg.schedule.warmup_iterations = 10
    cfg.schedule.total_iterations = cfg.schedule.checkpoint_interval = 100
    cfg.schedule.updates_per_env_step = 1
    cfg.startup.wm_only_updates = cfg.startup.min_windows = cfg.startup.min_policy_starts = 1
    cfg.stability.enabled = cfg.stability.capture_events = True
    cfg.stability.stop_after_actor_updates = 1
    with SolverGuard() as guard:
        t = HOITrainer(cfg, guard)
        try:
            t.run()
            saved = t._event_boundary
            path = tmp_path/'boundary.pt'; torch.save(saved,path)
            # Disk read as well as in-memory restoration must work.
            saved = torch.load(path, weights_only=True)
            original_steps = dict(t.learning_safety.steps)
            original = ck.snapshot(t)
            sampling = ck.cpu_tree(t._event_sample_indices)
            restore_rng_before = saved['rng']['torch'].clone()
            ck.restore(t,saved)
            loaded = ck.snapshot(t)
            for key in ('models','optimizers','runtime','rng','counters','startup','loop_observation'):
                snapshot_component_equal(loaded[key], saved[key], key)
            def forbidden(*a, **k):
                raise AssertionError('Pending update must not collect or reset')
            t.env.reset = t.env.step = forbidden
            t.run()
            assert t.learning_safety.steps == original_steps
            repeated = ck.snapshot(t)
            for key in ('models','optimizers','runtime','rng','counters','startup'):
                snapshot_component_equal(repeated[key],original[key],key)
            tree_equal(sampling,t._event_sample_indices)
            # Repeated optimizer loading cannot mutate the boundary's Adam step tensors.
            tree_equal(restore_rng_before,saved['rng']['torch'])
            ck.restore(t,saved)
            for key,opt in ck.optimizers(t).items():
                tree_equal(ck.cpu_tree(opt.state_dict()),saved['optimizers'][key])
        finally:
            t.close()


def test_recorded_sampling_is_explicit_and_consumes_original_rng(tmp_path, monkeypatch):
    from supermimic.hoi.event_capture import capture_boundary
    calls=[]
    def draw(mask,n):
        calls.append(n);torch.rand(1)
        return torch.zeros(n,dtype=torch.long),torch.ones(n,dtype=torch.long)
    monkeypatch.setattr(ck,'snapshot',lambda *a,**k:{})
    owner=SimpleNamespace(buffer=SimpleNamespace(_sample_from_mask=draw))
    capture_boundary(owner)
    mask=torch.ones(1,3,dtype=torch.bool)
    assert owner.buffer._sample_from_mask(mask,1)[1].item()==1
    owner._event_replay_indices=[(torch.tensor([0]),torch.tensor([2]))]
    capture_boundary(owner);before=torch.get_rng_state()
    assert owner.buffer._sample_from_mask(mask,1)[1].item()==2
    assert not torch.equal(before,torch.get_rng_state()) and calls==[1,1]
    with pytest.raises(ValueError,match='exhausted'):
        owner.buffer._sample_from_mask(mask,1)
