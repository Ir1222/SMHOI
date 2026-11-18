"""A real signal during WM update must finish the interval and save resumable state."""

import copy
import json
import os
import signal

import pytest
import torch

from supermimic.hoi import training_checkpoint as checkpoint
from supermimic.hoi.train import execute
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard
from supermimic.hoi.wm_trainer import JointWorldModelTrainer
from supermimic.training.loop import Trainer


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Native Actor-generated data requires CUDA"
)
@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGINT])
def test_signal_during_update_saves_complete_resumable_interval(tmp_path, monkeypatch, stop_signal):
    cfg = HOITrainConfig(log_root=tmp_path, run_name="signal")
    cfg.env.num_envs, cfg.env.replay_capacity = 2, 32
    cfg.wm_trainer.batch_size = cfg.policy_trainer.batch_size = 4
    cfg.wm_trainer.batches_per_update = 1
    cfg.policy_trainer.horizon = 2
    cfg.schedule.warmup_iterations = 10
    cfg.schedule.total_iterations = cfg.schedule.checkpoint_interval = 100
    cfg.schedule.updates_per_env_step = 1
    cfg.startup.wm_only_updates = cfg.startup.min_windows = cfg.startup.min_policy_starts = 1
    original = JointWorldModelTrainer.update
    calls = 0
    handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

    def update(self, buffer):
        nonlocal calls
        result = original(self, buffer)
        calls += 1
        if calls == 2:  # Actor/Critic have not run yet in this alternating interval.
            os.kill(os.getpid(), stop_signal)
        return result

    monkeypatch.setattr(JointWorldModelTrainer, "update", update)
    execute(cfg)
    assert all(signal.getsignal(s) == h for s, h in handlers.items())
    directory = tmp_path / "signal"
    assert not (directory / "failure.txt").exists()
    paths = list(directory.glob("hoi_*.pt"))
    assert len(paths) == 1
    saved = torch.load(paths[0], map_location="cpu", weights_only=True)
    assert saved["optimizer_steps"] == {"wm": 2, "actor": 1, "critic": 20}
    assert 10 <= saved["counters"]["iteration"] < 100
    assert json.loads((directory / "operator_stop.json").read_text())["signal"] == stop_signal
    assert not Trainer.stop_requested(object.__new__(Trainer))
    resumed = copy.deepcopy(cfg)
    resumed.run_name, resumed.resume = "resumed", paths[0]
    with SolverGuard() as guard:
        t = HOITrainer(resumed, guard)
        try:
            assert not t.stop_requested()  # The operator request is not training state.
            assert t.learning_safety.steps == saved["optimizer_steps"]
            restored = checkpoint.snapshot(t)
            for name, model in saved["models"].items():
                for key, value in model.items():
                    torch.testing.assert_close(restored["models"][name][key], value, atol=0, rtol=0)
        finally:
            t.close()


@pytest.mark.parametrize("stop_signal", [signal.SIGINT, signal.SIGTERM])
def test_stop_request_defers_interrupt_and_restores_handlers_on_error(stop_signal):
    from types import SimpleNamespace

    from supermimic.hoi.train import graceful_stop

    t = SimpleNamespace(stop_signal=None)
    handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    continued = []
    with pytest.raises(RuntimeError, match="actual failure"), graceful_stop(t):
        os.kill(os.getpid(), stop_signal)
        continued.append(True)
        assert t.stop_signal == stop_signal
        raise RuntimeError("actual failure")
    assert continued == [True]
    assert all(signal.getsignal(s) == h for s, h in handlers.items())
