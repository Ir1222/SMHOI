"""smHOI-track: the approved HOI components in the original SuperMimic lifecycle."""

import json
import signal
import traceback
from contextlib import contextmanager

import torch
import tyro

from supermimic.hoi.event_capture import EventCaptured
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_diagnostics import retained_contact_report
from supermimic.hoi.training_safety import SolverGuard


@contextmanager
def graceful_stop(trainer):
    """Signal handlers only request stopping; the shared loop saves at a safe boundary."""
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    def request(signum, frame):
        trainer.stop_signal = signum

    try:
        for sig in previous:
            signal.signal(sig, request)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def execute(cfg):
    """Scratch by default; only an explicit resume loads a full training state."""
    with SolverGuard() as guard:
        trainer = HOITrainer(cfg, guard)
        try:
            if cfg.check_only:
                trainer.env.reset()
                trainer.write_startup_status()
                print("[HOI] Construction/reset check complete: zero control steps, zero optimizer updates, no checkpoint saved.")
            else:
                with graceful_stop(trainer):
                    trainer.run()
                if cfg.stability.capture_events:
                    from supermimic.hoi.event_capture import persist_tail
                    persist_tail(trainer)
                if trainer.stop_signal is not None:
                    (trainer.log_dir / "operator_stop.json").write_text(json.dumps({
                        "signal": trainer.stop_signal, "iteration": trainer.iteration,
                        "optimizer_steps": trainer.learning_safety.steps,
                        "checkpoint": str(trainer.log_dir / f"hoi_{trainer.iteration:07d}.pt"),
                        "reason": "operator stop after complete control and optimizer boundary",
                    }, indent=2) + "\n")
            (trainer.log_dir / "physical_diagnostics.json").write_text(
                json.dumps(retained_contact_report(trainer), indent=2, allow_nan=False) + "\n"
            )
        except EventCaptured as error:
            (trainer.log_dir / 'capture_stop.json').write_text(json.dumps({
                'reason': str(error), 'iteration': trainer.iteration,
                'optimizer_steps_at_stop': trainer.learning_safety.steps,
                'meaning': 'WM may have advanced; resume only the saved before_wm event boundary',
            }, indent=2) + '\n')
        except BaseException:
            if cfg.stability.capture_events and getattr(trainer, '_event_boundary', None) is not None:
                from supermimic.hoi.event_capture import persist_boundary
                persist_boundary(trainer, 'unhandled_failure')
            # Preserve the actual failed state; never save it as resumable training.
            with (trainer.log_dir / "failure_state.pt").open("xb") as stream:
                torch.save(
                    {
                        k: getattr(trainer.env.raw.sim.data, k)[:].detach().cpu().clone()
                        for k in ("qpos", "qvel", "qacc", "ctrl", "overflow", "solver_niter")
                    },
                    stream,
                )
            (trainer.log_dir / "failure.txt").write_text(traceback.format_exc())
            (trainer.log_dir / "failure_context.json").write_text(json.dumps({
                "last_complete_iteration": trainer.iteration,
                "phase": trainer.progress.state_dict(),
                "optimizer_steps": trainer.learning_safety.steps,
                "reference_frame": trainer.recorder.frame.cpu().tolist(),
                "episode_step": trainer.recorder.age.cpu().tolist(),
                "reset_count": trainer.recorder.reset_count.cpu().tolist(),
                "overflow": trainer.env.raw.sim.data.overflow[:].cpu().tolist(),
            }, indent=2) + "\n")
            raise
        finally:
            (trainer.log_dir / "guard.json").write_text(
                json.dumps(guard.evidence(), indent=2) + "\n"
            )
            (trainer.log_dir / "updates.json").write_text(
                json.dumps(trainer.learning_safety.steps) + "\n"
            )
            trainer.close()


def main():
    execute(tyro.cli(HOITrainConfig))


if __name__ == "__main__":
    main()
