"""Train the default anchor policy from scratch, or resume an explicit clean checkpoint."""

import signal
from contextlib import contextmanager
import tyro
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard


@contextmanager
def graceful_stop(trainer):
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
    with SolverGuard() as guard:
        trainer = HOITrainer(cfg, guard)
        try:
            with graceful_stop(trainer):
                trainer.run()
        finally:
            trainer.close()


def main():
    execute(tyro.cli(HOITrainConfig))


if __name__ == "__main__":
    main()
