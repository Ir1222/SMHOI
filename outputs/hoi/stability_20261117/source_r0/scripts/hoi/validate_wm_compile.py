"""Compare eager/Inductor WM loss and gradients on one frozen physical Replay batch."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    cfg = _restore_config(HOITrainConfig(), saved['config'])
    cfg = replace(cfg, log_root=a.output.parent, run_name=a.output.name, resume=a.checkpoint)
    if cfg.wm_trainer.compile is not None:
        p.error('Expected an eager baseline checkpoint')
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    assert not torch._dynamo.config.suppress_errors
    with SolverGuard() as guard:
        t = HOITrainer(cfg, guard)
        try:
            before = dict(t.learning_safety.steps)
            batch = t.buffer.sample_windows(cfg.wm_trainer.batch_size, cfg.wm_trainer.window)
            runs = []
            timings = {}
            for mode in (None, 'default'):
                t.wm.enable_compile(mode)
                label = 'eager' if mode is None else 'inductor'
                times = []
                for _ in range(3):
                    t.wm.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    loss, metrics = t.wm_trainer.loss_on(batch)
                    loss.backward()
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - start)
                runs.append((loss.detach().clone(), {k:v.detach().clone() for k,v in metrics.items()},
                             {k:p.grad.detach().clone() for k,p in t.wm.named_parameters()}))
                timings[label] = {'first_seconds': times[0], 'steady_seconds': times[1:]}
            atol = rtol = 2e-5
            differences, failures = {}, {}
            for group, first, second in [('loss', {'loss': runs[0][0]}, {'loss': runs[1][0]}),
                                         ('metrics', runs[0][1], runs[1][1]),
                                         ('gradients', runs[0][2], runs[1][2])]:
                assert first.keys() == second.keys()
                for key in first:
                    name = f'{group}/{key}'
                    delta = first[key] - second[key]
                    differences[name] = {
                        'max_abs': float(delta.abs().max()),
                        'relative_l2': float(delta.norm() / first[key].norm().clamp_min(1e-30)),
                    }
                    try:
                        torch.testing.assert_close(first[key], second[key], atol=atol, rtol=rtol)
                    except AssertionError as error:
                        failures[name] = str(error)
            counters = torch._dynamo.utils.counters
            assert counters['stats']['unique_graphs'] > 0
            assert not any('recompile' in k or 'cache_size_limit' in k for k in counters['unimplemented'])
            assert t.learning_safety.steps == before
            result = {'status':'FAIL' if failures else 'PASS', 'failures':failures, 'checkpoint_sha256':sha256(a.checkpoint),
                      'script_sha256':sha256(Path(__file__)), 'batch_size':cfg.wm_trainer.batch_size,
                      'window':cfg.wm_trainer.window, 'atol':atol, 'rtol':rtol,
                      'differences':differences, 'timings':timings,
                      'compiled_graphs':counters['stats']['unique_graphs'],
                      'graph_breaks':dict(counters['graph_break']), 'optimizer_updates':0,
                      'physical_steps':0, 'scope':'frozen real Replay; no parameter or optimizer updates'}
            (a.output/'wm_compile.json').write_text(json.dumps(result, indent=2)+'\n')
            print(json.dumps(result), flush=True)
            if failures:
                raise SystemExit(1)
        finally:
            t.close()


if __name__ == '__main__':
    main()
