"""Check diagnostic Adam direction against independent real torch.optim.Adam steps."""

import importlib.util
from pathlib import Path

import torch


def test_readonly_adam_direction_matches_optimizer_with_history():
    path = Path(__file__).resolve().parents[2]/'scripts/hoi/diagnose_actor_gradient_sources.py'
    spec = importlib.util.spec_from_file_location('gradient_diagnostic', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generator = torch.Generator().manual_seed(2026)
    parameters = [torch.nn.Parameter(torch.randn(7, 3, generator=generator, dtype=torch.float64)),
                  torch.nn.Parameter(torch.randn(7, generator=generator, dtype=torch.float64))]
    opt = torch.optim.Adam(parameters, lr=2e-4, betas=(.9, .95))
    for _ in range(4):
        ascent = torch.randn(sum(p.numel() for p in parameters), generator=generator, dtype=torch.float64)*20
        before = torch.cat([p.detach().clone().flatten() for p in parameters])
        moment_before = {id(p): {key: value.clone() if isinstance(value, torch.Tensor) else value
                                for key, value in opt.state[p].items()} for p in parameters}
        predicted = module.hypothetical_adam_delta(opt, parameters, ascent, 16, 1., .1)
        torch.testing.assert_close(torch.cat([p.detach().flatten() for p in parameters]), before, rtol=0, atol=0)
        for p in parameters:
            for key, value in moment_before[id(p)].items():
                torch.testing.assert_close(opt.state[p][key], value, rtol=0, atol=0)
        offset = 0
        for p in parameters:
            p.grad = (-ascent[offset:offset+p.numel()]/16).view_as(p)
            offset += p.numel()
        torch.nn.utils.clip_grad_norm_(parameters, 1.)
        torch.nn.utils.clip_grad_value_(parameters, .1)
        opt.step()
        observed = torch.cat([p.detach().flatten() for p in parameters])-before
        torch.testing.assert_close(predicted, observed, rtol=1e-9, atol=1e-12)
