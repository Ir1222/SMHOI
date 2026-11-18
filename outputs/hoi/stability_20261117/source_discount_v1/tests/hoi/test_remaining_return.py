"""The measured tail excludes reset rewards and preserves initial discount units."""
import ast
from pathlib import Path

import torch


def parts():
    source = Path(__file__).resolve().parents[2] / 'scripts/hoi/probe_actor_remaining_return.py'
    definition = next(node for node in ast.parse(source.read_text()).body
                      if isinstance(node, ast.FunctionDef) and node.name == 'discounted_parts')
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['discounted_parts']


def test_failed_episode_keeps_terminal_penalty_excludes_reset_rewards():
    immediate, tail = parts()(torch.tensor([[2.], [-3.], [100.], [100.]]),
                              torch.tensor([[True], [True], [False], [False]]), .5, split=1)
    torch.testing.assert_close(immediate, torch.tensor([2.], dtype=torch.float64))
    torch.testing.assert_close(tail, torch.tensor([-1.5], dtype=torch.float64))


def test_tail_is_discounted_to_same_initial_state_as_immediate():
    reward = torch.ones(20, 2)
    valid = torch.ones_like(reward, dtype=torch.bool)
    immediate, tail = parts()(reward, valid, .9)
    torch.testing.assert_close(immediate + tail, torch.full((2,), (1 - .9 ** 20) / .1, dtype=torch.float64))
    torch.testing.assert_close(tail, torch.full((2,), .9 ** 16 * (1 - .9 ** 4) / .1, dtype=torch.float64))


def test_natural_end_before_imagination_horizon_has_zero_tail():
    immediate, tail = parts()(torch.ones(4, 2), torch.ones(4, 2, dtype=torch.bool), .99)
    assert torch.equal(tail, torch.zeros(2, dtype=torch.float64))
    assert bool((immediate > 0).all())
