"""Validate physical-return calibration with independent explicit sums."""

import importlib.util
from pathlib import Path

import pytest
import torch


def test_value_calibration_uses_observed_terminal_and_discounted_returns():
    assert not torch.cuda.is_initialized()
    path = Path(__file__).resolve().parents[2] / 'scripts/hoi/evaluate_suite.py'
    spec = importlib.util.spec_from_file_location('fixed_evaluation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rewards = [2., -1., 4.]
    returns = [2. + .5*(-1.) + .5**2*4., -1. + .5*4., 4.]
    predicted = [x+1. for x in returns]
    for reason in ('robot_failure', 'object_failure', 'robot_failure+object_failure', 'clip_end',
                   'clip_end+robot_failure','object_failure+clip_end','clip_end+robot_failure+object_failure'):
        result = module.value_calibration(rewards, predicted, .5, reason)
        assert result['available'] and result['states'] == 3
        assert result['initial_measured_discounted_return'] == pytest.approx(returns[0])
        for key in ('mean_signed_error', 'mean_absolute_error', 'rmse', 'max_absolute_error'):
            assert result[key] == pytest.approx(1.)
    for reason in ('timeout', 'step_limit','clip_end+timeout','robot_failure+step_limit',''):
        assert not module.value_calibration(rewards, predicted, .5, reason)['available']
    assert not torch.cuda.is_initialized()
