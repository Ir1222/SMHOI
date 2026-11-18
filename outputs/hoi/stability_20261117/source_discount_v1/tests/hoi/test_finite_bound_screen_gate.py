import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location('finite_bound_queue', Path(__file__).resolve().parents[2] / 'scripts/hoi/run_finite_bound_screen.py')
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def baseline():
    return dict(software_smoke_only=False, batch_size=4096,
                baseline_repeat_max_parameter_difference=5e-7,
                baseline_historical_max_parameter_difference=5e-7)


def test_full_finite_compatible_proposal_can_start_bounded_screen():
    queue.validate_preflight(baseline())


@pytest.mark.parametrize('change', [dict(software_smoke_only=True), dict(batch_size=128),
    dict(baseline_historical_max_parameter_difference=None),
    dict(baseline_historical_max_parameter_difference=float('nan')),
    dict(baseline_repeat_max_parameter_difference=2.1e-6)])
def test_incomplete_or_incompatible_proposal_cannot_start_training(change):
    with pytest.raises(ValueError):
        queue.validate_preflight(baseline() | change)
