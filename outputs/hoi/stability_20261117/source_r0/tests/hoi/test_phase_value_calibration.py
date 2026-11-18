"""Physical value diagnosis must retain finite horizons and reject truncation."""
import importlib.util
from pathlib import Path
import numpy as np

path = Path(__file__).resolve().parents[2] / 'scripts/hoi/analyze_value_calibration.py'
spec = importlib.util.spec_from_file_location('phase_value', path)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


def test_known_return_and_natural_terminal_have_no_extra_bootstrap():
    np.testing.assert_allclose(module.discounted_returns([1, 2, 3], .5), [2.75, 3.5, 3])
    episode = {'start_frame': 837, 'transitions': [
        {'reward': .1, 'critic_value_start': 10.}, {'reward': .1, 'critic_value_start': 10.}]}
    actual = module.measure_episode(episode, {'steps': 2, 'end_reason': 'clip_end'}, .99)
    assert actual['phases']['last_50']['states'] == 2
    assert not actual['phases']['last_50']['complete']
    assert actual['markers'][-1]['frame'] == 838
    assert actual['markers'][-1]['observed_return'] == .1
    assert actual['markers'][-1]['observed_remaining_transitions'] == 1


def test_truncated_low_error_path_has_no_fabricated_mc_return():
    assert not module.measure_episode({'transitions': []}, {'end_reason': 'timeout'}, .99)['available']
    assert module.absorbing('robot_failure+clip_end')
    assert not module.absorbing('timeout+clip_end')
