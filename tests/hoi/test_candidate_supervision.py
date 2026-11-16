"""Early stopping must use full physical outcomes, including incomplete episodes."""

import importlib.util
from pathlib import Path
import pytest

path=Path(__file__).resolve().parents[2]/'scripts/hoi/supervise_candidate.py'
spec=importlib.util.spec_from_file_location('supervise_candidate',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def episode(steps=839,end='clip_end',root=.23,box=.09,final=.10):
    return {'start_frame':0,'steps':steps,'end_reason':end,
        'tracking':{'all':{'root_xy_m':{'mean':root},'box_position_m':{'mean':box}},'final_box_error_m':final}}


def test_low_error_truncated_trajectory_is_still_a_regression():
    limits={'root_mean_m':.46,'box_mean_m':.18,'box_final_m':.30}
    assert not module.severe_regression(episode(),limits)
    assert module.severe_regression(episode(300,'robot_failure',.01,.01,.01),limits)==['incomplete_full_task']
    assert module.severe_regression(episode(box=.2,final=.5),limits)==['box_mean_m','box_final_m']
    regional=episode();regional['start_frame']=490
    with pytest.raises(ValueError,match='frame0'):module.severe_regression(regional,limits)


def test_partial_event_write_is_not_treated_as_a_complete_snapshot(tmp_path):
    path=tmp_path/'events.jsonl';path.write_text('{"actor_updates":250}\n{"actor_updates":')
    assert module.complete_events(path)==[{'actor_updates':250}]
