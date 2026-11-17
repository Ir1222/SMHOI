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


def test_physical_budget_uses_native_checkpoint_counters_and_only_new_collection():
    saved={'artifact_kind':'training state','counters':{'iteration':6249},
           'config':{'env':{'num_envs':4096}}}
    assert module.checkpoint_iteration(saved)==6249
    result=module.interaction_budget(saved,5000,[{'samples':1188},{'samples':900}])
    assert result['training_environment_transitions']==5115904
    assert result['extra_critic_training_transitions']==2088
    assert module.interaction_budget(saved,6249,[])['training_environment_transitions']==0
    with pytest.raises(ValueError,match='precedes'):
        module.interaction_budget(saved,6250,[])


def test_failure_summary_does_not_promote_partial_training(tmp_path):
    import json
    (tmp_path / 'failure.txt').write_text('Nonfinite physical solve')
    (tmp_path / 'failure_context.json').write_text(json.dumps({
        'optimizer_steps': {'actor': 2274, 'critic': 45480, 'wm': 24740},
        'last_complete_iteration': 6224}))
    result = module.failure_summary(tmp_path, inherited=1784, target=2284,
                                    error=FloatingPointError('physical solve'), returncode=1)
    assert result['status'] == 'training_failed'
    assert result['additional_actor_updates'] == 490
    assert result['final_checkpoint'] is None
    assert result['automatic_promotion'] is False


def test_failure_summary_without_progress_does_not_invent_counters(tmp_path):
    result = module.failure_summary(tmp_path, inherited=1784, target=2284,
                                    error=RuntimeError('evaluation failed'), returncode=0)
    assert result['status'] == 'supervision_failed'
    assert result['optimizer_updates'] is None
    assert result['additional_actor_updates'] is None


def test_failure_summary_rejects_counter_before_origin(tmp_path):
    (tmp_path / 'updates.json').write_text('{"actor": 100}')
    with pytest.raises(ValueError, match='Invalid completed Actor'):
        module.failure_summary(tmp_path, inherited=1784, target=2284,
                               error=RuntimeError('bad progress'), returncode=1)


def test_frozen_start_interactions_are_separate_from_critic_collection():
    saved={'artifact_kind':'training state','counters':{'iteration':100},'config':{'env':{'num_envs':2}}}
    result=module.interaction_budget(saved,90,[{'samples':40}],[{'samples':839},{'samples':12}])
    assert result['training_environment_transitions']==20
    assert result['extra_critic_training_transitions']==40
    assert result['extra_frozen_start_training_transitions']==851
