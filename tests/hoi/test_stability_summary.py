"""Selection summaries must retain origin counters and separate data populations."""
import importlib.util
import json
from pathlib import Path

path=Path(__file__).resolve().parents[2]/'scripts/hoi/summarize_stability_screen.py'
spec=importlib.util.spec_from_file_location('stability_summary',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_supervised_summary_keeps_failed_rollouts_and_excludes_training_data(tmp_path):
    out=tmp_path/'outputs';candidate=out/'c1_fork';candidate.mkdir(parents=True)
    declaration=json.dumps({'run':str(tmp_path/'run'),'mode':'fork','actor_updates':500})
    (candidate/'experiment_spec.json').write_text(declaration)
    (out/'planned_specs').mkdir()
    (out/'planned_specs'/'c1_fork.json').write_text(declaration)
    software=out/'supervisor_functional_check';software.mkdir()
    (software/'experiment_spec.json').write_text('{}')
    (candidate/'events.jsonl').write_text(json.dumps({'event':'training_started',
        'initial_actor_updates':1784,'experiment_actor_update_offset':1784})+'\n{"event":')
    episode={'start_frame':0,'steps':350,'end_reason':'robot_failure','task_success':False,
        'tracking':{'tracking_gate_pass':False,'final_box_error_m':.1,
            'all':{key:{'mean':.01,'p95':.02} for key in ('root_xy_m','box_position_m')}}}
    for seed,extra in ((0,{}),(1,{'dataset_role':'critic_training'}),
                       (2,{'scenario_manifest_sha256':'held-out'}),
                       (3,{'policy_intervention':{'teacher_fraction':.25}}),
                       (4,{'protocol':'fixed-start-teacher-blend-v1'}),
                       (5,{'protocol':'fixed-start-action-noise-probe-v1'}),
                       (6,{'dataset_role':'model_training'})):
        directory=candidate/f'actor_0002034_seed{seed}';directory.mkdir()
        (directory/'evaluation.json').write_text(json.dumps({
            'seed':seed,'source_actor_updates':2034,'episodes':[episode,{**episode,'start_frame':490}],**extra}))
    records,runs=module.supervised_records(tmp_path,out)
    assert len(records)==1
    assert records[0]['additional_actor_updates']==250
    assert records[0]['steps']==350 and records[0]['task_success'] is False
    assert records[0]['mode']=='fork'
    assert runs[tmp_path/'run']['initial_actor_updates']==1784


def test_final_physical_collection_is_not_claimed_as_training_already_consumed():
    collections=[{'actor_updates':101,'samples':32},{'actor_updates':200,'samples':40},
                 {'actor_updates':201,'samples':50}]
    rows=[{'optimizer_steps':{'actor':actor},'policy':{'critic_physical_minibatches':20,
           'critic_physical_data_age':age}} for actor,age in [(102,0),(103,1),(201,0)]]
    result=module.physical_critic_usage(rows,collections)
    assert result['collected_transition_records']==122
    assert result['local_records_from_sources_used_in_segment']==72
    assert result['local_records_not_yet_used_in_segment']==50
    assert [r['source_actor_updates'] for r in result['source_usage']]==[101,200]
    assert result['source_usage'][0]['auxiliary_minibatches']==40
    assert result['used_sources_not_collected_in_this_segment']==[]
    inherited=module.physical_critic_usage(rows[:1],[])
    assert inherited['used_sources_not_collected_in_this_segment']==[101]
    assert inherited['collected_transition_records']==0


def test_frozen_start_summary_distinguishes_draws_used_data_and_final_unused_collection():
    collections = [{'actor_updates':101, 'samples':839}, {'actor_updates':200, 'samples':400}]
    rows = [{'optimizer_steps':{'actor':actor}, 'policy':{
        'frozen_starts/samples':1024, 'frozen_starts/source_age':age}}
        for actor,age in [(102,0),(103,1),(200,98)]]
    result = module.frozen_start_usage(rows, collections)
    assert result['collected_transition_records'] == 1239
    assert result['local_records_from_sources_used_in_segment'] == 839
    assert result['local_records_not_yet_used_in_segment'] == 400
    assert result['sampled_start_draws'] == 3072
    assert result['source_usage'][0]['actor_updates_using_cache'] == 3
    assert result['source_usage'][0]['maximum_age_updates'] == 98
    inherited = module.frozen_start_usage(rows[:1], [])
    assert inherited['used_sources_not_collected_in_this_segment'] == [101]
    assert inherited['collected_transition_records'] == 0
