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
                       (2,{'scenario_manifest_sha256':'held-out'})):
        directory=candidate/f'actor_0002034_seed{seed}';directory.mkdir()
        (directory/'evaluation.json').write_text(json.dumps({
            'seed':seed,'source_actor_updates':2034,'episodes':[episode,{**episode,'start_frame':490}],**extra}))
    records,runs=module.supervised_records(tmp_path,out)
    assert len(records)==1
    assert records[0]['additional_actor_updates']==250
    assert records[0]['steps']==350 and records[0]['task_success'] is False
    assert records[0]['mode']=='fork'
    assert runs[tmp_path/'run']['initial_actor_updates']==1784
