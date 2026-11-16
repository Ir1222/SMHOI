"""Recover only C1's completed report after the checkpoint-counter metadata bug."""
import hashlib, importlib.util, json, time
from pathlib import Path
import torch

root=Path('/home/han/pyx/SMHOI');out=root/'outputs/hoi/stability_20261116'
spec=importlib.util.spec_from_file_location('supervision',root/'scripts/hoi/supervise_candidate.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
run=root/'logs/hoi_stability_20261116/c1_initialize_seed0_u500';directory=out/'c1_initialize_seed0_u500'
events=module.complete_events(directory/'events.jsonl');start=next(e for e in events if e['event']=='training_started')
checkpoint=run/'hoi_0001789.pt';saved=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
updates=json.loads((run/'updates.json').read_text());assert updates==saved['optimizer_steps']
assert updates['actor']==start['target_actor_updates']==500
assert not (run/'failure.txt').exists()
for seed in (0,1):
    path=directory/f'actor_0000500_seed{seed}/evaluation.json';report=json.loads(path.read_text())
    assert report['source_actor_updates']==500 and not any(report['optimizer_updates_during_evaluation'].values())
    assert report.get('dataset_role','evaluation')=='evaluation' and len(report['episodes'])==1
    h=hashlib.sha256()
    with Path(report['checkpoint']).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    assert h.hexdigest()==report['checkpoint_sha256']
    module.severe_regression(report['episodes'][0],json.loads((directory/'experiment_spec.json').read_text())['early_stop']['limits'])
summary={'status':'stopped_for_regression','optimizer_updates':updates,'initial_actor_updates':0,
    'additional_actor_updates':500,'target_actor_updates':500,
    **module.interaction_budget(saved,0,module.complete_events(run/'physical_critic.jsonl')),
    'final_checkpoint':str(checkpoint),'automatic_promotion':False,
    'report_recovery':{'cause':'Reporting-only KeyError: iteration; native counter is saved.counters.iteration',
                      'new_training_steps':0,'new_evaluation_steps':0,'original_driver_exit_code':1}}
assert any(e['event']=='sustained_regression_stop' for e in events)
with (directory/'summary.json').open('x') as f:json.dump(summary,f,indent=2);f.write('\n')
with (directory/'events.jsonl').open('a') as f:f.write(json.dumps({'wall_time':time.time(),'event':'supervision_complete_after_reporting_repair',**summary})+'\n')
for name in ('c1_fork_seed0_u500','c1_initialize_seed0_u500'):
    completed=json.loads((out/name/'summary.json').read_text())
    assert completed['additional_actor_updates']==500
    assert completed['status'] in ('budget_complete','stopped_for_regression')
with (out/'c1_screen_complete.json').open('x') as f:
    json.dump({'variants':['c1_fork','c1_initialize'],'automatic_promotion':False,
               'original_driver_exit_code':1,'reporting_recovered':True,
               'next':'Choose matched initialization using saved physical outcomes'},f,indent=2);f.write('\n')
print(json.dumps(summary))
