"""Bounded postchecks for one registered seed0, 500-Actor screen; no promotion."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

root=Path('/home/han/pyx/SMHOI');os.chdir(root);out=root/'outputs/hoi/stability_20261116'
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
python=str(root/'.venv/bin/python')

def execute(command,label):
    with (out/'autoresearch.sh').open('a') as f:f.write('\n'+shlex.join(['env','-u','PYTHONPATH','OMP_NUM_THREADS=1','MUJOCO_GL=egl',*command])+'\n')
    start=time.time()
    with (out/(label+'.log')).open('x') as f:r=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200)
    event={'wall_time':time.time(),'event':'candidate_postcheck','label':label,'exit_code':r.returncode,
           'seconds':time.time()-start,'command':command}
    with (out/'autoresearch.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    print(json.dumps(event),flush=True)
    if r.returncode:raise RuntimeError('Postcheck failed: '+label)

p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);args=p.parse_args()
if not args.candidate.endswith('_seed0_u500') or not (out/'planned_specs'/(args.candidate+'.json')).exists():
    raise ValueError('Expected one registered seed0 500-Actor screening candidate')
registered=json.loads((out/'planned_specs'/(args.candidate+'.json')).read_text())
runner=[python,'scripts/hoi/run_source_snapshot.py','--source',registered['source']]
for family in (args.candidate.removesuffix('_seed0_u500'),):
    name=args.candidate;run=out/name;deadline=time.monotonic()+3600
    while not (run/'summary.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Supervision did not complete: '+name)
        time.sleep(2)
    summary=json.loads((run/'summary.json').read_text())
    if summary['status'] in ('training_failed', 'supervision_failed') or summary['additional_actor_updates'] != 500:
        result = {'candidate': name, 'status': 'skipped_incomplete_training',
                  'training_status': summary['status'], 'reports': [], 'automatic_promotion': False,
                  'scope': 'No final 500-update model. Intermediate evaluations remain separate evidence.'}
        (out/(family+'_postchecks_complete.json')).write_text(json.dumps(result,indent=2)+'\n')
        execute([python,'scripts/hoi/summarize_stability_screen.py'],family+'_incomplete_summary')
        continue
    reports=[run/f'actor_0002284_seed{s}'/'evaluation.json' for s in (0,1)]
    # Same bounded supplemental criterion used for V3, decided before +500 outcomes.
    if any(json.loads(p.read_text())['episodes'][0]['task_success'] for p in reports):
        checkpoint=json.loads(reports[0].read_text())['checkpoint']
        for suffix,seed,scenario in [('eval_seed2',2,False),('validation_00',0,True)]:
            label=family+'_u500_'+suffix
            cmd=runner+['--script','scripts/hoi/evaluate_suite.py','--checkpoint',checkpoint,'--output',str(out/label),
                '--starts','0','--seed',str(seed),'--tracking-metrics','--value-calibration']
            if scenario:cmd+=['--scenario-file','docs/hoi/perturbation_scenarios_20261116.json',
                              '--scenario-split','validation','--scenario-ids','validation_00']
            execute(cmd,label);reports.append(out/label/'evaluation.json')
    execute([python,'scripts/hoi/analyze_value_calibration.py','--evaluations',*[str(p) for p in reports],
             '--output',str(out/(family+'_calibration.json'))],family+'_calibration')
    execute([python,'scripts/hoi/assess_tracking_nonregression.py','--evaluations',*[str(p) for p in reports],
             '--output',str(out/(family+'_secondary.json'))],family+'_secondary')
    result={'candidate':name,'reports':[str(p) for p in reports],'automatic_promotion':False,
        'scope':'One training seed; supplement if at least one final nominal task success; no final_test.'}
    (out/(family+'_postchecks_complete.json')).write_text(json.dumps(result,indent=2)+'\n')
    execute([python,'scripts/hoi/summarize_stability_screen.py'],family+'_summary')
