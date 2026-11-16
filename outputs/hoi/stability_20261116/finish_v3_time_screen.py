"""Bounded post-screen diagnostics; never promotes a model or starts training."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

root=Path('/home/han/pyx/SMHOI');os.chdir(root)
out=root/'outputs/hoi/stability_20261116'
name='v3_c1_time_fork_seed0_u500';run=out/name
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
python=str(root/'.venv/bin/python')
runner=[python,'scripts/hoi/run_source_snapshot.py','--source',str(out/'source_sampled_coverage')]
deadline=time.monotonic()+1200
while not (run/'summary.json').exists():
    if time.monotonic()>deadline:raise TimeoutError('V3 supervision did not complete')
    time.sleep(2)
summary=json.loads((run/'summary.json').read_text())
if summary['additional_actor_updates']!=500:raise ValueError('Expected the complete 500-update screen')
reports=[run/f'actor_0002284_seed{seed}'/'evaluation.json' for seed in (0,1)]

def execute(command,label):
    with (out/'autoresearch.sh').open('a') as f:f.write('\n'+shlex.join(['env','-u','PYTHONPATH','OMP_NUM_THREADS=1','MUJOCO_GL=egl',*command])+'\n')
    start=time.time()
    with (out/(label+'.log')).open('x') as f:r=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200)
    event={'wall_time':time.time(),'event':'time_screen_postcheck','label':label,'exit_code':r.returncode,
           'seconds':time.time()-start,'command':command}
    with (out/'autoresearch.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    print(json.dumps(event),flush=True)
    if r.returncode:raise RuntimeError('Postcheck failed: '+label)

# Predeclared while +500 is still pending: repeat a candidate with >=1 task success.
if any(json.loads(p.read_text())['episodes'][0]['task_success'] for p in reports):
    checkpoint=json.loads(reports[0].read_text())['checkpoint']
    for suffix,seed,scenario in [('eval_seed2',2,False),('validation_00',0,True)]:
        label='v3_c1_time_fork_u500_'+suffix
        command=runner+['--script','scripts/hoi/evaluate_suite.py','--checkpoint',checkpoint,
            '--output',str(out/label),'--starts','0','--seed',str(seed),'--tracking-metrics','--value-calibration']
        if scenario:command+=['--scenario-file','docs/hoi/perturbation_scenarios_20261116.json',
                              '--scenario-split','validation','--scenario-ids','validation_00']
        execute(command,label);reports.append(out/label/'evaluation.json')
execute([python,'scripts/hoi/analyze_value_calibration.py','--evaluations',*[str(p) for p in reports],
         '--output',str(out/'v3_time_final_calibration.json')],'v3_time_final_calibration')
execute([python,'scripts/hoi/assess_tracking_nonregression.py','--evaluations',*[str(p) for p in reports],
         '--output',str(out/'v3_time_final_secondary.json')],'v3_time_final_secondary')
first=json.loads(reports[0].read_text())
if first['episodes'][0]['steps']>789:
    execute(runner+['--script',str(root/'scripts/hoi/probe_critic_time_alias.py'),
        '--checkpoint',first['checkpoint'],'--trajectories',str(reports[0].with_name('trajectories.pt')),
        '--output',str(out/'v3_time_alias')],'v3_time_alias')
execute([python,'scripts/hoi/summarize_stability_screen.py'],'v3_time_screen_summary')
result={'additional_actor_updates':500,'reports':[str(p) for p in reports],
        'automatic_promotion':False,'training_started':False,
        'scope':'One training seed; supplementary repeats conditional on at least one nominal task success. No final_test data.'}
(out/'v3_time_postchecks_complete.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
