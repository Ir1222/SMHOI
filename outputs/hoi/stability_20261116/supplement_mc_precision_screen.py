"""Declared post-hoc bounded MC precision follow-up; preserve original postchecks."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

root=Path('/home/han/pyx/SMHOI');os.chdir(root);out=root/'outputs/hoi/stability_20261116'
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
python=str(root/'.venv/bin/python');runner=[python,'scripts/hoi/run_source_snapshot.py','--source',str(out/'source_sampled_coverage')]

def execute(command,label):
    with (out/'autoresearch.sh').open('a') as f:f.write('\n'+shlex.join(['env','-u','PYTHONPATH','OMP_NUM_THREADS=1','MUJOCO_GL=egl',*command])+'\n')
    start=time.time()
    with (out/(label+'.log')).open('x') as f:r=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200)
    event={'wall_time':time.time(),'event':'physical_mc_postcheck','label':label,'exit_code':r.returncode,
           'seconds':time.time()-start,'command':command}
    with (out/'autoresearch.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    print(json.dumps(event),flush=True)
    if r.returncode:raise RuntimeError('Postcheck failed: '+label)

family='v1_c1_mc_fork'
run=out/(family+'_seed0_u500')
summary=json.loads((run/'summary.json').read_text())
if summary['additional_actor_updates']!=500:raise ValueError('Expected complete MC screen')
reports=[run/f'actor_0002284_seed{s}'/'evaluation.json' for s in (0,1)]
checkpoint=root/'logs/hoi_stability_20261116/v1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt'
for suffix,seed,scenario in [('eval_seed2',2,False),('validation_00',0,True)]:
    label=family+'_u500_'+suffix
    cmd=runner+['--script','scripts/hoi/evaluate_suite.py','--checkpoint',str(checkpoint),'--output',str(out/label),
        '--starts','0','--seed',str(seed),'--tracking-metrics','--value-calibration']
    if scenario:cmd+=['--scenario-file','docs/hoi/perturbation_scenarios_20261116.json',
                      '--scenario-split','validation','--scenario-ids','validation_00']
    execute(cmd,label);reports.append(out/label/'evaluation.json')
execute([python,'scripts/hoi/analyze_value_calibration.py','--evaluations',*[str(p) for p in reports],
         '--output',str(out/(family+'_calibration_supplemented.json'))],family+'_calibration_supplemented')
execute([python,'scripts/hoi/assess_tracking_nonregression.py','--evaluations',*[str(p) for p in reports],
         '--output',str(out/(family+'_secondary_supplemented.json'))],family+'_secondary_supplemented')
(out/(family+'_additional_checks_complete.json')).write_text(json.dumps({'reports':[str(p) for p in reports],
    'reason':'Post-hoc bounded repeat for observed precision gains despite bilateral-contact failure',
    'decision':'P4_MC_SCREEN_DECISION.json','automatic_promotion':False},indent=2)+'\n')
execute([python,'scripts/hoi/summarize_stability_screen.py'],family+'_supplemented_summary')
