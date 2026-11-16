"""Predeclared extra repeats for the transient S2 improvement; no training."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

root=Path(__file__).resolve().parents[3]
out=Path(__file__).resolve().parent
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
python=str(root/'.venv/bin/python')
jobs=[('baseline_source','logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt',
       'baseline_eval_5000_seed2',2,False)]
for step,seed in ((250,1),(250,2),(500,2)):
    jobs.append(('source_p1_v2',f'logs/hoi_stability_20261116/s2_seed0_u500/hoi_eval_actor_{step:07d}.pt',
                 f's2_u{step}_eval_seed{seed}',seed,False))
for step in (250,500):
    jobs.append(('source_p1_v2',f'logs/hoi_stability_20261116/s2_seed0_u500/hoi_eval_actor_{step:07d}.pt',
                 f's2_u{step}_validation_00',0,True))

for source,checkpoint,label,seed,perturb in jobs:
    command=[python,'scripts/hoi/run_source_snapshot.py','--source',str(out/source),
        '--script','scripts/hoi/evaluate_suite.py','--checkpoint',checkpoint,
        '--output',str(out/label),'--starts','0','--seed',str(seed),'--tracking-metrics','--value-calibration']
    if perturb:
        command+=['--scenario-file','docs/hoi/perturbation_scenarios_20261116.json','--scenario-ids','validation_00']
    event={'event':'additional_physical_repeat','wall_time':time.time(),'label':label,'command':command,
           'scope':'validation only; overlaps independent training, no final-test policy evaluations'}
    with (out/'autoresearch.jsonl').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX);stream.write(json.dumps(event)+'\n');stream.flush()
    started=time.monotonic()
    with (out/(label+'.log')).open('x') as log:
        result=subprocess.run(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Evaluation failed: '+label)
    episode=json.loads((out/label/'evaluation.json').read_text())['episodes'][0]
    print(json.dumps({'label':label,'seconds':time.monotonic()-started,'steps':episode['steps'],
          'task_success':episode['task_success'],'root_mean_m':episode['tracking']['all']['root_xy_m']['mean'],
          'box_mean_m':episode['tracking']['all']['box_position_m']['mean'],
          'box_final_m':episode['tracking']['final_box_error_m']}),flush=True)
