"""Calibrate both saved value networks on a target candidate's completed physical evaluations."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);args=p.parse_args()
root=Path('/home/han/pyx/SMHOI');os.chdir(root);out=root/'outputs/hoi/stability_20261116'
name=args.candidate
if not name.endswith('_seed0_u500'):raise ValueError('Expected a bounded seed0 screen')
family=name.removesuffix('_seed0_u500');registered=json.loads((out/'planned_specs'/(name+'.json')).read_text())
if not registered['options'].get('target_critic_tau'):raise ValueError('Expected target candidate')
ready=out/(family+'_postchecks_complete.json');deadline=time.monotonic()+3600
while not ready.exists():
    if time.monotonic()>deadline:raise TimeoutError('Target postchecks did not complete')
    time.sleep(2)
postchecks=json.loads(ready.read_text());reports=postchecks['reports'];results=[]
if not reports:
    (out/(family+'_value_checks_complete.json')).write_text(json.dumps({
        'candidate':name, 'status':'skipped_incomplete_training', 'results':[],
        'scope':'No final model to calibrate; no fabricated final results.'},indent=2)+'\n')
    raise SystemExit(0)
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
for index,path in enumerate(reports):
    destination=out/(family+'_recorded_values_'+str(index))
    command=[str(root/'.venv/bin/python'),'scripts/hoi/run_source_snapshot.py','--source',registered['source'],
        '--script',str(root/'scripts/hoi/probe_recorded_value_networks.py'),'--evaluation',path,'--output',str(destination)]
    with (out/'autoresearch.sh').open('a') as f:f.write('\n'+shlex.join(['env','-u','PYTHONPATH','OMP_NUM_THREADS=1','MUJOCO_GL=egl',*command])+'\n')
    with destination.with_suffix('.log').open('x') as f:r=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200)
    event={'wall_time':time.time(),'event':'target_value_network_calibration','candidate':name,'evaluation':path,'exit_code':r.returncode,
           'result':str(destination/'value_networks.json'),'physical_steps':0,'optimizer_updates':0}
    with (out/'autoresearch.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    print(json.dumps(event),flush=True)
    if r.returncode:raise RuntimeError('Value input reconstruction failed; inspect its log')
    results.append(event['result'])
(out/(family+'_value_checks_complete.json')).write_text(json.dumps({'candidate':name,'results':results,
    'scope':'Both saved networks on identical observed trajectories; no fitting, no new physical control.'},indent=2)+'\n')
