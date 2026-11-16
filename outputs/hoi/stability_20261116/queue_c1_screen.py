"""Two bounded C1 origin controls; never concurrently train full 4096-world runs."""
import json
import os
from pathlib import Path
import subprocess
import time

root=Path('/home/han/pyx/SMHOI');os.chdir(root)
out=root/'outputs/hoi/stability_20261116';deadline=time.monotonic()+3600
while not (out/'continuation_audit'/'checked_for_coverage.json').exists():
    if time.monotonic()>deadline:raise TimeoutError('Continuation audit has not been checked')
    time.sleep(5)
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
for mode in ('fork','initialize'):
    name=f'c1_{mode}_seed0_u500';spec=out/'planned_specs'/(name+'.json')
    command=[str(root/'.venv/bin/python'),'scripts/hoi/supervise_candidate.py','--spec',str(spec)]
    print(json.dumps({'event':'started','name':name,'command':command}),flush=True)
    with (out/(name+'_supervisor.log')).open('x') as stream:
        result=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
    print(json.dumps({'event':'finished','name':name,'exit_code':result.returncode}),flush=True)
    if result.returncode:raise RuntimeError('Candidate infrastructure/validation failed: '+name)
    summary=json.loads((out/name/'summary.json').read_text())
    if summary['status'] not in ('budget_complete','stopped_for_regression'):
        raise RuntimeError('Candidate budget ended unexpectedly: '+name)
(out/'c1_screen_complete.json').write_text(json.dumps({'variants':['c1_fork','c1_initialize'],
    'automatic_promotion':False,'next':'Compare physical outcomes against the matched S2F/S2 controls before C2'})+'\n')
