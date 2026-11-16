"""Run two declared physical-MC factors serially, with no automatic promotion."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

root=Path('/home/han/pyx/SMHOI');os.chdir(root)
out=root/'outputs/hoi/stability_20261116'
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
if not (out/'v3_time_postchecks_complete.json').exists():
    raise RuntimeError('Finish V3 before deciding the physical-MC comparisons')
for name in ('v1_c1_time_mc_fork_seed0_u500','v1_c1_mc_fork_seed0_u500'):
    command=[str(root/'.venv/bin/python'),'scripts/hoi/supervise_candidate.py',
             '--spec',str(out/'planned_specs'/(name+'.json'))]
    with (out/'autoresearch.sh').open('a') as stream:
        stream.write('\n'+shlex.join(['env','-u','PYTHONPATH','OMP_NUM_THREADS=1','MUJOCO_GL=egl',*command])+'\n')
    with (out/'autoresearch.jsonl').open('a') as stream:
        stream.write(json.dumps({'wall_time':time.time(),'event':'physical_mc_candidate_started','candidate':name,
            'new_factor':'physical Critic loss weight .25 relative to its matched time/no-time control',
            'automatic_promotion':False})+'\n')
    with (out/(name+'_supervisor.log')).open('x') as log:
        result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
    event={'wall_time':time.time(),'event':'physical_mc_candidate_finished','candidate':name,
           'exit_code':result.returncode,'evidence':str(out/name/'summary.json')}
    with (out/'autoresearch.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
    print(json.dumps(event),flush=True)
    if result.returncode:raise RuntimeError('Candidate failed; inspect its supervisor log')
(out/'physical_mc_screen_complete.json').write_text(json.dumps({'automatic_promotion':False,
    'candidates':['v1_c1_time_mc_fork_seed0_u500','v1_c1_mc_fork_seed0_u500']},indent=2)+'\n')
