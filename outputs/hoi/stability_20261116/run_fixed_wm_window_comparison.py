"""Run one registered WM on the preselected fixed validation window cases."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

p=argparse.ArgumentParser();p.add_argument('--model',required=True);args=p.parse_args()
root=Path('/home/han/pyx/SMHOI');os.chdir(root);out=root/'outputs/hoi/stability_20261116'
manifest=json.loads((out/'wm_fixed_window_manifest.json').read_text());model=manifest['models'][args.model]
if not Path(model['checkpoint']).exists():raise FileNotFoundError(model['checkpoint'])
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
results=[]
for case,evaluation in manifest['cases'].items():
    label='fixed_wm_'+args.model+'_'+case;destination=out/label
    command=[str(root/'.venv/bin/python'),'scripts/hoi/run_source_snapshot.py','--source',model['source'],
             '--script',str(root/'scripts/hoi/probe_wm_failure_windows.py'),'--evaluation',evaluation,
             '--model-checkpoint',model['checkpoint'],'--output',str(destination)]
    with (out/'autoresearch.sh').open('a') as f:f.write('\n'+shlex.join(['env','-u','PYTHONPATH','OMP_NUM_THREADS=1','MUJOCO_GL=egl',*command])+'\n')
    with (out/(label+'.log')).open('x') as log:r=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
    with (out/'autoresearch.jsonl').open('a') as f:f.write(json.dumps({'event':'fixed_wm_validation','wall_time':time.time(),
        'model':args.model,'case':case,'exit_code':r.returncode,'physical_steps':0,'optimizer_updates':0})+'\n')
    if r.returncode:raise RuntimeError('Fixed WM check failed: '+label)
    results.append(str(destination/'failure_windows.json'))
(out/('fixed_wm_'+args.model+'_complete.json')).write_text(json.dumps({'model':args.model,'results':results},indent=2)+'\n')
