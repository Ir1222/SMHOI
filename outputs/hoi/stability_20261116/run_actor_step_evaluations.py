"""Six preregistered frame0 Actor-step diagnostics; no optimization or promotion."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

root=Path('/home/han/pyx/SMHOI');p=root/'outputs/hoi/stability_20261116';origin=p/'c1_actor_update_response'
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
jobs=[]
for seed in (0,1):
    for label in ('baseline','quarter','full'):
        output=p/f'r2_c1_{label}_seed{seed}'
        if output.exists():raise FileExistsError(output)
        cmd=[str(root/'.venv/bin/python'),'-u','scripts/hoi/run_source_snapshot.py','--source',str(p/'source_sampled_coverage'),'--script',str(root/'scripts/hoi/evaluate_suite.py'),'--checkpoint',str(origin/(label+'_evaluation.pt')),'--output',str(output),'--starts','0','--seed',str(seed),'--tracking-metrics','--value-calibration']
        jobs.append((label,seed,output,cmd))
with (p/'autoresearch.sh').open('a') as f:
    f.write('\n# Six bounded R2 parameter-step diagnostics, no training\n')
    for *_,cmd in jobs:f.write(shlex.join(['env','-u','PYTHONPATH','OMP_NUM_THREADS=1','MUJOCO_GL=egl',*cmd])+'\n')
with (p/'autoresearch.jsonl').open('a') as f:f.write(json.dumps({'event':'actor_step_full_evaluation_start','wall_time':time.time(),'episodes':6,'maximum_physical_steps':5034,'optimizer_updates':0,'concurrency':3})+'\n')
def run(job):
    label,seed,output,cmd=job;t=time.time()
    with output.with_suffix('.log').open('x') as log:completed=subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
    row={'label':label,'seed':seed,'output':str(output),'exit_code':completed.returncode,'seconds':time.time()-t}
    if completed.returncode==0:
        report=json.loads((output/'evaluation.json').read_text())
        if report['protocol']!='fixed-start-actor-step-probe-v1':raise ValueError('Lost diagnostic intervention metadata')
        row.update(steps=sum(e['steps'] for e in report['episodes']),task_success=report['task_success'])
    print(json.dumps(row),flush=True);return row
rows=[]
with ThreadPoolExecutor(max_workers=3) as pool:
    for job in as_completed([pool.submit(run,j) for j in jobs]):rows.append(job.result())
result={'runs':rows,'automatic_promotion':False,'physical_steps':sum(r.get('steps',0) for r in rows),'optimizer_updates':0}
(p/'R2_FULL_EVALUATION_COMPLETION.json').write_text(json.dumps(result,indent=2)+'\n')
with (p/'autoresearch.jsonl').open('a') as f:f.write(json.dumps({'event':'actor_step_full_evaluation_complete',**result})+'\n')
if any(r['exit_code'] for r in rows):raise SystemExit('One or more diagnostics failed; inspect logs')
