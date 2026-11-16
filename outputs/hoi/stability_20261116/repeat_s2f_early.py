"""Additional nominal repeats of the S2F/250 snapshot; separate from train seed."""
import json
import os
from pathlib import Path
import subprocess
import time

root=Path('/home/han/pyx/SMHOI');os.chdir(root)
out=root/'outputs/hoi/stability_20261116'
run=root/'logs/hoi_stability_20261116/s2f_seed0_u500'
actor=2034; deadline=time.monotonic()+3600
while True:
    if (run/'evaluation_snapshots.jsonl').exists():
        events=[]
        for line in (run/'evaluation_snapshots.jsonl').read_text().splitlines():
            try:events.append(json.loads(line))
            except json.JSONDecodeError:pass
        if any(e['actor_updates']==actor for e in events):break
    if time.monotonic()>deadline:raise TimeoutError('No completed 250-update S2F snapshot')
    time.sleep(5)
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
for seed in (1,2):
    label=f's2f_u250_eval_seed{seed}'
    command=[str(root/'.venv/bin/python'),'scripts/hoi/run_source_snapshot.py',
        '--source',str(out/'source_fork_check'),'--script','scripts/hoi/evaluate_suite.py',
        '--checkpoint',str(run/f'hoi_eval_actor_{actor:07d}.pt'),'--output',str(out/label),
        '--starts','0','--seed',str(seed),'--value-calibration','--tracking-metrics']
    print(json.dumps({'event':'started','command':command}),flush=True)
    with (out/(label+'.log')).open('x') as stream:
        result=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=1200)
    print(json.dumps({'event':'finished','label':label,'exit_code':result.returncode}),flush=True)
    if result.returncode:raise RuntimeError('Evaluation failure is not a policy task failure: '+label)
