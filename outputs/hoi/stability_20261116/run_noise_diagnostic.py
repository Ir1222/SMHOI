"""Execute exactly the four predeclared frozen noise episodes, without training."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

root=Path('/home/han/pyx/SMHOI');out=root/'outputs/hoi/stability_20261116'
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
records=[]
for name,label in [('v1_c1_mc_fork_seed0_u500','mc'),('c1_fork_seed0_u500','c1')]:
    spec=json.loads((out/'planned_specs'/f'{name}.json').read_text())
    checkpoint=root/'logs/hoi_stability_20261116'/name/'hoi_eval_actor_0002284.pt'
    for seed in (0,1):
        destination=out/f'noise_probe_{label}_std01_seed{seed}'
        if destination.exists():raise FileExistsError(destination)
        command=[str(root/'.venv/bin/python'),str(root/'scripts/hoi/run_source_snapshot.py'),'--source',spec['source'],
                 '--script',str(root/'scripts/hoi/evaluate_suite.py'),'--checkpoint',str(checkpoint),
                 '--output',str(destination),'--starts','0','--seed',str(seed),'--tracking-metrics','--diagnostic-action-noise-std','0.1']
        with (out/'autoresearch.sh').open('a') as stream:stream.write('\n'+shlex.join(['env','-u','PYTHONPATH','OMP_NUM_THREADS=1','MUJOCO_GL=egl',*command])+'\n')
        started=time.time()
        with destination.with_suffix('.log').open('x') as log:
            result=subprocess.run(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        event={'event':'frozen_noise_diagnostic','wall_time':time.time(),'command':command,'exit_code':result.returncode,'seconds':time.time()-started}
        with (out/'autoresearch.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
        if result.returncode:raise RuntimeError('Noise diagnostic failed; inspect '+str(destination.with_suffix('.log')))
        report=json.loads((destination/'evaluation.json').read_text())
        assert report['protocol']=='fixed-start-action-noise-probe-v1' and report['model_state_unchanged']
        assert not any(report['optimizer_updates_during_evaluation'].values())
        records.append({'model':name,'seed':seed,'evaluation':str(destination/'evaluation.json'),'physical_steps':report['episodes'][0]['steps']})
summary={'records':records,'physical_steps':sum(x['physical_steps'] for x in records),'optimizer_updates':0,'automatic_promotion':False}
assert summary['physical_steps']<=3356
(out/'frozen_noise_diagnostic_complete.json').write_text(json.dumps(summary,indent=2)+'\n')
