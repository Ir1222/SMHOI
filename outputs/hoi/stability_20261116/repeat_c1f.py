"""Finish the same supplementary repeats used for S2F, then stop."""
import json, os, shlex, subprocess, time
from pathlib import Path
root=Path('/home/han/pyx/SMHOI');os.chdir(root)
out=root/'outputs/hoi/stability_20261116';deadline=time.monotonic()+600
while not (out/'c1_fork_seed0_u500/summary.json').exists():
    if time.monotonic()>deadline:raise TimeoutError('C1F supervisor has not completed')
    time.sleep(2)
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
for name,seed,scenario in [('c1_fork_u500_eval_seed2',2,False),('c1_fork_u500_validation_00',0,True)]:
    command=[str(root/'.venv/bin/python'),'scripts/hoi/run_source_snapshot.py','--source',str(out/'source_sampled_coverage'),'--script','scripts/hoi/evaluate_suite.py','--checkpoint',str(root/'logs/hoi_stability_20261116/c1_fork_seed0_u500/hoi_eval_actor_0002284.pt'),'--output',str(out/name),'--starts','0','--seed',str(seed),'--tracking-metrics','--value-calibration']
    if scenario:command+=['--scenario-file','docs/hoi/perturbation_scenarios_20261116.json','--scenario-split','validation','--scenario-ids','validation_00']
    with (out/'autoresearch.sh').open('a') as f:f.write('\n'+shlex.join(['env','-u','PYTHONPATH','OMP_NUM_THREADS=1','MUJOCO_GL=egl',*command])+'\n')
    start=time.time()
    with (out/(name+'.log')).open('x') as f:r=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200)
    event={'wall_time':time.time(),'event':'supplementary_evaluation_finished','name':name,'exit_code':r.returncode,'seconds':time.time()-start,'command':command,'evidence':str(out/name/'evaluation.json')}
    with (out/'autoresearch.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    print(json.dumps(event),flush=True)
    if r.returncode:raise RuntimeError('Evaluation failed: '+name)
