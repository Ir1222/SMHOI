"""Complete predeclared W1 reliability checks after its physical short screen."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

root=Path('/home/han/pyx/SMHOI');os.chdir(root);out=root/'outputs/hoi/stability_20261116'
ready=out/'w1_c1_mc_fork_postchecks_complete.json';deadline=time.monotonic()+3600
while not ready.exists():
    if time.monotonic()>deadline:raise TimeoutError('W1 physical postchecks did not complete')
    time.sleep(2)
summary=json.loads((out/'w1_c1_mc_fork_seed0_u500/summary.json').read_text())
if summary['additional_actor_updates']!=500 or not summary.get('final_checkpoint'):
    (out/'w1_reliability_checks_complete.json').write_text(json.dumps({'status':'skipped_no_final_model','summary':summary},indent=2)+'\n')
    raise SystemExit(0)
source=str(out/'source_wm_failure_screen_v2');python=str(root/'.venv/bin/python')
checkpoint=str(root/'logs/hoi_stability_20261116/w1_c1_mc_fork_seed0_u500/hoi_eval_actor_0002284.pt')
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
commands=[('fixed_wm_w1_500',[python,str(out/'run_fixed_wm_window_comparison.py'),'--model','w1_500']),
 ('w1_failure_coverage',[python,'scripts/hoi/audit_wm_failure_coverage.py','--checkpoint',summary['final_checkpoint'],
                       '--output',str(out/'wm_failure_coverage_w1_mc.json')]),
 ('w1_replay_failure_fit',[python,'scripts/hoi/run_source_snapshot.py','--source',source,
                         '--script',str(root/'scripts/hoi/probe_wm_replay_failure_fit.py'),
                         '--checkpoint',checkpoint,'--replay-checkpoint',summary['final_checkpoint'],
                         '--output',str(out/'w1_mc_replay_failure_fit')])]
for label,command in commands:
    with (out/'autoresearch.sh').open('a') as f:f.write('\n'+shlex.join(['env','-u','PYTHONPATH','OMP_NUM_THREADS=1','MUJOCO_GL=egl',*command])+'\n')
    with (out/(label+'.log')).open('x') as log:r=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
    with (out/'autoresearch.jsonl').open('a') as f:f.write(json.dumps({'event':'w1_final_reliability','label':label,'wall_time':time.time(),
        'exit_code':r.returncode,'physical_steps':0,'optimizer_updates':0})+'\n')
    if r.returncode:raise RuntimeError('W1 reliability check failed: '+label)
(out/'w1_reliability_checks_complete.json').write_text(json.dumps({'status':'complete','automatic_promotion':False,
 'scope':'WM-only fixed validation cases and saved training Replay fitting; no new physical evaluation or optimization.'},indent=2)+'\n')
