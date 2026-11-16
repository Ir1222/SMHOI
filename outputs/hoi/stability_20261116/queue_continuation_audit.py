"""Run bounded controls after the full-state screen releases the GPU."""
import json
import os
from pathlib import Path
import subprocess
import time

root = Path('/home/han/pyx/SMHOI'); os.chdir(root)
out = root/'outputs/hoi/stability_20261116'
deadline = time.monotonic()+4*3600
while True:
    try:
        done = json.loads((out/'fork_screen_summary.json').read_text())
        if {r['candidate'] for r in done} == {'b0f','s1f','s2f'}: break
    except (FileNotFoundError,json.JSONDecodeError): pass
    os.kill(2424294,0)
    if time.monotonic()>deadline: raise TimeoutError('Fork screen did not complete')
    time.sleep(5)
env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
for label,source,mode in (
    ('old_repeat0','baseline_source','strict_resume'),
    ('old_repeat1','baseline_source','strict_resume'),
    ('fork_original','source_time_check','fork_original'),
    ('fork_transaction','source_time_check','fork_transaction')):
    destination=out/'continuation_audit'/label
    command=[str(root/'.venv/bin/python'),'scripts/hoi/run_source_snapshot.py','--source',str(out/source),
        '--script','scripts/hoi/check_continuation_boundary.py','--checkpoint',
        str(root/'logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt'),
        '--output',str(destination),'--mode',mode,'--actor-updates','5']
    destination.parent.mkdir(exist_ok=True,parents=True)
    print(json.dumps({'event':'started','label':label,'command':command}),flush=True)
    with (destination.parent/(label+'.log')).open('x') as stream:
        result=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
    print(json.dumps({'event':'finished','label':label,'exit_code':result.returncode}),flush=True)
    if result.returncode: raise RuntimeError(label+' failed; inspect evidence')
subprocess.run([str(root/'.venv/bin/python'),'scripts/hoi/compare_continuation_audit.py','--directory',str(out/'continuation_audit')],env=env,check=True)
(out/'continuation_audit'/'complete.json').write_text(json.dumps({'labels':
    ['old_repeat0','old_repeat1','fork_original','fork_transaction'],'automatic_promotion':False})+'\n')
