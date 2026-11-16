"""Bounded, sequential B0/S1/S2 screening; no automatic best-policy promotion."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--attach-b0',type=Path)
    p.add_argument('--actor-updates',type=int,default=500)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[2]; os.chdir(root)
    out=args.output.resolve(); out.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ, OMP_NUM_THREADS='1',MUJOCO_GL='egl'); env.pop('PYTHONPATH',None)
    python=str(root/'.venv/bin/python')
    runner=[python,'scripts/hoi/run_source_snapshot.py','--source',str(args.source)]

    def record(event):
        event={'wall_time':time.time(),**event}
        with (out/'autoresearch.jsonl').open('a') as stream:
            fcntl.flock(stream,fcntl.LOCK_EX); stream.write(json.dumps(event,ensure_ascii=False)+'\n'); stream.flush()
        print(json.dumps(event,ensure_ascii=False),flush=True)

    def execute(command,label):
        with (out/'autoresearch.sh').open('a') as stream:
            stream.write('\n# '+label+'\n'+shlex.join(command)+'\n')
        record({'event':'command_started','label':label,'command':command})
        started=time.monotonic()
        with (out/(label+'.log')).open('x') as log:
            proc=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        record({'event':'command_finished','label':label,'exit_code':proc.returncode,'seconds':time.monotonic()-started})
        return proc.returncode

    summaries=[]
    for variant in ('b0','s1','s2'):
        run=root/f'logs/hoi_stability_20261116/{variant}_seed0_u{args.actor_updates}'
        if variant=='b0' and args.attach_b0:
            run=args.attach_b0.resolve(); deadline=time.monotonic()+6*3600
            record({'event':'attach_existing_train','candidate':variant,'run':str(run)})
            while not (run/'updates.json').exists():
                if (run/'failure.txt').exists() or time.monotonic()>deadline:
                    break
                time.sleep(5)
        else:
            if shutil.disk_usage(root).free < 8*1024**3:
                raise RuntimeError('Less than 8 GiB free; stop before another full training snapshot')
            command=runner+['--script','scripts/hoi/train_stability_candidate.py',
                '--output',str(run),'--variant',variant,'--actor-updates',str(args.actor_updates)]
            execute(command,variant+'_train_screen')
        failed=(run/'failure.txt').exists()
        if not (run/'updates.json').exists():
            record({'event':'training_failed','candidate':variant,'evidence':str(run),'decision':'retain failure; no promotion'})
            continue
        updates=json.loads((run/'updates.json').read_text())
        record({'event':'training_complete','candidate':variant,'updates':updates,'failed':failed,'run':str(run)})
        if failed or updates['actor'] != args.actor_updates:
            record({'event':'screen_budget_incomplete','candidate':variant,
                    'decision':'retain evidence; exclude from equal-budget comparison'})
            continue
        evaluations=[]
        for step in (250,args.actor_updates):
            checkpoint=run/f'hoi_eval_actor_{step:07d}.pt'
            if not checkpoint.exists():
                continue
            for seed in ((0,1) if step==args.actor_updates else (0,)):
                label=f'{variant}_u{step}_eval_seed{seed}'
                destination=out/label
                command=runner+['--script','scripts/hoi/evaluate_suite.py','--checkpoint',str(checkpoint),
                    '--output',str(destination),'--starts','0','490','--seed',str(seed),
                    '--value-calibration','--tracking-metrics']
                if execute(command,label):
                    raise RuntimeError('Evaluation failed: '+label)
                result=json.loads((destination/'evaluation.json').read_text())
                full=next(x for x in result['episodes'] if x['start_frame']==0)
                item={'actor_updates':step,'seed':seed,'steps':full['steps'],'end_reason':full['end_reason'],
                    'task_success':full['task_success'],'tracking':full['tracking'],
                    'value_calibration':full['critic_physical_return_calibration'],'evidence':str(destination/'evaluation.json')}
                evaluations.append(item)
                record({'event':'physical_evaluation','candidate':variant,**item})
        summaries.append({'candidate':variant,'training_updates':updates,'failed':failed,'evaluations':evaluations})
        (out/'screen_summary.json').write_text(json.dumps(summaries,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    record({'event':'screen_complete','evidence':str(out/'screen_summary.json'),
            'decision':'requires review against frozen baseline; 500 updates cannot certify long-run stability'})


if __name__=='__main__':
    main()
