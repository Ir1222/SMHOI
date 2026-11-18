"""Bounded full-state continuation controls after the weight-transfer screen."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--wait-screen', type=Path)
    p.add_argument('--wait-pid', type=int)
    p.add_argument('--variants', nargs='+', choices=('b0', 's1', 's2'), default=['b0','s1','s2'])
    p.add_argument('--actor-updates', type=int, default=500)
    args = p.parse_args()
    if args.actor_updates < 250 or args.actor_updates % 250:
        p.error('Screen budget must be a positive multiple of 250')
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    out = args.output.resolve(); out.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', MUJOCO_GL='egl'); env.pop('PYTHONPATH', None)
    python = str(root/'.venv/bin/python')
    runner = [python, 'scripts/hoi/run_source_snapshot.py', '--source', str(args.source.resolve())]
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    offset = saved['optimizer_steps']['actor']

    def record(event):
        item = {'wall_time':time.time(), **event}
        with (out/'autoresearch.jsonl').open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(json.dumps(item, ensure_ascii=False)+'\n'); stream.flush()
        print(json.dumps(item, ensure_ascii=False), flush=True)

    def execute(command, label):
        with (out/'autoresearch.sh').open('a') as stream:
            stream.write('\n# '+label+'\n'+shlex.join(command)+'\n')
        record({'event':'command_started','label':label,'command':command})
        start = time.monotonic()
        with (out/(label+'.log')).open('x') as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        record({'event':'command_finished','label':label,'exit_code':result.returncode,
                'seconds':time.monotonic()-start})
        if result.returncode:
            raise RuntimeError('Experiment failed; retain evidence: '+label)

    if args.wait_screen:
        record({'event':'waiting_for_transfer_screen','path':str(args.wait_screen)})
        deadline = time.monotonic()+6*3600
        while True:
            if args.wait_screen.exists():
                # Summary is rewritten after each completed variant. An atomic
                # read can race that write, so retry transient parse failures.
                try:
                    done = json.loads(args.wait_screen.read_text())
                    if {r['candidate'] for r in done} == {'b0','s1','s2'}:
                        break
                except json.JSONDecodeError:
                    pass
            if time.monotonic() > deadline:
                raise TimeoutError('Preceding experiment did not finish')
            if args.wait_pid:
                os.kill(args.wait_pid, 0)  # Abort if predecessor exited without completion.
            time.sleep(5)
    summaries = []
    for variant in args.variants:
        name = variant+'f'
        run = root/f'logs/hoi_stability_20261116/{name}_seed0_u{args.actor_updates}'
        if shutil.disk_usage(root).free < 8*1024**3:
            raise RuntimeError('Less than 8 GiB free; stop before a new full-state run')
        execute(runner+['--script','scripts/hoi/train_stability_candidate.py',
            '--output',str(run),'--variant',variant,'--actor-updates',str(args.actor_updates),
            '--fork-from',str(args.checkpoint.resolve())], name+'_train_screen')
        updates = json.loads((run/'updates.json').read_text())
        if updates['actor'] != offset+args.actor_updates or (run/'failure.txt').exists():
            raise RuntimeError('Training budget not completed: '+name)
        evaluations = []
        for additional in sorted({250,args.actor_updates}):
            snapshot = run/f'hoi_eval_actor_{offset+additional:07d}.pt'
            for seed in ((0,1) if additional==args.actor_updates else (0,)):
                label = f'{name}_u{additional}_eval_seed{seed}'
                target = out/label
                execute(runner+['--script','scripts/hoi/evaluate_suite.py',
                    '--checkpoint',str(snapshot),'--output',str(target),'--starts','0','490',
                    '--seed',str(seed),'--value-calibration','--tracking-metrics'],label)
                full = next(e for e in json.loads((target/'evaluation.json').read_text())['episodes']
                            if e['start_frame']==0)
                item = {'new_actor_updates':additional,'seed':seed,'steps':full['steps'],
                    'end_reason':full['end_reason'],'task_success':full['task_success'],
                    'tracking_gate_pass':full['tracking']['tracking_gate_pass'],
                    'root_xy_m':full['tracking']['all']['root_xy_m'],
                    'box_position_m':full['tracking']['all']['box_position_m'],
                    'final_box_error_m':full['tracking']['final_box_error_m'],
                    'evidence':str(target/'evaluation.json')}
                evaluations.append(item)
                record({'event':'fork_physical_evaluation','candidate':name,**item})
        summaries.append({'candidate':name,'source_actor_updates':offset,
                          'training_updates':updates,'evaluations':evaluations})
        temporary = out/'fork_screen_summary.json.tmp'
        temporary.write_text(json.dumps(summaries,indent=2)+'\n')
        temporary.replace(out/'fork_screen_summary.json')
    record({'event':'fork_screen_complete','decision':'no automatic best promotion; long-run validation still required'})


if __name__ == '__main__':
    main()
