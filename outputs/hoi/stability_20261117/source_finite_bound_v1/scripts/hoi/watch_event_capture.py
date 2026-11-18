"""Finish an authorized bounded capture, analyze saved evidence, and commit results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def write(path,data):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);a=p.parse_args()
    m=json.loads(a.manifest.read_text());run=Path(m['run']);out=Path(m['output']);out.mkdir(exist_ok=True,parents=True)
    for script,digest in m['scripts'].items():
        if hashlib.sha256(Path(script).read_bytes()).hexdigest()!=digest:raise ValueError('Postprocessor changed: '+script)
    while True:
        path=run/'learning.jsonl';rows=[]
        if path.exists():
            for line in path.read_text().splitlines():
                try:rows.append(json.loads(line))
                except json.JSONDecodeError:pass  # Writer may be midway through the last record.
        progress={'status':'running','run':str(run),'source':m['source'],'pid':m['pid'],'budget_new_actor_updates':2400,
                  'completed_new_actor_updates':rows[-1]['optimizer_steps']['actor']-3784 if rows else 0,
                  'iteration':rows[-1]['iteration'] if rows else 10000,
                  'max_observed_abs_target_completed_updates':max((max(abs(r['policy']['target/min']),abs(r['policy']['target/max'])) for r in rows),default=None),
                  'updated_unix_time':time.time(),'automatic_promotion':False}
        write(out/'status.json',progress)
        finished=(run/'updates.json').exists()
        alive=Path(f'/proc/{m["pid"]}').exists()
        if finished or not alive:break
        time.sleep(15)
    capture=run/'capture_stop.json';failure=run/'failure.txt'
    status='event_captured' if capture.exists() else ('failed' if failure.exists() or not finished else ('budget_no_event' if progress['completed_new_actor_updates']==2400 else 'incomplete'))
    progress['status']=status
    if (run/'events.jsonl').exists():
        events=[json.loads(l) for l in (run/'events.jsonl').read_text().splitlines()]
        progress['events']=events
        candidates=[e for e in events if e.get('local_diagnostic')]
        if candidates:
            event=candidates[-1];local=event['local_diagnostic'];boundary=event['boundary']
            env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)
            commands=[('chain',[m['python'],'scripts/hoi/run_source_snapshot.py','--source',m['source'],'--script',str(out/'postprocess/analyze_captured_event.py'),'--local',local,'--boundary',boundary,'--output',str(out/'event_chain.json')])]
            if event['reason']=='finite_target_event':
                commands.append(('interventions',[m['python'],'scripts/hoi/run_source_snapshot.py','--source',m['source'],'--script',str(out/'postprocess/intervene_captured_critic.py'),'--local',local,'--boundary',boundary,'--output',str(out/'interventions')]))
            progress['postprocess']={}
            for name,cmd in commands:
                with (out/(name+'.log')).open('x') as stream:
                    result=subprocess.run(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT)
                progress['postprocess'][name]={'command':cmd,'returncode':result.returncode}
    progress['finished_unix_time']=time.time();write(out/'status.json',progress)
    lines=['# R2-E bounded capture result','',f'Status: {status}.',f'Completed new Actor updates: {progress["completed_new_actor_updates"]}/2400; iteration {progress["iteration"]}.',
           '','Source, event boundary paths, actual update counts and postprocessor exit codes: [status.json](status.json).',
           'Event-local comparisons, when available, are diagnostic scratch updates only. They do not establish subsequent full-task improvement or historical 13844 reproduction. No new best and no automatic long-training promotion.']
    if status=='budget_no_event':lines+=['','No threshold event in this bounded run. This does not prove the problem disappeared. Maximum-tail evidence is retained in the run events directory.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    record={'stage':'R2-E','result':status,'new_actor_updates':progress['completed_new_actor_updates'],'evidence':str(out/'status.json'),'decision':'retain evidence; no promotion','timestamp':time.time()}
    ledger=Path('outputs/hoi/stability_20261116/autoresearch.jsonl')
    with ledger.open('a') as stream:stream.write(json.dumps(record)+'\n')
    paths=[out/'status.json',out/'REPORT.md',ledger]
    for path in (out/'event_chain.json',out/'interventions/report.json'):
        if path.exists():paths.append(path)
    subprocess.run(['git','add','--',*map(str,paths)],check=True)
    subprocess.run(['git','commit','--only','-m','Record bounded original10000 HOI event capture and local diagnostics','--',*map(str,paths)],check=True)

if __name__=='__main__':main()
