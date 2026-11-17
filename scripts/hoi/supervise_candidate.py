"""Run one declared candidate, evaluate completed snapshots, stop sustained collapse.

The supervisor only signals its own training child. It never changes hyperparameters
or resumes an earlier best checkpoint inside the same run.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import torch


def severe_regression(episode, limits):
    if episode['start_frame']!=0 or episode.get('tracking') is None:
        raise ValueError('Early stopping requires measured frame0 tracking')
    metrics=episode['tracking']
    reasons=[]
    if episode['end_reason']!='clip_end' or episode['steps']!=839:
        reasons.append('incomplete_full_task')
    for key,value in (('root_mean_m',metrics['all']['root_xy_m']['mean']),
                      ('box_mean_m',metrics['all']['box_position_m']['mean']),
                      ('box_final_m',metrics['final_box_error_m'])):
        if value>limits[key]:reasons.append(key)
    return reasons


def complete_events(path):
    if not path.exists():return []
    result=[]
    for line in path.read_text().splitlines():
        try:result.append(json.loads(line))
        except json.JSONDecodeError:pass  # A concurrent append may not be complete yet.
    return result


def checkpoint_iteration(saved):
    """Native HOI full states store environment progress inside counters."""
    if saved.get('artifact_kind')!='training state':
        raise ValueError('Environment budget requires a full training state')
    return saved['counters']['iteration']


def interaction_budget(saved,initial_iteration,collection_events,frozen_start_events=()):
    final_iteration=checkpoint_iteration(saved)
    if final_iteration<initial_iteration:
        raise ValueError('Final checkpoint precedes this experiment segment')
    return {'initial_iteration':initial_iteration,'final_iteration':final_iteration,
            'training_environment_transitions':(final_iteration-initial_iteration)*saved['config']['env']['num_envs'],
            'extra_critic_training_transitions':sum(e['samples'] for e in collection_events),
            'extra_frozen_start_training_transitions':sum(e['samples'] for e in frozen_start_events)}



def failure_summary(run, *, inherited, target, error, returncode):
    """Persist a terminal outcome without inventing a final checkpoint/evaluation."""
    context_path = run / 'failure_context.json'
    updates_path = run / 'updates.json'
    context = json.loads(context_path.read_text()) if context_path.exists() else {}
    updates = context.get('optimizer_steps')
    if updates is None and updates_path.exists():
        updates = json.loads(updates_path.read_text())
    completed = None if updates is None else updates.get('actor')
    if completed is not None and (not isinstance(completed, int) or completed < inherited):
        raise ValueError('Invalid completed Actor counter in failure evidence')
    training_failed = (run / 'failure.txt').exists() or returncode not in (None, 0)
    return {'status': 'training_failed' if training_failed else 'supervision_failed',
            'reason': str(error), 'exception_type': type(error).__name__,
            'training_returncode': returncode, 'initial_actor_updates': inherited,
            'optimizer_updates': updates,
            'additional_actor_updates': None if completed is None else completed - inherited,
            'target_actor_updates': target,
            'last_complete_iteration': context.get('last_complete_iteration'),
            'final_checkpoint': None, 'automatic_promotion': False,
            'evidence': [str(p) for p in (run / 'failure.txt', context_path, updates_path) if p.exists()],
            'scope': 'Aborted or unverified run. Counters do not certify a final model; '
                     'available intermediate evaluations remain separate evidence.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True)
    args=p.parse_args();spec=json.loads(args.spec.read_text())
    root=Path(__file__).resolve().parents[2];os.chdir(root)
    output=Path(spec['output']).resolve();run=Path(spec['run']).resolve()
    source=Path(spec['source']).resolve();checkpoint=Path(spec['checkpoint']).resolve()
    if spec['mode'] not in ('initialize','fork','resume') or spec['actor_updates']<1:
        raise ValueError('Explicit initialize/fork/resume and positive additional Actor budget required')
    limits=spec['early_stop']['limits'];patience=spec['early_stop']['patience']
    if set(limits)!={'root_mean_m','box_mean_m','box_final_m'} or any(not 0<x<float('inf') for x in limits.values()) or patience<2:
        raise ValueError('Predeclared finite early-stop limits and patience>=2 required')
    if run.exists():raise FileExistsError(run)
    output.mkdir(exist_ok=False,parents=True)
    (output/'experiment_spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    inherited=0 if spec['mode']=='initialize' else saved['optimizer_steps']['actor']
    initial_iteration=0 if spec['mode']=='initialize' else checkpoint_iteration(saved)
    target=inherited+spec['actor_updates']
    experiment_offset=inherited if spec['mode']!='resume' else saved['config'].get('stability',{}).get('actor_update_offset',0)
    python=str(root/'.venv/bin/python')
    runner=[python,'scripts/hoi/run_source_snapshot.py','--source',str(source)]
    if spec['mode'] in ('initialize','fork'):
        origin_flag='--initialize' if spec['mode']=='initialize' else '--fork-from'
        command=runner+['--script','scripts/hoi/train_stability_candidate.py','--output',str(run),
            '--variant',spec['variant'],'--actor-updates',str(spec['actor_updates']),origin_flag,str(checkpoint)]
        allowed={'full_start_ratio','phase_uniform_ratio','normalized_hard_ratio','actor_lr','critic_lr','policy_gamma',
                 'actor_decay_updates','physical_critic_weight','target_critic_tau','actor_use_target_critic',
                 'fork_rng_seed','max_hours','checkpoint_interval','seed','critic_remaining_time','initialization_layout','wm_failure_window_ratio',
                 'behavior_anchor_weight','behavior_teacher','critic_horizon_scale','finite_horizon_value_bound','physical_critic_interval','physical_critic_max_age','frozen_start_ratio','frozen_start_interval','frozen_start_max_age'}
        for key,value in spec.get('options',{}).items():
            if key not in allowed:raise ValueError('Unknown candidate option: '+key)
            if (key=='seed' and spec['mode']!='initialize') or (key=='fork_rng_seed' and spec['mode']!='fork'):
                raise ValueError('Seed override must match initialization mode')
            if key=='initialization_layout' and (spec['mode']!='initialize' or value not in ('anchor','legacy')):
                raise ValueError('Source layout applies only to explicit weights-only initialization')
            if isinstance(value,bool):
                if key not in ('actor_use_target_critic','critic_remaining_time','critic_horizon_scale','finite_horizon_value_bound'):raise ValueError('Unexpected boolean option')
                if value:command.append('--'+key.replace('_','-'))
            else:command.extend(('--'+key.replace('_','-'),str(value)))
    else:
        if spec.get('options'):raise ValueError('Strict resume cannot change learning options')
        command=runner+['--script','scripts/hoi/resume_segment.py','--checkpoint',str(checkpoint),
                       '--output',str(run),'--actor-updates',str(target)]
    env=dict(os.environ,OMP_NUM_THREADS='1',MUJOCO_GL='egl');env.pop('PYTHONPATH',None)

    def record(event):
        event={'wall_time':time.time(),**event}
        with (output/'events.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)

    def evaluate(path,actor,seed):
        label=f'actor_{actor:07d}_seed{seed}'
        destination=output/label
        starts=[0,200,350,430,490,650,800] if (actor-experiment_offset)%1000==0 else [0]
        cmd=runner+['--script','scripts/hoi/evaluate_suite.py','--checkpoint',str(path),
            '--output',str(destination),'--starts',*[str(s) for s in starts],'--seed',str(seed),
            '--tracking-metrics','--value-calibration']
        record({'event':'evaluation_started','actor_updates':actor,'seed':seed,'command':cmd})
        with (output/(label+'.log')).open('x') as log:
            result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        if result.returncode:raise RuntimeError('Physical evaluation failed: '+label)
        report=json.loads((destination/'evaluation.json').read_text())
        full=next(e for e in report['episodes'] if e['start_frame']==0)
        reasons=severe_regression(full,limits)
        record({'event':'physical_evaluation','actor_updates':actor,'seed':seed,
                'task_success':full['task_success'],'tracking_gate':full['tracking']['tracking_gate_pass'],
                'severe_regression_reasons':reasons,'evidence':str(destination/'evaluation.json')})
        return reasons

    record({'event':'training_started','command':command,'initial_actor_updates':inherited,'target_actor_updates':target,
            'initial_iteration':initial_iteration,
            'experiment_actor_update_offset':experiment_offset,
            'evaluation_scope':'separate process/RNG; may overlap training on the GPU; wall time includes contention'})
    evaluated=set();streak=0;stopping=False
    with (output/'training.log').open('x') as log:
        child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while True:
                for event in complete_events(run/'evaluation_snapshots.jsonl'):
                    actor=event['actor_updates']
                    if actor<=inherited or (actor,0) in evaluated:continue
                    reasons=evaluate(Path(event['path']),actor,0);evaluated.add((actor,0))
                    streak=streak+1 if reasons else 0
                    if streak>=patience and not stopping:
                        stopping=True
                        record({'event':'sustained_regression_stop','actor_updates':actor,
                                'consecutive_failed_snapshots':streak,'reasons':reasons,
                                'action':'SIGTERM to this supervisor training child; save at complete update boundary'})
                        if child.poll() is None:child.send_signal(signal.SIGTERM)
                if child.poll() is not None:break
                time.sleep(2)
            code=child.wait()
            if code or (run/'failure.txt').exists() or not (run/'updates.json').exists():
                raise RuntimeError('Training failed; inspect '+str(run))
            updates=json.loads((run/'updates.json').read_text())
            completed=updates['actor']
            checkpoints=complete_events(run/'checkpoints.jsonl')
            if not checkpoints:raise RuntimeError('Training ended without a full recovery checkpoint')
            # Inspect the saved full snapshots, never infer the optimizer count
            # from a filename containing environment iterations.
            final=None
            for candidate in sorted(run.glob('hoi_*.pt'),reverse=True):
                if 'eval' in candidate.name:continue
                header=torch.load(candidate,map_location='cpu',weights_only=True,mmap=True)
                if header['optimizer_steps']['actor']==completed:
                    final=candidate;break
            if final is None:raise RuntimeError('No final full snapshot matches completed Actor counter')
            for seed in (0,1):
                if (completed,seed) not in evaluated:
                    evaluate(final,completed,seed);evaluated.add((completed,seed))
            status='stopped_for_regression' if stopping else ('budget_complete' if completed==target else 'budget_incomplete')
            summary={'status':status,'optimizer_updates':updates,'initial_actor_updates':inherited,
                     'additional_actor_updates':completed-inherited,'target_actor_updates':target,
                     **interaction_budget(header,initial_iteration,complete_events(run/'physical_critic.jsonl'),complete_events(run/'frozen_starts.jsonl')),
                     'final_checkpoint':str(final),'automatic_promotion':False}
            (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');record({'event':'supervision_complete',**summary})
        except BaseException as error:
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
                # Do not kill during the resumable checkpoint write.
                child.wait(timeout=180)
            summary = failure_summary(run, inherited=inherited, target=target,
                                      error=error, returncode=child.returncode)
            (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
            record({'event': 'supervision_failed', **summary})
            raise


if __name__=='__main__':
    main()
