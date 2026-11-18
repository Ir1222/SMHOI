"""R0 full-size, one-production-update equivalence and recovery audit."""
import argparse
import hashlib
import json
import resource
import shutil
import time
from pathlib import Path

import torch
from compare_training_checkpoints import compare
from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.event_capture import persist_boundary, tensor_bytes
from supermimic.hoi.play import _restore_config
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard


def digest(value):
    if isinstance(value,torch.Tensor):
        x=value.detach().cpu().contiguous()
        return {'shape':list(x.shape),'dtype':str(x.dtype),'sha256':hashlib.sha256(x.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
    if isinstance(value,dict):return {str(k):digest(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [digest(v) for v in value]
    return value


def diff_config(a,b,prefix=''):
    result=[]
    for k in sorted(a.keys()|b.keys()):
        x,y=a.get(k),b.get(k);p=prefix+k
        if isinstance(x,dict) and isinstance(y,dict):result.extend(diff_config(x,y,p+'.'))
        elif x!=y:result.append({'field':p,'source':x,'target':y})
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    source=torch.load(args.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    cfg=_restore_config(HOITrainConfig(),source['config'])
    cfg.log_root=args.output;cfg.run_name='runtime';cfg.resume=cfg.initialize_from=cfg.initialize_anchor_from=None
    cfg.fork_from=args.checkpoint;cfg.stability.enabled=cfg.stability.capture_events=True
    cfg.stability.actor_update_offset=source['optimizer_steps']['actor'];cfg.stability.stop_after_actor_updates=source['optimizer_steps']['actor']+1
    cfg.schedule.checkpoint_interval=1000000
    with SolverGuard() as guard:
        t=HOITrainer(cfg,guard)
        try:
            trace=[]
            sample_trace=[]
            sample=t.buffer._sample_from_mask
            def traced_sample(mask,n):
                before=digest(ck.rng_state())
                result=sample(mask,n)
                sample_trace.append({'mask':digest(mask),'rng_before':before,'rng_after':digest(ck.rng_state()),
                                     'indices':ck.cpu_tree(result)})
                return result
            t.buffer._sample_from_mask=traced_sample
            for name,opt in ck.optimizers(t).items():
                model=getattr(t,{'actor':'policy','critic':'critic','wm':'wm'}[name])
                def before(opt,a,k,name=name,model=model):
                    trace.append({'optimizer':name,'lr':opt.param_groups[0]['lr'],'gradients':digest([p.grad for p in model.parameters()])})
                opt.register_step_pre_hook(before)
            original=t.policy_trainer.critic_batch
            def batch(*a,**k):
                result=original(*a,**k);trace.append({'critic_batch':digest(result)});return result
            t.policy_trainer.critic_batch=batch
            def state():
                return {'models':digest(ck.model_states(t)), 'optimizers':digest({k:o.state_dict() for k,o in ck.optimizers(t).items()}),
                        'counters':dict(t.learning_safety.steps),'num_updates':t.num_updates,'utd':t._utd_acc,
                        'rng':digest(ck.rng_state()),'samples':digest(t._event_sample_indices),'trace':list(trace)}
            t.run();boundary=t._event_boundary;first=state();recorded=ck.cpu_tree(t._event_sample_indices)
            torch.save(sample_trace,args.output/'samples_first.pt');sample_trace.clear()
            record=persist_boundary(t,'r0_benchmark')
            del t._event_tail
            ck.restore(t,boundary);restored=ck.snapshot(t)
            keys=('models','optimizers','runtime','rng','counters','startup','loop_phase','loop_observation')
            diffs,counts=compare({k:boundary[k] for k in keys},{k:restored[k] for k in keys});del restored
            trace.clear();t.run();second=state()
            torch.save(sample_trace,args.output/'samples_repeat.pt');sample_trace.clear()
            repeats,_=compare(first,second)
            # GPU multinomial can differ despite identical mask and RNG. Replay the
            # recorded rows explicitly; do not silently redefine ordinary resume.
            ck.restore(t,boundary);t._event_replay_indices=recorded
            trace.clear();t.run();fixed_repeat=state()
            fixed_diffs,_=compare(first,fixed_repeat)
            # Same recorded data and original updater, preserving ordinary RNG draws.
            ck.restore(t,boundary);cfg.stability.capture_events=False;cfg.stability.enabled=False
            t._event_sample_indices=[];trace.clear();t.run();plain=state()
            parity,_=compare(first,plain)
            native=[]
            for _ in range(2):
                ck.restore(t,boundary) if cfg.stability.enabled else None
                # Restore under the exact config contract before native repeats.
                cfg.stability.enabled=cfg.stability.capture_events=True;ck.restore(t,boundary)
                obs=t._pending_observation;t.env.resume_pending=False
                with torch.no_grad():
                    action=t.act(obs);t.env.step(action)
                native.append(ck.cpu_tree({'action':action,'qpos':t.env.raw.sim.data.qpos[:],'qvel':t.env.raw.sim.data.qvel[:]}))
            native_diffs,_=compare(*native)
            report={'source':str(args.checkpoint),'source_counters':source['counters'],'source_steps':source['optimizer_steps'],
                    'config_diff':diff_config(source['config'],ck.config_contract(cfg)),
                    'load_differences':diffs,'load_compared':counts,'repeat_update_differences':repeats,'recorded_index_repeat_differences':fixed_diffs,'original_update_differences':parity,
                    'native_repeat_differences':native_diffs,'boundary_cost':record,'trace':first,
                    'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'disk_free_bytes':shutil.disk_usage(args.output).free,
                    'pass':not (diffs or fixed_diffs or parity),
                    'scope':'Exact tensor restoration; update equivalence requires explicit recorded-index replay. Raw GPU sampling repeat differences are retained, not hidden.'}
            (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps({k:v for k,v in report.items() if k not in ('trace','config_diff','repeat_update_differences','original_update_differences')},indent=2))
            assert report['pass']
        finally:t.close()

if __name__=='__main__':main()
