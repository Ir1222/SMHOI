"""Frozen Critic fit on successive training-only MC collections; never optimize."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from supermimic.hoi.physical_critic import ingest_training_episodes
from supermimic.hoi.play import PlayConfig, load_play_source, validate_play_identity
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard


def stats(prediction,target,delta):
    error=prediction-target
    return {'states':len(error),'value_mean':float(prediction.mean()),'return_mean':float(target.mean()),
            'bias':float(error.mean()),'rmse':float(error.square().mean().sqrt()),
            'huber':float(F.huber_loss(prediction,target,delta=delta))}


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    cfg,final=load_play_source(PlayConfig(args.checkpoint,args.output/'runtime'))
    if not cfg.physical_critic.weight:raise ValueError('Expected a physical-MC candidate')
    model_names=('wm','policy','critic')+(('target_critic',) if cfg.stability.target_critic_tau is not None else ())
    if any(name not in final['models'] for name in model_names):raise ValueError('Missing configured model state')
    events=[json.loads(line) for line in (args.run/'physical_critic.jsonl').read_text().splitlines()]
    if not events:raise ValueError('No actual physical training collection')
    args.output.mkdir(exist_ok=False,parents=True)
    result={'checkpoint_sha256':sha256(args.checkpoint),'final_actor_updates':final['optimizer_steps']['actor'],
            'physical_steps':0,'optimizer_updates':0,'collections':[],
            'scope':'Frozen fitting diagnostic on training-role MC data. Old targets are returns of their collection policy, '
                    'not current-policy returns at old states. No fitting, optimizer step or physical rollout.'}
    with SolverGuard() as guard:
        owner=HOITrainer(cfg,guard)
        try:
            validate_play_identity(final,owner.identity)
            for name in model_names:
                getattr(owner,name).load_state_dict(final['models'][name],strict=True);getattr(owner,name).eval()
            for event in events:
                directory=Path(event['output']);report=json.loads((directory/'evaluation.json').read_text())
                payload=torch.load(directory/'trajectories.pt',map_location='cpu',weights_only=True)
                source=Path(report['checkpoint'])
                if sha256(source)!=event['source_checkpoint_sha256']:raise ValueError('Collected snapshot changed')
                teacher=torch.load(source,map_location='cpu',weights_only=True,mmap=True)
                if teacher['features']!=final['features']:raise ValueError('Cache fit needs matching Critic schemas')
                ingest_training_episodes(owner,payload,report,event['source_checkpoint_sha256'],event['actor_updates'])
                cache=owner.physical_value_cache;n=int(cache.count)
                inputs=tuple(getattr(cache,key)[:n] for key in ('features','goals','xi','root'));target=cache.targets[:n]
                owner.critic.load_state_dict(teacher['models']['critic'],strict=True);teacher_values=owner.critic(*inputs)
                owner.critic.load_state_dict(final['models']['critic'],strict=True);final_values=owner.critic(*inputs)
                if event['actor_updates']==final['optimizer_steps']['actor']:
                    torch.testing.assert_close(final_values,teacher_values,atol=0,rtol=0)
                row={'collection_actor_updates':event['actor_updates'],'collection_checkpoint_sha256':event['source_checkpoint_sha256'],
                     'evaluation_sha256':sha256(directory/'evaluation.json'),'trajectory_sha256':sha256(directory/'trajectories.pt'),
                     'samples':n,'collection_critic':stats(teacher_values,target,cfg.stability.huber_delta),
                     'final_critic':stats(final_values,target,cfg.stability.huber_delta),'episodes':[]}
                target_values=owner.target_critic(*inputs) if hasattr(owner,'target_critic') else None
                if target_values is not None:
                    row['final_target_critic']=stats(target_values,target,cfg.stability.huber_delta)
                offset=0
                for ep in payload['episodes']:
                    count=len(ep['transitions']);frames=torch.arange(ep['start_frame'],ep['start_frame']+count,device=owner.device)
                    a=final_values[offset:offset+count];b=target[offset:offset+count];phases={};target_phases={}
                    for name,(lo,hi) in {'carry':(260,490),'place':(490,550),'release':(550,620),'return':(620,839),'last50':(789,839)}.items():
                        mask=(frames>=lo)&(frames<hi)
                        if mask.any():
                            phases[name]=stats(a[mask],b[mask],cfg.stability.huber_delta)
                            if target_values is not None:
                                target_phases[name]=stats(target_values[offset:offset+count][mask],b[mask],cfg.stability.huber_delta)
                    final_state=ep['transitions'][-1]['next_state']
                    row['episodes'].append({'start_frame':ep['start_frame'],'steps':count,'phases':phases,'target_phases':target_phases,
                        'final_root_xy_m':final_state[:2].tolist(),'final_box_xyz_m':final_state[71:74].tolist()})
                    offset+=count
                if offset!=n:raise ValueError('Cache ordering differs from collected episodes')
                result['collections'].append(row)
            for name in model_names:
                for key,value in getattr(owner,name).state_dict().items():
                    if not torch.equal(value.cpu(),final['models'][name][key]):raise ValueError('Diagnostic modified final model')
            if any(owner.learning_safety.steps.values()):raise ValueError('Unexpected optimization')
            (args.output/'cache_fit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            print(json.dumps({'collections':len(events),'physical_steps':0,'optimizer_updates':0}))
        finally:owner.close()


if __name__=='__main__':main()
