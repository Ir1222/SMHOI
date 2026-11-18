"""Replay saved value inputs through online and EMA Critic, without physics or fitting."""
import argparse
import json
from pathlib import Path

import torch

from analyze_value_calibration import PHASES, absorbing, discounted_returns
from supermimic.hoi.play import PlayConfig, load_play_source, validate_play_identity
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard


def stats(predicted,truth):
    error=predicted-truth
    return {'states':len(error),'value_mean':float(predicted.mean()),'return_mean':float(truth.mean()),
            'bias':float(error.mean()),'rmse':float(error.square().mean().sqrt())}


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    report=json.loads(args.evaluation.read_text());trajectory=args.evaluation.with_name('trajectories.pt')
    payload=torch.load(trajectory,map_location='cpu',weights_only=True);checkpoint=Path(report['checkpoint'])
    if payload.get('dataset_role','evaluation')!='evaluation' or report.get('dataset_role','evaluation')!='evaluation':
        raise ValueError('Expected evaluation data')
    if sha256(checkpoint)!=report['checkpoint_sha256'] or payload['source_checkpoint_sha256']!=report['checkpoint_sha256']:
        raise ValueError('Recorded evaluation/source provenance differs')
    cfg,saved=load_play_source(PlayConfig(checkpoint,args.output/'runtime'))
    model_names=('wm','policy','critic')+(('target_critic',) if cfg.stability.target_critic_tau is not None else ())
    if payload['reference_sha256']!=saved['identity']['reference_sha256']:raise ValueError('Reference identity differs')
    args.output.mkdir(exist_ok=False,parents=True)
    result={'evaluation':str(args.evaluation),'evaluation_sha256':sha256(args.evaluation),'trajectory_sha256':sha256(trajectory),
        'checkpoint_sha256':report['checkpoint_sha256'],'physical_steps':0,'optimizer_updates':0,
        'actor_value_network':'target_critic' if cfg.stability.actor_use_target_critic else 'critic','episodes':[],
        'scope':'Frozen saved online/EMA values on the same observed policy trajectory; no fitted correction or new rollout. '
                'Single-state inference matches the original recorder shape. No claim of calibrated Actor gradients.'}
    with SolverGuard() as guard:
        owner=HOITrainer(cfg,guard)
        try:
            validate_play_identity(saved,owner.identity)
            for name in model_names:
                getattr(owner,name).load_state_dict(saved['models'][name],strict=True);getattr(owner,name).eval()
            for ep,summary in zip(payload['episodes'],report['episodes'],strict=True):
                rows=ep['transitions'];count=len(rows)
                if not count or count!=summary['steps'] or ep['start_frame']!=summary['start_frame'] or ep.get('scenario')!=summary.get('scenario'):
                    raise ValueError('Episode alignment differs')
                if not absorbing(summary['end_reason']):raise ValueError('Need observed absorbing terminal')
                states=torch.stack([r['state'] for r in rows]).to(owner.device)
                actions=torch.stack([r['previous_clean_action'] for r in rows]).to(owner.device)
                xi=torch.stack([r['xi'] for r in rows]).to(owner.device)
                frames=torch.arange(ep['start_frame'],ep['start_frame']+count,device=owner.device);clip=torch.zeros_like(frames)
                truth=torch.tensor(discounted_returns([r['reward'] for r in rows],cfg.policy_trainer.gamma),dtype=torch.float64)
                original=torch.tensor([float(r['critic_value_start']) for r in rows],dtype=torch.float64)
                record={'start_frame':ep['start_frame'],'end_reason':summary['end_reason'],'scenario':ep.get('scenario'),'networks':{}}
                for name in (('critic','target_critic') if hasattr(owner,'target_critic') else ('critic',)):
                    owner.recorder.critic=getattr(owner,name)
                    values=torch.cat([owner.recorder.value(states[i:i+1],actions[i:i+1],clip[i:i+1],frames[i:i+1],xi[i:i+1])
                                      for i in range(count)]).cpu().double()
                    if name=='critic':
                        record['online_reconstruction_max_abs_error']=float((values-original).abs().max())
                        torch.testing.assert_close(values,original,atol=1e-5,rtol=1e-5)
                    measured=stats(values,truth);measured['phases']={}
                    for phase,(lo,hi) in PHASES.items():
                        mask=((frames>=lo)&(frames<hi)).cpu()
                        if mask.any():measured['phases'][phase]=stats(values[mask],truth[mask])
                    measured['last_observed_state']={'frame':int(frames[-1]),'value':float(values[-1]),'observed_return':float(truth[-1])}
                    record['networks'][name]=measured
                result['episodes'].append(record)
            owner.recorder.critic=owner.critic
            for name in model_names:
                for key,value in getattr(owner,name).state_dict().items():
                    if not torch.equal(value.cpu(),saved['models'][name][key]):raise ValueError('Probe modified model state')
            if any(owner.learning_safety.steps.values()):raise ValueError('Unexpected optimizer step')
            (args.output/'value_networks.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            print(json.dumps({'episodes':len(result['episodes']),'physical_steps':0,'optimizer_updates':0}))
        finally:
            owner.recorder.critic=owner.critic
            owner.close()


if __name__=='__main__':main()
