"""Decompose actual observed discounted returns without fitting or counterfactual rewards."""
import argparse
import json
from pathlib import Path

import torch
from supermimic.hoi.reference import sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluations',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    result={'physical_steps':0,'optimizer_updates':0,'evaluations':[],
            'scope':'Factual rewards of recorded trajectories, using the original gamma. No reweighting or fitted comparison. '
                    'Frame0 return is not the whole Actor training objective: Replay also samples later starting states.'}
    for path in args.evaluations:
        report=json.loads(path.read_text());payload=torch.load(path.with_name('trajectories.pt'),map_location='cpu',weights_only=True)
        if payload['source_checkpoint_sha256']!=report['checkpoint_sha256']:raise ValueError('Checkpoint differs')
        if payload.get('dataset_role','evaluation')!='evaluation' or report.get('dataset_role','evaluation')!='evaluation':raise ValueError('Need evaluation data')
        item={'evaluation':str(path),'evaluation_sha256':sha256(path),'trajectory_sha256':sha256(path.with_name('trajectories.pt')),'episodes':[]}
        for ep,summary in zip(payload['episodes'],report['episodes'],strict=True):
            rows=ep['transitions'];n=len(rows);cal=summary['critic_physical_return_calibration'];gamma=cal['gamma']
            if n!=summary['steps'] or ep['start_frame']!=summary['start_frame']:raise ValueError('Episode differs')
            reward=torch.tensor([float(r['reward']) for r in rows],dtype=torch.float64);weights=gamma**torch.arange(n,dtype=torch.float64)
            initial=float((reward*weights).sum())
            if abs(initial-cal['initial_measured_discounted_return'])>1e-7:raise ValueError('Observed return differs from evaluation')
            frames=torch.arange(n)+ep['start_frame']+1
            record={'start_frame':ep['start_frame'],'steps':n,'end_reason':summary['end_reason'],'task_success':summary['task_success'],
                    'bilateral_contact_recall':summary['contact_bilateral']['recall'],'gamma':gamma,
                    'undiscounted_return':float(reward.sum()),'discounted_return':initial,'phases':{}}
            for name,lo,hi in [('approach',1,260),('carry',260,490),('place',490,550),('release',550,620),('return',620,840)]:
                mask=(frames>=lo)&(frames<hi);s={'steps':int(mask.sum())}
                if mask.any():s.update(reward_mean=float(reward[mask].mean()),reward_sum=float(reward[mask].sum()),
                    contribution_to_episode_initial_return=float((reward[mask]*weights[mask]).sum()),
                    discount_first=float(weights[mask][0]),discount_last=float(weights[mask][-1]))
                record['phases'][name]=s
            item['episodes'].append(record)
        result['evaluations'].append(item)
    assert not torch.cuda.is_initialized()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'evaluations':len(result['evaluations']),'physical_steps':0,'optimizer_updates':0}))


if __name__=='__main__':main()
