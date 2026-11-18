"""Unfitted finite-horizon value rescaling on saved rollouts, not an algorithm test."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analyze_value_calibration import PHASES, absorbing, discounted_returns, digest


def statistics(value,truth):
    error=value-truth
    return {'states':len(error),'bias':float(error.mean()),'rmse':float(np.sqrt(np.mean(error**2)))}


def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluations',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    result={'formula':'V_scaled(s,t) = (1 - gamma**(clip_transitions - frame_t)) * V_saved(s,t)',
        'parameters_fitted':0,'physical_steps':0,'optimizer_updates':0,
        'scope':'One declared stationary-return approximation. Recorded values were not trained as infinite-horizon values. '
                'Observed rewards are used only for scoring. Natural clip end is known; earlier failure is not supplied to the factor. '
                'No change to Actor/WM, no policy improvement or calibrated Actor-gradient claim.',
        'evaluations':[]}
    for path in args.evaluations:
        report=json.loads(path.read_text());trajectory=path.with_name('trajectories.pt')
        payload=torch.load(trajectory,map_location='cpu',weights_only=True)
        cfg=json.loads(path.with_name('config.json').read_text());ref=Path(cfg['reference'])
        if payload.get('dataset_role','evaluation')!='evaluation' or report.get('dataset_role','evaluation')!='evaluation':
            raise ValueError('Expected evaluation data, never training targets')
        if payload['source_checkpoint_sha256']!=report['checkpoint_sha256'] or payload['reference_sha256']!=digest(ref):
            raise ValueError('Trajectory/checkpoint/reference provenance differs')
        with np.load(ref,allow_pickle=False) as data:clip_transitions=len(data['object_pos_w'])-1
        item={'evaluation':str(path),'evaluation_sha256':digest(path),'trajectory_sha256':digest(trajectory),
              'clip_transitions':clip_transitions,'episodes':[]}
        for ep,summary in zip(payload['episodes'],report['episodes'],strict=True):
            rows=ep['transitions'];n=len(rows)
            if not n or n!=summary['steps'] or ep['start_frame']!=summary['start_frame'] or ep.get('scenario')!=summary.get('scenario'):
                raise ValueError('Episode alignment differs')
            if not absorbing(summary['end_reason']):raise ValueError('Need observed absorbing terminal')
            frames=np.arange(n)+ep['start_frame'];remaining=clip_transitions-frames
            if (remaining<1).any() or ('clip_end' in summary['end_reason'] and remaining[-1]!=1):
                raise ValueError('Reference length and observed frames differ')
            gamma=summary['critic_physical_return_calibration']['gamma']
            truth=discounted_returns([r['reward'] for r in rows],gamma)
            value=np.array([float(r['critic_value_start']) for r in rows]);factor=-np.expm1(np.log(gamma)*remaining)
            scaled=value*factor
            original=statistics(value,truth)
            if not np.isclose(original['rmse'],summary['critic_physical_return_calibration']['rmse'],rtol=1e-6,atol=1e-6):
                raise ValueError('Original calibration reconstruction differs')
            record={'start_frame':ep['start_frame'],'end_reason':summary['end_reason'],'scenario':ep.get('scenario'),
                    'original':original,'scaled':statistics(scaled,truth),'phases':{},
                    'last_observed_state':{'frame':int(frames[-1]),'natural_remaining':int(remaining[-1]),
                       'factor':float(factor[-1]),'original_value':float(value[-1]),'scaled_value':float(scaled[-1]),
                       'observed_return':float(truth[-1])}}
            for name,(lo,hi) in PHASES.items():
                mask=(frames>=lo)&(frames<hi)
                if mask.any():record['phases'][name]={'original':statistics(value[mask],truth[mask]),'scaled':statistics(scaled[mask],truth[mask])}
            item['episodes'].append(record)
        result['evaluations'].append(item)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('x') as f:f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'evaluations':len(result['evaluations']),'parameters_fitted':0,'physical_steps':0,'optimizer_updates':0}))


if __name__=='__main__':main()
