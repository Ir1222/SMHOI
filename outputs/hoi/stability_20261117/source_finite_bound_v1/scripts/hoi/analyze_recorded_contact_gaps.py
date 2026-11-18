"""Locate real force-defined hand-contact gaps without changing task thresholds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from supermimic.hoi.contact_validation import actual_contact, confusion
from supermimic.hoi.reference import sha256
from supermimic.hoi.training_scene import CALIBRATION


def intervals(frames):
    if not len(frames):
        return []
    chunks=np.split(frames,np.flatnonzero(np.diff(frames)!=1)+1)
    return [{'first_reached_frame':int(c[0]),'last_reached_frame':int(c[-1]),
             'control_steps':len(c),'seconds':len(c)*.02} for c in chunks]


def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluations',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    calibration=json.loads(CALIBRATION.read_text())
    result={'physical_steps':0,'optimizer_updates':0,'calibration_sha256':sha256(CALIBRATION),
        'thresholds_N_LR':calibration['thresholds_N_LR'],'occupancy_cutoffs_LR':calibration['occupancy_cutoffs_LR'],
        'scope':'Recomputed original force contact definition; reached t+1 reference labels. No smoothing or threshold changes.',
        'evaluations':[]}
    for path in args.evaluations:
        report=json.loads(path.read_text());trajectory=path.with_name('trajectories.pt')
        payload=torch.load(trajectory,map_location='cpu',weights_only=True)
        if payload['source_checkpoint_sha256']!=report['checkpoint_sha256']:
            raise ValueError('Evaluation and trajectory checkpoint identity differs')
        if payload.get('dataset_role','evaluation')!='evaluation' or report.get('dataset_role','evaluation')!='evaluation':
            raise ValueError('Expected recorded evaluation data')
        item={'evaluation':str(path),'evaluation_sha256':sha256(path),'trajectory_sha256':sha256(trajectory),'episodes':[]}
        for ep,summary in zip(payload['episodes'],report['episodes'],strict=True):
            rows=ep['transitions']
            if ep['start_frame']!=summary['start_frame'] or len(rows)!=summary['steps']:
                raise ValueError('Episode alignment differs')
            raw=torch.stack([r['force_raw_world'] for r in rows]).numpy()
            measured=actual_contact(raw,calibration['thresholds_N_LR'],calibration['occupancy_cutoffs_LR'])
            desired=np.array([bool(r['desired_contact']) for r in rows])
            if confusion(desired,measured['bilateral'])!=summary['contact_bilateral']:
                raise ValueError('Contact recomputation differs from original evaluation')
            frame=np.arange(len(rows))+ep['start_frame']+1
            record={'start_frame':ep['start_frame'],'steps':len(rows),'bilateral_recall':summary['contact_bilateral']['recall'],
                    'scenario':ep.get('scenario'),'phases':{},'missing_hands':{}}
            for phase,(lo,hi) in {'approach':(1,260),'carry':(260,490),'place':(490,550),'release':(550,620),'return':(620,840)}.items():
                mask=desired&(frame>=lo)&(frame<hi)
                record['phases'][phase]={'reference_contact_steps':int(mask.sum())}
                if mask.any():
                    record['phases'][phase].update(hand_recall_LR=measured['hands'][mask].mean(0).tolist(),
                                                  bilateral_recall=float(measured['bilateral'][mask].mean()))
            for hand,label in enumerate(('left','right')):
                missing=desired&~measured['hands'][:,hand]
                force=measured['magnitude_N'][missing,:,hand]
                record['missing_hands'][label]={'steps':int(missing.sum()),'intervals':intervals(frame[missing]),
                    'all_four_net_forces_zero_steps':int((force==0).all(1).sum()),
                    'net_force_max_N':float(force.max()) if len(force) else None}
            item['episodes'].append(record)
        result['evaluations'].append(item)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('x') as f:f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'evaluations':len(result['evaluations']),'physical_steps':0,'optimizer_updates':0}))


if __name__=='__main__':main()
