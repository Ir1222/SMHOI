"""Compare actual two-hand contact with the unchanged kinematic proximity cue."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from supermimic.data.motion_convert import load_g1_model
from supermimic.hoi.contact_validation import actual_contact, confusion
from supermimic.hoi.reference import sha256
from supermimic.hoi.rewards import ProximityReward
from supermimic.hoi.training_scene import CALIBRATION, profile_manifest
from supermimic.kinematics.g1_fk import G1Kinematics


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluations',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    calibration=json.loads(CALIBRATION.read_text());fk=G1Kinematics(load_g1_model(),device='cpu')
    result={'physical_steps':0,'optimizer_updates':0,'calibration_sha256':sha256(CALIBRATION),'evaluations':[],
        'scope':'Unchanged production proximity on saved next states, compared to force measured over the preceding interval. '
                'Kinematic proximity is not contact probability. No reward/geometry/threshold or training change.'}
    for path in args.evaluations:
        report=json.loads(path.read_text());cfg=json.loads(path.with_name('config.json').read_text())
        payload=torch.load(path.with_name('trajectories.pt'),map_location='cpu',weights_only=True)
        if payload.get('dataset_role','evaluation')!='evaluation' or report.get('dataset_role','evaluation')!='evaluation':
            raise ValueError('Expected recorded evaluation data')
        if payload['source_checkpoint_sha256']!=report['checkpoint_sha256']:raise ValueError('Provenance mismatch')
        manifest=profile_manifest(cfg['profile']);contact=manifest['contact'];reward=cfg['reward']
        cue=ProximityReward(fk,('left_wrist_yaw_link','right_wrist_yaw_link'),contact['target_root_m'],
                            contact['eef_offset_wrist_m'],sigma_pos=reward['sigma_pos'])
        item={'evaluation':str(path),'evaluation_sha256':sha256(path),
            'trajectory_sha256':sha256(path.with_name('trajectories.pt')),'sigma_pos_m':reward['sigma_pos'],
            'weighted_per_step_max':reward['dt']*reward['beta_c'],
            'target_root_m':contact['target_root_m'],'eef_offset_wrist_m':contact['eef_offset_wrist_m'],'episodes':[]}
        for ep,summary in zip(payload['episodes'],report['episodes'],strict=True):
            rows=ep['transitions']
            if ep['start_frame']!=summary['start_frame'] or len(rows)!=summary['steps']:raise ValueError('Alignment differs')
            desired=torch.tensor([bool(r['desired_contact']) for r in rows]);frame=torch.arange(len(rows))+ep['start_frame']+1
            raw=torch.stack([r['force_raw_world'] for r in rows]).numpy()
            measured=actual_contact(raw,calibration['thresholds_N_LR'],calibration['occupancy_cutoffs_LR'])
            if confusion(desired.numpy(),measured['bilateral'])!=summary['contact_bilateral']:raise ValueError('Force metric differs')
            values=cue(torch.stack([r['next_state'] for r in rows]),desired)
            masks={'all_reference_contact':desired,'carry':desired&(frame>=260)&(frame<490),
                   'place':desired&(frame>=490)&(frame<550),
                   'left_missing':desired&~torch.from_numpy(measured['hands'][:,0]),
                   'bilateral_present':desired&torch.from_numpy(measured['bilateral'])}
            record={'start_frame':ep['start_frame'],'scenario':ep.get('scenario'),'subsets':{}}
            for label,mask in masks.items():
                s={'steps':int(mask.sum())}
                if mask.any():s.update(distance_mean_m_LR=values['distance'][mask].mean(0).tolist(),
                    distance_p95_m_LR=torch.quantile(values['distance'][mask],.95,dim=0).tolist(),
                    score_mean_LR=values['per_target'][mask].mean(0).tolist(),
                    proximity_mean=float(values['proximity'][mask].mean()),
                    weighted_proximity_mean=float(values['proximity'][mask].mean())*reward['dt']*reward['beta_c'])
                record['subsets'][label]=s
            item['episodes'].append(record)
        result['evaluations'].append(item)
    if torch.cuda.is_initialized():raise ValueError('Expected a CPU-only diagnostic')
    with args.output.open('x') as f:f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'evaluations':len(result['evaluations']),'physical_steps':0,'optimizer_updates':0}))


if __name__=='__main__':main()
