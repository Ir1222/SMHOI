"""Decompose saved Box error into root translation and relative placement error.

This is an algebraic diagnostic in world axes, not a physically executed correction.
It does not change reference timestamps, rewards, policies, or acceptance metrics.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

PHASES={'all':(1,840),'approach':(1,260),'carry':(260,490),
        'place':(490,550),'release':(550,620),'return':(620,840)}


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def analyze(path):
    report=json.loads(path.read_text())
    if report.get('dataset_role','evaluation')!='evaluation':raise ValueError('Expected evaluation data')
    config=json.loads(path.with_name('config.json').read_text())
    payload=torch.load(path.with_name('trajectories.pt'),map_location='cpu',weights_only=True)
    reference_path=Path(config['reference'])
    if payload['reference_sha256']!=digest(reference_path) or payload['source_checkpoint_sha256']!=report['checkpoint_sha256']:
        raise ValueError('Recorded trajectory provenance mismatch')
    reference=np.load(reference_path,allow_pickle=False)
    root_index=list(reference['body_names']).index('pelvis')
    episodes=[]
    for episode,measured in zip(payload['episodes'],report['episodes'],strict=True):
        if episode['start_frame']!=measured['start_frame']:raise ValueError('Episode alignment mismatch')
        states=torch.stack([r['next_state'] for r in episode['transitions']]).numpy().astype(np.float64)
        frames=np.arange(episode['start_frame']+1,episode['start_frame']+len(states)+1)
        root_error=states[:,:3]-reference['body_pos_w'][frames,root_index].astype(np.float64)
        box_error=states[:,71:74]-reference['object_pos_w'][frames].astype(np.float64)
        # Check the reference/root interpretation against independently saved scores.
        for key,values in (('root_xy_m',root_error[:,:2]),('box_position_m',box_error)):
            if not np.isclose(np.linalg.norm(values,axis=1).mean(),measured['tracking']['all'][key]['mean'],atol=1e-6,rtol=1e-6):
                raise ValueError('Decomposition disagrees with saved tracking: '+key)
        phases={}
        for name,(lo,hi) in PHASES.items():
            mask=(frames>=lo)&(frames<hi)
            row={'states':int(mask.sum()),'complete':bool((frames==lo).any() and (frames==hi-1).any())}
            if mask.any():
                r=root_error[mask,:2];b=box_error[mask,:2];relative=b-r
                root_mse=float(np.mean(np.sum(r*r,axis=1)))
                rel_mse=float(np.mean(np.sum(relative*relative,axis=1)))
                cross=float(2*np.mean(np.sum(r*relative,axis=1)))
                box_mse=float(np.mean(np.sum(b*b,axis=1)))
                if not np.isclose(box_mse,root_mse+rel_mse+cross,atol=1e-12):
                    raise ValueError('Translation-error identity failed')
                row.update(root_xy_rms_m=root_mse**.5,box_xy_rms_m=box_mse**.5,
                    relative_box_root_xy_rms_m=rel_mse**.5,cross_term_m2=cross,
                    root_error_mean_xy_m=r.mean(0).tolist(),box_error_mean_xy_m=b.mean(0).tolist(),
                    relative_error_mean_xy_m=relative.mean(0).tolist(),
                    box_z_mean_error_m=float(box_error[mask,2].mean()),
                    root_z_mean_error_m=float(root_error[mask,2].mean()))
            phases[name]=row
        episodes.append({'start_frame':episode['start_frame'],'scenario':episode.get('scenario'),
                         'task_success':measured['task_success'],'end_reason':measured['end_reason'],'phases':phases})
    return {'evaluation':str(path),'evaluation_sha256':digest(path),
            'checkpoint_sha256':report['checkpoint_sha256'],'episodes':episodes}


def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluations',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    result={'scope':__doc__,'identity':'E||box_error_xy||^2 = E||root_error_xy||^2 + E||relative_error_xy||^2 + 2E[root_error_xy dot relative_error_xy]',
            'physical_steps':0,'optimizer_updates':0,'evaluations':[analyze(p) for p in args.evaluations]}
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'evaluations':len(result['evaluations']),'physical_steps':0,'optimizer_updates':0}))


if __name__=='__main__':main()
