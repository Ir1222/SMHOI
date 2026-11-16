"""Read-only, exhaustive failure coverage of saved Replay windows; no training RNG."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from supermimic.hoi.replay import HOIReplayBuffer
from supermimic.world_model.heads import AnalyticHeads, ReferenceFrame


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(4*1024*1024):h.update(b)
    return h.hexdigest()


def population(buffer, window, batch_size):
    eligible=buffer.window_mask(window)
    count=int(eligible.sum())
    positives=[int((eligible & buffer._rolled(buffer.fields['physical_failure'],j)).sum()) for j in range(window)]
    if any(positives[:-1]):raise ValueError('Failure inside a full eligible window')
    p=positives[-1]/count if count else None
    return {'eligible_windows':count,'failure_labels_at_each_offset':positives,
            'failure_ending_window_fraction':p,
            'failure_label_fraction_over_all_targets':None if p is None else p/window,
            'expected_failure_labels_per_uniform_minibatch':None if p is None else batch_size*p,
            'probability_minibatch_has_no_failure_label':None if p is None else (1-p)**batch_size}


@torch.no_grad()
def audit(path):
    saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if saved.get('artifact_kind')!='training state':raise ValueError('Need full training checkpoint')
    b=object.__new__(HOIReplayBuffer)
    for name,value in saved['runtime']['replay'].items():setattr(b,name,value)
    b.fields=saved['runtime']['replay_fields'];b.E,b.T=b.valid.shape;b.device=torch.device('cpu')
    valid=b.valid & b.fields['transition_valid'];f=b.fields
    fail=valid & f['physical_failure'];wm=saved['config']['wm_trainer'];k=wm['window']
    eligible=b.window_mask(k);total=int(eligible.sum())
    # Exact physical rule on saved reached poses, using the pinned reference.
    refpath=Path(saved['config']['reference'])
    with np.load(refpath,allow_pickle=False) as ref:
        pelvis=ref['body_names'].tolist().index('pelvis')
        pos=torch.from_numpy(ref['body_pos_w'][:,pelvis].copy())
        quat=torch.from_numpy(ref['body_quat_w'][:,pelvis].copy())
    if int(b.clip[valid].max())!=0:raise ValueError('This audit binds one reference clip')
    near=torch.zeros_like(valid);mismatch=0;feature_max=torch.zeros(2)
    env,row=valid.nonzero(as_tuple=True)
    for ids in torch.arange(len(row)).split(32768):
        e,t=env[ids],row[ids];state=f['next_state'][e,t];frame=b.frame[e,t]+1
        ref=ReferenceFrame(None,None,None,None,pos[frame],quat[frame])
        features=AnalyticHeads.termination_features(state[:,:3],state[:,3:7],ref).abs()
        physical=(features[:,0]>.25)|(features[:,1]>.8)
        mismatch+=int((physical!=f['robot_failure'][e,t]).sum())
        near[e,t]=(features[:,0]>=.20)|(features[:,1]>=.64)
        feature_max=torch.maximum(feature_max,features.max(0).values)
    if mismatch:raise ValueError('Saved Robot failure labels differ from exact physical rule')
    sampled_near=sum(int((eligible & b._rolled(near,j)).sum()) for j in range(k))
    windows={str(h):population(b,h,wm['batch_size']) for h in (1,8,16)}
    phases={}
    for name,lo,hi in [('approach',0,260),('carry',260,490),('place',490,550),('release',550,620),('return',620,839)]:
        mask=valid & (b.frame>=lo)&(b.frame<hi)
        endings=eligible & b._rolled(f['physical_failure'],k-1) & b._rolled(mask,k-1)
        phases[name]={'transitions':int(mask.sum()),'physical_failures':int((mask&fail).sum()),
                      'failure_ending_windows':int(endings.sum()),'near_boundary_transitions':int((mask&near).sum())}
    full=None
    if 'episode_step' in f:
        origin0=(b.frame-f['episode_step'])==0
        full={'transitions':int((valid&origin0).sum()),'physical_failures':int((fail&origin0).sum()),
              'failure_ending_windows':int((eligible & b._rolled(f['physical_failure']&origin0,k-1)).sum())}
    return {'checkpoint_sha256':digest(path),'source_code_sha256':saved['identity']['code_sha256'],
            'iteration':saved['counters']['iteration'],'optimizer_steps':saved['optimizer_steps'],
            'reference_sha256':digest(refpath),'capacity':b.T,'envs':b.E,'retained_transitions':int(valid.sum()),
            'physical_failures':int(fail.sum()),'robot_failures':int((valid&f['robot_failure']).sum()),
            'object_failures':int((valid&f['object_failure']).sum()),'robot_label_mismatches':mismatch,
            'wm_config':wm,'windows':windows,'phases':phases,'from_frame0':full,
            'failure_transitions_without_window8':int(fail.sum())-windows['8']['failure_labels_at_each_offset'][-1],
            'near_boundary_definition':'abs(height)>=0.20 m OR abs(tilt projection difference)>=0.64; includes terminal poses',
            'near_boundary_transitions':int((valid&near).sum()),
            'expected_near_boundary_target_fraction':sampled_near/(k*total),
            'max_abs_height_m_and_tilt_projection':feature_max.tolist(),
            'physical_steps':0,'optimizer_updates':0,
            'scope':'Exact saved Replay population and uniform-with-replacement expectations, NOT observed historical minibatch counts. '
                    'Only retained rows; not an estimate of all prior physical failures. '
                    'Labels use reached poses; training termination head receives predicted poses.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    path=args.checkpoint
    if path.suffix=='.zst':
        metadata=json.loads(path.with_suffix('.archive.json').read_text())
        with tempfile.TemporaryDirectory(prefix='hoi_failure_audit_') as tmp:
            restored=Path(tmp)/'state.pt'
            subprocess.run(['zstd','-q','-d',str(path),'-o',str(restored)],check=True)
            result=audit(restored)
        if result['checkpoint_sha256']!=metadata['sha256']:raise ValueError('Archive hash mismatch')
    else:result=audit(path)
    result['checkpoint']=str(path)
    assert not torch.cuda.is_initialized()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['checkpoint','retained_transitions','physical_failures','windows']}))


if __name__=='__main__':main()
