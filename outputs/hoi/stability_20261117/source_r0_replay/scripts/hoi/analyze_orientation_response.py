"""CPU-only Box rotation responses from the already frozen native interventions."""
import argparse
import json
from pathlib import Path

import torch

from fixed_action_response import score
from validate_action_response import summary
from supermimic.hoi.reference import sha256
from supermimic.kinematics.rotations import quat_conjugate, quat_mul, rotvec_from_quat


def rotation_response(base,altered):
    """World-axis rotation taking base orientation into altered orientation."""
    base,altered=base.double(),altered.double()
    for value in (base,altered):
        if not torch.isfinite(value).all() or ((value.norm(dim=-1)-1).abs()>1e-5).any():
            raise ValueError('Expected finite unit Box quaternions')
    base=base/base.norm(dim=-1,keepdim=True);altered=altered/altered.norm(dim=-1,keepdim=True)
    delta=quat_mul(altered,quat_conjugate(base))
    return delta,rotvec_from_quat(delta)


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--reports',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();data=torch.load(args.data,map_location='cpu',weights_only=True)
    if data['schema']!='fixed-action-response-v1':raise ValueError('Unexpected physical dataset')
    digest=sha256(args.data);branches=data['branches'];frames=branches[0]['initial_frame']
    result={'protocol':'frozen-box-rotation-response-v1','fixed_data_sha256':digest,
        'physical_steps':0,'optimizer_updates':0,'response_resolution_rad':.0001,'repeat_multiplier':3,
        'units':'radians; world-axis relative rotations; error is geodesic between predicted and actual relative rotations',
        'scope':'Fixed prior physical interventions, not new trajectories, task scores or an infinitesimal Jacobian. '
                'Resolution threshold chosen before inspecting these orientation results, diagnostic only.',
        'models':[]}
    for path in args.reports:
        report=json.loads(path.read_text());prediction_path=path.with_name('predicted.pt')
        predicted=torch.load(prediction_path,map_location='cpu',weights_only=True)
        if report['fixed_data_sha256']!=digest or report['physical_steps'] or any(report['optimizer_updates'].values()):
            raise ValueError('Prediction/report provenance differs')
        # Bind the stored predictions to their existing independently saved position scores.
        reconstructed=score(branches,predicted)
        for actual,stored in zip(reconstructed,report['results'],strict=True):
            for group in actual['groups']:
                if actual['groups'][group]!=stored['groups'][group]:raise ValueError('Stored prediction no longer matches its report')
        record={'report':str(path),'report_sha256':sha256(path),'predictions_sha256':sha256(prediction_path),
                'checkpoint_sha256':report['checkpoint_sha256'],'steps':[]}
        for i in range(2):
            base,repeated,altered=[b['records'][i] for b in branches]
            valid=base['valid']&repeated['valid']&altered['valid'];contact=base['contact_seen']|altered['contact_seen']
            truth_q,truth=rotation_response(base['actual_state'][:,74:78],altered['actual_state'][:,74:78])
            estimate_q,estimate=rotation_response(predicted[0][i][:,74:78],predicted[2][i][:,74:78])
            _,noise=rotation_response(base['actual_state'][:,74:78],repeated['actual_state'][:,74:78])
            size=truth.norm(dim=-1);predicted_size=estimate.norm(dim=-1);noise_size=noise.norm(dim=-1)
            error=rotvec_from_quat(quat_mul(quat_conjugate(truth_q),estimate_q)).norm(dim=-1)
            cosine=(truth*estimate).sum(-1)/(size*predicted_size).clamp_min(1e-20)
            signal=(size>.0001)&(size>3*noise_size);phases={}
            for phase,(lo,hi) in {'all':(0,840),'approach':(0,260),'carry':(260,490),'place':(490,550),
                                  'release':(550,620),'return':(620,840)}.items():
                population=(frames>=lo)&(frames<hi);groups={}
                for group,selected in {'all_valid':valid,'actual_contact':valid&contact,
                                       'contact_resolved_response':valid&contact&signal}.items():
                    mask=population&selected
                    groups[group]={'worlds':int(mask.sum()),'actual_response_rad':summary(size[mask]),
                        'predicted_response_rad':summary(predicted_size[mask]),'repeat_noise_rad':summary(noise_size[mask]),
                        'response_error_rad':summary(error[mask]),'zero_response_error_rad':summary(size[mask]),
                        'cosine_mean':float(cosine[mask].mean()) if mask.any() else None}
                phases[phase]=groups
            record['steps'].append({'step':base['step'],'phases':phases})
        result['models'].append(record)
    if torch.cuda.is_initialized():raise RuntimeError('This diagnostic must remain on CPU')
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'models':len(result['models']),'physical_steps':0,'optimizer_updates':0}))


if __name__=='__main__':main()
