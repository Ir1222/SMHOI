"""Audit learned dynamics and termination on recorded actions before physical failure."""
import argparse
import json
from pathlib import Path

import torch

from supermimic.hoi.play import PlayConfig, load_play_source, validate_play_identity
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard, finite
from supermimic.kinematics.rotations import quat_conjugate, quat_mul, rotvec_from_quat


def describe(value):
    return {'mean':float(value.mean()),'p95':float(torch.quantile(value,.95)),'max':float(value.max())}


def validate_wm_data_source(data, model):
    """Explicit cross-model comparisons retain the full physical/WM contract."""
    if data['config']['world_model'] != model['config']['world_model']:
        raise ValueError('Cross-model WM configuration differs')
    excluded = {'code_sha256', 'policy_schema', 'native_model'}
    for key in (data['identity'].keys() | model['identity'].keys()) - excluded:
        if data['identity'].get(key) != model['identity'].get(key):
            raise ValueError('Cross-model physical identity differs: '+key)
    a,b=data['models']['wm'],model['models']['wm']
    if a.keys()!=b.keys():raise ValueError('Cross-model WM tensor schema differs')
    for name,x in a.items():
        y=b[name]
        if x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError('Cross-model WM tensor layout differs: '+name)
        if not name.startswith(('dynamics.','term_head.mlp.')) and not torch.equal(x,y):
            raise ValueError('Cross-model fixed WM tensor differs: '+name)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--model-checkpoint',type=Path,help='Explicit WM-only cross-model test on the same recorded physical inputs')
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    report=json.loads(args.evaluation.read_text());trajectory=args.evaluation.with_name('trajectories.pt')
    payload=torch.load(trajectory,map_location='cpu',weights_only=True);checkpoint=Path(report['checkpoint'])
    if sha256(checkpoint)!=report['checkpoint_sha256'] or payload['source_checkpoint_sha256']!=report['checkpoint_sha256']:
        raise ValueError('Source checkpoint/trajectory differs')
    if payload.get('dataset_role','evaluation')!='evaluation' or report.get('dataset_role','evaluation')!='evaluation':
        raise ValueError('Expected evaluation data')
    model_checkpoint=args.model_checkpoint or checkpoint
    cfg,saved=load_play_source(PlayConfig(model_checkpoint,args.output/'runtime'))
    if args.model_checkpoint is not None:
        data_source=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
        validate_wm_data_source(data_source,saved)
        del data_source
    if payload['reference_sha256']!=saved['identity']['reference_sha256']:raise ValueError('Reference differs')
    args.output.mkdir(exist_ok=False,parents=True)
    result={'evaluation':str(args.evaluation),'evaluation_sha256':sha256(args.evaluation),
        'trajectory_sha256':sha256(trajectory),'checkpoint_sha256':sha256(model_checkpoint),
        'data_checkpoint_sha256':report['checkpoint_sha256'],'model_checkpoint':str(model_checkpoint),
        'cross_model':args.model_checkpoint is not None,
        'physical_steps':0,'optimizer_updates':0,'episodes':[],
        'scope':'Open-loop replay of actually executed future actions from observed states. '
                'Separates dynamics pose errors from learned termination on oracle physical poses. '
                'Not the current Actor closed-loop imagination, not new physical interventions, not causal proof of policy exploitation.'}
    with SolverGuard() as guard:
        owner=HOITrainer(cfg,guard)
        try:
            validate_play_identity(saved,owner.identity)
            names=('wm','policy','critic')+(('target_critic',) if hasattr(owner,'target_critic') else ())
            for name in names:
                getattr(owner,name).load_state_dict(saved['models'][name],strict=True);getattr(owner,name).eval()
            for ep,summary in zip(payload['episodes'],report['episodes'],strict=True):
                rows=ep['transitions'];n=len(rows)
                if n!=summary['steps'] or ep['start_frame']!=summary['start_frame']:raise ValueError('Episode alignment differs')
                if n<16:raise ValueError('Need at least 16 observed actions')
                initial=torch.stack([r['state'] for r in rows]).to(owner.device)
                observed=torch.stack([r['next_state'] for r in rows]).to(owner.device)
                actions=torch.stack([r['executed_action'] for r in rows]).to(owner.device)
                xis=torch.stack([r['xi'] for r in rows]).to(owner.device)
                frames=torch.arange(n,device=owner.device)+ep['start_frame']+1;clip=torch.zeros_like(frames)
                reference=owner.recorder.registry.gather(clip,frames).robot
                true_features=owner.wm.heads.termination_features(observed[:,:3],observed[:,3:7],reference)
                actual=(true_features[:,0].abs()>.25)|(true_features[:,1].abs()>.8)
                expected=torch.zeros_like(actual);expected[-1]='robot_failure' in summary['end_reason'].split('+')
                if not torch.equal(actual,expected):raise ValueError('Recomputed real failure differs from recorded terminal')
                oracle_probability=owner.wm.term_head(true_features).sigmoid()
                record={'start_frame':ep['start_frame'],'steps':n,'end_reason':summary['end_reason'],'horizons':{},
                    'oracle_terminal':{'features':true_features[-1].tolist(),'geometry_failure':bool(actual[-1]),
                                       'learned_failure_probability':float(oracle_probability[-1])}}
                for horizon in (1,8,16):
                    index=torch.arange(n-horizon+1,device=owner.device);state=initial[index];survival=torch.ones(len(index),device=owner.device)
                    for k in range(horizon):
                        state=owner.wm.predict(state,actions[index+k],xis[index+k])
                        frame=index+ep['start_frame']+k+1
                        ref=owner.recorder.registry.gather(torch.zeros_like(index),frame).robot
                        features=owner.wm.heads.termination_features(state[:,:3],state[:,3:7],ref)
                        probability=owner.wm.term_head(features).sigmoid();survival*=1-probability
                    endpoint=index+horizon-1;truth=observed[endpoint]
                    finite('Frozen WM failure-window predictions',state,features,probability,survival)
                    geometric=(features[:,0].abs()>.25)|(features[:,1].abs()>.8)
                    root_xy=(state[:,:2]-truth[:,:2]).norm(dim=-1)
                    height=(state[:,2]-truth[:,2]).abs()
                    orientation=rotvec_from_quat(quat_mul(quat_conjugate(truth[:,3:7]),state[:,3:7])).norm(dim=-1)
                    box=(state[:,71:74]-truth[:,71:74]).norm(dim=-1)
                    tail=(frame>=max(ep['start_frame']+1,int(frames[-1])-39))
                    details=[]
                    for j in tail.nonzero().flatten().tolist():
                        details.append({'reached_frame':int(frame[j]),'actual_features':true_features[endpoint[j]].tolist(),
                            'predicted_features':features[j].tolist(),'actual_failure':bool(actual[endpoint[j]]),
                            'predicted_geometry_failure':bool(geometric[j]),'learned_probability_on_actual_pose':float(oracle_probability[endpoint[j]]),
                            'learned_probability_on_predicted_pose':float(probability[j]),'cumulative_predicted_survival':float(survival[j]),
                            'root_xy_error_m':float(root_xy[j]),'root_height_error_m':float(height[j]),
                            'root_orientation_error_rad':float(orientation[j]),'box_position_error_m':float(box[j])})
                    record['horizons'][str(horizon)]={'observed_windows':len(index),'root_xy_error_m':describe(root_xy),
                        'root_height_error_m':describe(height),'root_orientation_error_rad':describe(orientation),
                        'box_position_error_m':describe(box),'predicted_geometry_failure_count':int(geometric.sum()),
                        'last_40_observed_endpoints':details}
                result['episodes'].append(record)
            for name in names:
                for key,value in getattr(owner,name).state_dict().items():
                    if not torch.equal(value.cpu(),saved['models'][name][key]):raise ValueError('Probe modified model state')
            if any(owner.learning_safety.steps.values()):raise ValueError('Unexpected optimization')
            (args.output/'failure_windows.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            print(json.dumps({'episodes':len(result['episodes']),'physical_steps':0,'optimizer_updates':0}))
        finally:owner.close()


if __name__=='__main__':main()
