"""Frozen WM errors on uniformly selected and failure-ending saved Replay windows."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import tempfile

import torch

from supermimic.hoi.play import PlayConfig,load_play_source,validate_play_identity
from supermimic.hoi.reference import sha256
from supermimic.hoi.replay import HOIReplayBuffer
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard,finite
from supermimic.kinematics.rotations import quat_conjugate,quat_mul,rotvec_from_quat


@contextmanager
def full_snapshot(path):
    if path.suffix=='.zst':
        metadata=json.loads(path.with_suffix('.archive.json').read_text())
        with tempfile.TemporaryDirectory(prefix='hoi_wm_fit_') as tmp:
            restored=Path(tmp)/'state.pt'
            subprocess.run(['zstd','-q','-d',str(path),'-o',str(restored)],check=True)
            if sha256(restored)!=metadata['sha256']:raise ValueError('Archive hash mismatch')
            yield torch.load(restored,map_location='cpu',weights_only=True,mmap=True),metadata['sha256']
    else:
        yield torch.load(path,map_location='cpu',weights_only=True,mmap=True),sha256(path)


def stats(x):
    return {'mean':float(x.mean()),'p95':float(torch.quantile(x,.95)),'max':float(x.max())}


@torch.no_grad()
def measure(owner,buffer,env,row):
    k=owner.cfg.wm_trainer.window;data={};labels=[];logits_all=[];physical_total=0.;bce_total=0.
    for ids in torch.arange(len(row)).split(256):
        batch={name:x.to(owner.device) for name,x in buffer._gather_windows(env[ids],row[ids],k).items()}
        states=owner.wm_trainer.physical_states(batch);refs=owner.wm_trainer.references_for(batch);state=states[0]
        for j in range(k):
            state,components,bce,logits=owner.wm._loss_step(state,batch['a_exec'][j],batch['xi'],states[j+1],
                batch['physical_failure'][j].float(),refs[j].root_pos_w,refs[j].root_quat_w)
            finite('Frozen Replay WM predictions',state,components,bce,logits)
            physical_total+=float(components.sum());bce_total+=float(bce.sum())
            labels.append(batch['physical_failure'][j].cpu());logits_all.append(logits.cpu())
        truth=states[-1];features=owner.wm.heads.termination_features(state[:,:3],state[:,3:7],refs[-1])
        actual_features=owner.wm.heads.termination_features(truth[:,:3],truth[:,3:7],refs[-1])
        values={'root_xy_error_m':(state[:,:2]-truth[:,:2]).norm(dim=-1),
                'root_height_error_m':(state[:,2]-truth[:,2]).abs(),
                'root_orientation_error_rad':rotvec_from_quat(quat_mul(quat_conjugate(truth[:,3:7]),state[:,3:7])).norm(dim=-1),
                'box_position_error_m':(state[:,71:74]-truth[:,71:74]).norm(dim=-1),
                'failure_probability_on_predicted_endpoint':logits.sigmoid(),
                'failure_probability_on_actual_endpoint':owner.wm.term_head(actual_features).sigmoid(),
                'geometry_failure_on_predicted_endpoint':((features[:,0].abs()>.25)|(features[:,1].abs()>.8)).float()}
        for name,x in values.items():data.setdefault(name,[]).append(x.cpu())
    label=torch.cat(labels);pred=torch.cat(logits_all)>0;positive=int(label.sum());negative=len(label)-positive
    metrics={'windows':len(row),'targets':len(label),'positive_targets':positive,
             'weighted_physical_loss':physical_total/len(label),'term_bce':bce_total/len(label),
             'term_accuracy':float((label==pred).float().mean()),
             'term_recall':float(pred[label].float().mean()) if positive else None,
             'term_false_positive_rate':float(pred[~label].float().mean()) if negative else None,
             'endpoint':{key:stats(torch.cat(value)) for key,value in data.items()}}
    return metrics


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--replay-checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();cfg,saved=load_play_source(PlayConfig(args.checkpoint,args.output/'runtime'))
    args.output.mkdir(exist_ok=False,parents=True)
    with full_snapshot(args.replay_checkpoint) as (full,digest):
        if full['optimizer_steps']!=saved['optimizer_steps'] or full['identity']!=saved['identity']:
            raise ValueError('Model and Replay must come from the same complete update')
        for key,value in full['models']['wm'].items():
            if not torch.equal(value,saved['models']['wm'][key]):raise ValueError('WM weights differ from Replay source')
        b=object.__new__(HOIReplayBuffer)
        for key,value in full['runtime']['replay'].items():setattr(b,key,value)
        b.fields=full['runtime']['replay_fields'];b.E,b.T=b.valid.shape;b.device=torch.device('cpu')
        eligible=b.window_mask(cfg.wm_trainer.window);failure=eligible & b._rolled(b.fields['physical_failure'],cfg.wm_trainer.window-1)
        env,row=eligible.nonzero(as_tuple=True);generator=torch.Generator().manual_seed(91373)
        selection=torch.randperm(len(row),generator=generator)[:min(8192,len(row))]
        groups={'uniform8192':(env[selection],row[selection]),'all_failure_ending':failure.nonzero(as_tuple=True)}
        result={'checkpoint_sha256':sha256(args.checkpoint),'replay_checkpoint_sha256':digest,
                'replay_checkpoint':str(args.replay_checkpoint),'optimizer_steps':saved['optimizer_steps'],
                'window':cfg.wm_trainer.window,'selection_seed':91373,'eligible_windows':len(row),
                'physical_steps':0,'optimizer_updates':0,'groups':{},
                'scope':'In-sample frozen fit on saved training Replay; uniform sample without replacement and exhaustive failure endpoints. '
                        'Not heldout generalization, not recorded historical minibatches, no new physical rollout or update.'}
        with SolverGuard() as guard:
            owner=HOITrainer(cfg,guard)
            try:
                validate_play_identity(saved,owner.identity)
                names=('wm','policy','critic')+(('target_critic',) if hasattr(owner,'target_critic') else ())
                for name in names:getattr(owner,name).load_state_dict(saved['models'][name],strict=True);getattr(owner,name).eval()
                for name,(e,t) in groups.items():result['groups'][name]=measure(owner,b,e,t) if len(t) else None
                for name in names:
                    for key,value in getattr(owner,name).state_dict().items():
                        if not torch.equal(value.cpu(),saved['models'][name][key]):raise ValueError('Modified model')
                if any(owner.learning_safety.steps.values()):raise ValueError('Unexpected optimization')
                (args.output/'replay_failure_fit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
                print(json.dumps({'groups':{k:v and v['windows'] for k,v in result['groups'].items()},'optimizer_updates':0}))
            finally:owner.close()


if __name__=='__main__':main()
