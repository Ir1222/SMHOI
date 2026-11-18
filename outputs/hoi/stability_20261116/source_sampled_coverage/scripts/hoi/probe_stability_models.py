"""Compare frozen model combinations on identical observed physical states."""

import argparse
import json
from pathlib import Path
import runpy

import torch

from supermimic.hoi.imagination import HOIStartBatch
from supermimic.hoi.play import PlayConfig, load_play_source, validate_play_identity
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard


def physical_starts(episode, registry, device, count, seed):
    rows=episode['transitions']; n=len(rows)
    g=torch.Generator().manual_seed(seed)
    selected=torch.randperm(n,generator=g)[:count]
    def stack(key):
        return torch.stack([r[key] for r in rows])
    states=stack('state'); previous=stack('previous_clean_action'); xi=stack('xi')
    history=(selected[None]+torch.arange(-9,1)[:,None]).clamp_min(0)
    frames=(selected+episode['start_frame']).to(device)
    clips=torch.zeros_like(frames)
    return HOIStartBatch(state=states[selected].to(device),xi=xi[selected].to(device),frame=frames,
        prev_action=previous[selected].to(device),hist_states=states[history].to(device),
        hist_actions=previous[history].to(device),clip_id=clips,local_frame=frames,global_frame=frames,
        reference_sha256=registry.hashes(clips),env_id=clips,episode_id=clips),selected


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--candidate',type=Path,nargs='+',required=True)
    p.add_argument('--trajectories',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--seed',type=int,default=20261116)
    args=p.parse_args()
    if args.batch_size<1:
        p.error('Positive batch size required')
    cfg,baseline=load_play_source(PlayConfig(args.baseline,args.output/'runtime'))
    payload=torch.load(args.trajectories,map_location='cpu',weights_only=True)
    if payload['source_checkpoint_sha256']!=sha256(args.baseline) or payload['reference_sha256']!=baseline['identity']['reference_sha256']:
        raise ValueError('Common observed trajectories must bind the frozen baseline')
    episode=next(e for e in payload['episodes'] if e['start_frame']==0)
    # Reuse the already-audited objective decomposition, including live BPTT.
    method=Path(__file__).resolve().parents[2]/'outputs/hoi/late_collapse_20261116/frozen_compare.py'
    operations=runpy.run_path(str(method))
    args.output.mkdir(exist_ok=False,parents=True)
    results={'protocol':'common-observed-state-model-probe-v1','physical_steps':0,'optimizer_updates':0,
             'baseline':str(args.baseline),'baseline_sha256':payload['source_checkpoint_sha256'],
             'trajectory_sha256':sha256(args.trajectories),'method_sha256':sha256(method),'candidates':[]}
    with SolverGuard() as guard:
        trainer=HOITrainer(cfg,guard)
        try:
            validate_play_identity(baseline,trainer.identity)
            start,indices=physical_starts(episode,trainer.recorder.registry,trainer.device,args.batch_size,args.seed)
            results['observed_row_indices']=indices.tolist()
            for name in ('wm','policy','critic'):
                getattr(trainer,name).load_state_dict(baseline['models'][name],strict=True)
                getattr(trainer,name).eval()
            results['baseline_measure']=operations['measure'](trainer,start)
            results['baseline_gradients']=operations['gradient_parts'](trainer,start)
            for path in args.candidate:
                saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
                if saved['features']!=baseline['features']:
                    raise ValueError('Candidate feature layout differs')
                for key,value in baseline['identity'].items():
                    if key not in ('code_sha256','native_model') and saved['identity'].get(key)!=value:
                        raise ValueError('Candidate physical identity differs: '+key)
                for key in ('reward','world_model','policy','critic'):
                    if saved['config'][key]!=baseline['config'][key]:
                        raise ValueError('Probe requires the same function/configuration: '+key)
                record={'checkpoint':str(path),'checkpoint_sha256':sha256(path),
                        'code_sha256':saved['identity']['code_sha256'],'combinations':[]}
                for world in (0,1):
                    trainer.wm.load_state_dict((baseline if world==0 else saved)['models']['wm'],strict=True)
                    for actor in (0,1):
                        trainer.policy.load_state_dict((baseline if actor==0 else saved)['models']['policy'],strict=True)
                        for critic in (0,1):
                            trainer.critic.load_state_dict((baseline if critic==0 else saved)['models']['critic'],strict=True)
                            record['combinations'].append({'candidate_wm':bool(world),'candidate_actor':bool(actor),
                                'candidate_critic':bool(critic),'measure':operations['measure'](trainer,start)})
                record['own_gradients']=operations['gradient_parts'](trainer,start)
                results['candidates'].append(record)
                (args.output/'model_probe.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
            assert not any(trainer.learning_safety.steps.values())
            results['scope']='Identical observed baseline states/history, crossed frozen WM/Actor/Critic weights. '
            results['scope']+='Diagnostic local objective and gradients only; no counterfactual physical success claim.'
            (args.output/'model_probe.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
            print(json.dumps({'candidates':len(results['candidates']),'observed_states':len(indices),
                             'physical_steps':0,'optimizer_updates':0}),flush=True)
        finally:
            trainer.close()


if __name__=='__main__':
    main()
