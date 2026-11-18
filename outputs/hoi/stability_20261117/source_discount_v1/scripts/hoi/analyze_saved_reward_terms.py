"""Reconstruct production rewards and positional derivatives on saved S3 trajectories."""
from dataclasses import asdict
import json
from pathlib import Path
import torch
from tracking_metrics import PHASES
from supermimic.hoi.play import PlayConfig,load_play_source,validate_play_identity
from supermimic.hoi.reference import sha256
from supermimic.hoi.tracking_reward import HOI_TERM_NAMES
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard

BASE=Path('outputs/hoi/stability_20261116')
OUT=Path('outputs/hoi/stability_20261117/r2d/reward_terms_v3')

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    checkpoint=Path('logs/hoi_stability_20261116/s3_c1_frozen_starts_fork_seed0_u500/hoi_eval_actor_0002284.pt')
    cfg,saved=load_play_source(PlayConfig(checkpoint,OUT/'runtime'))
    paths=[BASE/'s3_c1_frozen_starts_fork_seed0_u500'/f'actor_0002284_seed{s}' for s in (0,1)]
    paths.append(BASE/'s3_c1_frozen_starts_fork_u500_eval_seed2')
    results=[]
    with SolverGuard() as guard:
        t=HOITrainer(cfg,guard)
        try:
            validate_play_identity(saved,t.identity)
            for path in paths:
                payload=torch.load(path/'trajectories.pt',weights_only=True,map_location='cpu')
                evaluation=json.loads((path/'evaluation.json').read_text())
                recorded_cfg=json.loads((path/'config.json').read_text())
                assert payload['source_checkpoint_sha256']==evaluation['checkpoint_sha256']
                assert json.loads(json.dumps(asdict(cfg.reward)))==recorded_cfg['reward']
                assert json.loads((path/'identity.json').read_text())==t.identity
                assert recorded_cfg['env']['action_noise_std']==0
                # Reward reconstruction needs the identical physical/reward contract,
                # not identical serialization of full versus compact learned weights.
                rows=payload['episodes'][0]['transitions'];n=len(rows)
                state=torch.stack([r['next_state'] for r in rows]).to(t.device).requires_grad_(True)
                action=torch.stack([r['executed_action'] for r in rows]).to(t.device)
                previous=torch.stack([r['previous_clean_action'] for r in rows]).to(t.device)
                frame=torch.arange(1,n+1,device=t.device);ref=t.recorder.registry.gather(torch.zeros_like(frame),frame)
                terms=t.recorder.reward(state,action,previous,ref.robot,ref.box)
                truth=torch.tensor([float(r['reward']) for r in rows],device=t.device)
                discrepancy=float((terms['total']-truth).detach().abs().max());assert discrepancy<1e-6
                root_grad=torch.autograd.grad(terms['motion_global_root_pos'].sum(),state,retain_graph=True)[0][:,:2].norm(dim=-1)
                box_grad=torch.autograd.grad(terms['box_pos'].sum(),state)[0][:,71:74].norm(dim=-1)
                root_bound=t.wm.heads.reward_cfg.dt*t.wm.heads.reward_cfg.w_root_pos
                box_bound=cfg.reward.dt*cfg.reward.box_weights[0]
                phases={}
                for name,(lo,hi) in PHASES.items():
                    ix=slice(lo-1,hi)
                    phases[name]={'term_means':{k:float(terms[k][ix].detach().mean()) for k in HOI_TERM_NAMES},
                                  'root_pos_fraction_below_1e_4_peak':float((terms['motion_global_root_pos'][ix]<root_bound*1e-4).float().mean()),
                                  'box_pos_fraction_below_1e_4_peak':float((terms['box_pos'][ix]<box_bound*1e-4).float().mean()),
                                  'root_pos_gradient_norm_mean':float(root_grad[ix].mean()),'box_pos_gradient_norm_mean':float(box_grad[ix].mean())}
                results.append({'path':str(path),'trajectory_sha256':sha256(path/'trajectories.pt'),'source_checkpoint_sha256':payload['source_checkpoint_sha256'],'reward_reconstruction_max_abs_error':discrepancy,'phases':phases})
            assert not any(t.learning_safety.steps.values())
            report={'physical_control_steps':0,'optimizer_steps':0,'source_checkpoint_sha256':sha256(checkpoint),'episodes':results,
                    'scope':'Analytic reward gradients with respect to saved physical positions; not WM Jacobians or policy gradients. No change to reward/scoring.'}
            (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        finally:t.close()
if __name__=='__main__':main()
