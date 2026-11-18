"""Select a fixed weak coefficient using three predeclared real-Replay batches.

No physical stepping or optimizer updates. The raw auxiliary-gradient norm is
limited to10% of the original Actor-loss gradient on each measured batch; this
is an initial scale check, not a guarantee for later updates or an outcome fit.
"""
import argparse
import json
from pathlib import Path

import torch

from supermimic.hoi.behavior_anchor import BehaviorAnchorCfg,behavior_anchor_loss
from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard,finite
from supermimic.imagination.policy_trainer import frozen_parameters


SEEDS=(91822,91823,91824)
CANDIDATES=(.0001,.0003,.001,.003,.01)


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--teacher',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    cfg=_restore_config(HOITrainConfig(),saved['config'])
    cfg.log_root=args.output;cfg.run_name='runtime';cfg.resume=None;cfg.fork_from=args.checkpoint
    cfg.stability.enabled=True;cfg.stability.critic_survival_weight=True;cfg.stability.critic_loss='huber'
    cfg.stability.actor_update_offset=saved['optimizer_steps']['actor']
    cfg.coverage.full_start_ratio=.3;cfg.physical_critic.weight=.25
    cfg.behavior_anchor=BehaviorAnchorCfg(.001,str(args.teacher.resolve()),sha256(args.teacher))
    args.output.mkdir(exist_ok=False,parents=True);rows=[]
    with SolverGuard() as guard:
        owner=HOITrainer(cfg,guard)
        try:
            trainer=owner.policy_trainer;teacher=trainer.behavior_teacher
            parameters=list(owner.policy.parameters())
            for seed in SEEDS:
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                start=owner.buffer.sample_starts(256,cfg.policy_trainer.history)
                with frozen_parameters(owner.wm,owner.critic):
                    # Evaluate the original BPTT objective without adding the
                    # auxiliary term, then measure that term independently.
                    del trainer.behavior_teacher
                    try:loss,*_=trainer.actor_loss(start)
                    finally:trainer.behavior_teacher=teacher
                    anchor=behavior_anchor_loss(trainer,start)
                    gradients=[]
                    for term in (loss,anchor):
                        # Production multi-gradient safety hooks support the
                        # training backward path, not autograd.grad on leaves.
                        # Keep the hooks active and never call optimizer.step.
                        trainer.opt.zero_grad(set_to_none=True)
                        term.backward()
                        grad=[p.grad for p in parameters]
                        flat=torch.cat([(torch.zeros_like(p) if g is None else g).detach().flatten() for p,g in zip(parameters,grad)])
                        finite('Anchor calibration gradient',flat);gradients.append(flat.double())
                    base,aux=gradients;n0=float(base.norm());n1=float(aux.norm())
                    if n0<=0 or n1<=0:raise ValueError('Cannot calibrate a zero-gradient batch')
                    rows.append(dict(seed=seed,batch_size=256,base_loss=float(loss.detach()),anchor_mse=float(anchor.detach()),
                        original_gradient_norm=n0,unweighted_anchor_gradient_norm=n1,
                        gradient_cosine=float(torch.dot(base,aux)/(n0*n1)),
                        weighted_norm_ratios={str(w):w*n1/n0 for w in CANDIDATES},
                        local_frame_min=int(start.local_frame.min()),local_frame_max=int(start.local_frame.max())))
                    print(json.dumps(rows[-1]),flush=True)
                del loss,anchor,gradients,base,aux,flat,grad,_
                trainer.opt.zero_grad(set_to_none=True)
            acceptable=[w for w in CANDIDATES if all(r['weighted_norm_ratios'][str(w)]<=.10 for r in rows)]
            for name in ('policy','critic','wm'):
                for key,value in getattr(owner,name).state_dict().items():
                    if not torch.equal(value.cpu(),saved['models'][name][key]):raise ValueError('Calibration modified inherited model')
            if owner.learning_safety.steps!=saved['optimizer_steps']:raise ValueError('Unexpected optimizer update')
            result=dict(checkpoint=str(args.checkpoint),checkpoint_sha256=sha256(args.checkpoint),
                teacher=str(args.teacher),teacher_sha256=cfg.behavior_anchor.teacher_sha256,
                source_code_sha256=owner.identity['code_sha256'],script_sha256=sha256(Path(__file__)),
                physical_steps=0,optimizer_updates=0,candidates=list(CANDIDATES),maximum_initial_norm_ratio=.10,
                rows=rows,selected_weight=max(acceptable) if acceptable else None,
                selection='Largest predeclared fixed coefficient with raw auxiliary-gradient norm <=10% of original on each batch. '
                'No physical outcome tuning; not an adaptive training rule or future gradient bound.')
            (args.output/'calibration.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        finally:owner.close()


if __name__=='__main__':main()
