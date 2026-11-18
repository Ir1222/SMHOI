"""Fixed actual event batch: independent MSE/survival/Huber and scratch Actor proposals."""
import argparse
import json
from pathlib import Path
import torch
from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.imagination import HOIStartBatch
from supermimic.hoi.play import _restore_config
from supermimic.hoi.stability import weighted_critic_loss
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard,finite
from supermimic.imagination.policy_trainer import frozen_parameters


def main():
    p=argparse.ArgumentParser();p.add_argument('--local',type=Path,required=True);p.add_argument('--boundary',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    local=torch.load(a.local,map_location='cpu',weights_only=True,mmap=True)
    saved=torch.load(a.boundary,map_location='cpu',weights_only=True,mmap=True)
    if local['stage']!='finite_target_event':raise ValueError('Local intervention requires finite target event; inspect nonfinite failures separately')
    cfg=_restore_config(HOITrainConfig(),saved['config']);cfg.log_root=a.output;cfg.run_name='runtime';cfg.resume=a.boundary
    with SolverGuard() as guard:
        t=HOITrainer(cfg,guard)
        try:
            pt=t.policy_trainer;dev=t.device
            X=[v.to(dev) for v in local['critic_data']['inputs']];Y=local['target'].to(dev);ro=local['rollout']
            survival=ro['survival'][:-1][ro['valid']].to(dev)
            # Order is fixed once using the actual pre-minibatch RNG; no fitting before this.
            ck.restore_rng(local['critic_data']['rng_before_minibatches'])
            orders=[tuple(idx.clone() for idx in pt.critic_minibatch_indices(len(Y),dev,masked=True)) for _ in range(cfg.policy_trainer.critic_epochs)]
            normal=t.buffer.sample_starts(256,cfg.policy_trainer.history)
            torch.save(ck.cpu_tree(vars(normal)),a.output/'real_replay_controls.pt')
            def control_values():
                return t.recorder.value(normal.state,normal.prev_action,normal.clip_id,normal.local_frame,normal.xi)
            start=HOIStartBatch(**{k:v.to(dev) for k,v in local['start'].items()},
                                reference_sha256=tuple(local['reference_identity']['reference_sha256']))
            results={};states={}
            for name in ('mse','mse_repeat','survival_only','huber_only'):
                t.wm.load_state_dict(local['wm']);t.policy.load_state_dict(local['before_update']['policy']);t.critic.load_state_dict(local['before_update']['critic'])
                pt.opt.load_state_dict(ck.cpu_tree(local['before_update']['actor_optimizer']));pt.critic_opt.load_state_dict(ck.cpu_tree(local['before_update']['critic_optimizer']))
                t.learning_safety.steps.update(saved['optimizer_steps'])
                with torch.no_grad():before=control_values().clone()
                losses=[];grad=[];postgrad=[];weight=survival if name=='survival_only' else torch.ones_like(Y)
                for order in orders:
                    for idx in order:
                        idx=idx[weight[idx]>0]
                        if not len(idx):continue
                        pred=t.critic(*(x[idx] for x in X));loss=weighted_critic_loss(pred,Y[idx],weight[idx],'huber' if name=='huber_only' else 'mse',1.)
                        pt.critic_opt.zero_grad(set_to_none=True);loss.backward()
                        norm=torch.nn.utils.clip_grad_norm_(t.critic.parameters(),cfg.policy_trainer.critic_grad_clip);finite('intervention critic',norm,loss)
                        grad.append(float(norm));postgrad.append(float(torch.stack([p.grad.norm() for p in t.critic.parameters()]).norm()))
                        pt.critic_opt.step();losses.append(float(loss.detach()))
                with torch.no_grad():after=control_values().clone()
                # A subsequent proposal conditional on the updated Critic, same actual event starts.
                ck.restore_rng(local['critic_data']['rng_before_minibatches'])
                with frozen_parameters(t.wm,t.critic):
                    loss,J,rollout,inputs,xi=pt.actor_loss(start)
                    pt.opt.zero_grad(set_to_none=True);loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(t.policy.parameters(),cfg.policy_trainer.grad_clip_norm)
                    torch.nn.utils.clip_grad_value_(t.policy.parameters(),cfg.policy_trainer.grad_clip_value);finite('scratch actor',norm,loss);pt.opt.step()
                state=ck.cpu_tree({'critic':t.critic.state_dict(),'critic_adam':pt.critic_opt.state_dict(),
                                   'policy':t.policy.state_dict(),'actor_adam':pt.opt.state_dict(),'normal_value':after})
                torch.save(state,a.output/(name+'.pt'));states[name]=state
                results[name]={'critic_minibatches':len(losses),'losses':losses,'gradient_norm_before_clip':grad,'gradient_norm_after_clip':postgrad,
                               'normal_states':len(normal.state),'normal_value_change_max':float((after-before).abs().max()),
                               'normal_value_change_mean':float((after-before).mean()),'next_actor_objective':float(J.detach()),'next_actor_gradient_norm':float(norm)}
            def difference(left,right):
                out={}
                for group in ('critic','policy','normal_value'):
                    aa,bb=left[group],right[group]
                    if isinstance(aa,dict):
                        delta=torch.cat([(aa[k]-bb[k]).reshape(-1) for k in aa if aa[k].is_floating_point()])
                    else:delta=(aa-bb).reshape(-1)
                    out[group]={'max_abs':float(delta.abs().max()),'l2':float(delta.norm())}
                return out
            report={'event':str(a.local),'branches':results,'compared_to_mse':{k:difference(v,states['mse']) for k,v in states.items()},
                    'new_physical_steps':0,'committed_training_updates':0,
                    'normal_control_scope':'256 fixed valid pre-WM real Replay starts, drawn once, no new physics; they are not independent trajectories.',
                    'scope':'Actual post-WM event models/data, identical minibatch indices. Next Actor proposal on the same event starts only; not subsequent full training or task outcome. No promotion.'}
            (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        finally:t.close()
if __name__=='__main__':main()
