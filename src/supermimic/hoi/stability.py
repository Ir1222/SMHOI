"""Opt-in, auditable HOI update with survival-weighted robust Critic fitting."""

import copy
import json
from dataclasses import fields, is_dataclass

import torch
from torch.nn import functional as F

from supermimic.hoi.training_checkpoint import cpu_tree, rng_state
from supermimic.hoi.training_safety import finite
from supermimic.imagination.policy_trainer import frozen_parameters
from supermimic.training.distributed import allreduce_grads


def critic_weights(ro, *, survival_weight):
    weights = ro.survival[:-1].detach() if survival_weight else torch.ones_like(ro.rewards)
    if ro.valid is not None:
        weights = weights[ro.valid]
    else:
        weights = weights.reshape(-1)
    finite('Critic sample weights', weights)
    if (weights < 0).any() or (weights > 1).any() or not bool(weights.sum() > 0):
        raise ValueError('Critic requires nonnegative, nonempty survival weights')
    return weights


def weighted_critic_loss(pred, target, weight, kind, delta):
    # Select before subtraction: an excluded row is not evaluated as 0 * inf.
    live = weight > 0
    if not bool(live.any()):
        return None
    p, y, w = pred[live], target[live], weight[live].detach()
    finite('Critic live prediction/target', p, y)
    residual = F.mse_loss(p, y, reduction='none') if kind == 'mse' else F.huber_loss(p, y, reduction='none', delta=delta)
    return (w * residual).sum() / w.sum()


def distribution(prefix, tensor):
    x = tensor.detach().float().reshape(-1)
    finite(prefix, x)
    if not x.numel():
        raise ValueError('Cannot report an empty distribution: ' + prefix)
    q = torch.quantile(x, x.new_tensor([0., .01, .5, .99, 1.]))
    result = dict(zip((prefix + '/' + k for k in ('min', 'p01', 'p50', 'p99', 'max')), q.cpu().tolist()))
    result[prefix + '/mean'] = float(x.mean())
    return result


def tensor_fields(obj):
    names = [f.name for f in fields(obj)] if is_dataclass(obj) else vars(obj)
    return {k: getattr(obj, k) for k in names if isinstance(getattr(obj, k), torch.Tensor)}


def anomaly_payload(trainer, start, ro, target, before, rng, stage, error=None):
    owner = getattr(trainer, 'stability_owner', None)
    if owner is None:
        return
    payload = {
        'artifact_kind': 'diagnostic update snapshot; not full resume',
        'stage': stage, 'error': None if error is None else repr(error),
        'iteration': owner.iteration, 'completed_updates': owner.num_updates,
        'identity': owner.identity,
        'start': None if start is None else cpu_tree(tensor_fields(start)),
        'rollout': None if ro is None else cpu_tree(tensor_fields(ro)),
        'rollout_diagnostics': None if ro is None else cpu_tree(ro.diagnostics),
        'reward_term_names': None if ro is None or ro.context is None else ro.context.term_names,
        'boundaries': None if ro is None else cpu_tree(ro.boundaries),
        'physical_value_cache': cpu_tree(tensor_fields(owner.physical_value_cache)) if hasattr(owner, 'physical_value_cache') else None,
        'reference_identity': None if start is None else {
            'reference_sha256': getattr(start, 'reference_sha256', None),
        },
        'target': cpu_tree(target), 'rng_before_sampling': cpu_tree(rng),
        'wm': cpu_tree(trainer.wm.state_dict()),
        'before_update': cpu_tree(before),
    }
    # Save config as plain dataclasses, never pickle live training objects.
    from dataclasses import asdict
    payload['config'] = cpu_tree(asdict(owner.cfg))
    payload['sample_indices_since_before_wm'] = cpu_tree(getattr(owner, '_event_sample_indices', []))
    payload['critic_data'] = cpu_tree(getattr(trainer, '_event_critic_data', None))
    return payload


def save_anomaly(trainer, start, ro, target, before, rng, stage, error=None):
    owner = getattr(trainer, 'stability_owner', None)
    if owner is None:
        return
    directory = owner.log_dir / 'anomalies'
    directory.mkdir(exist_ok=True)
    path = directory / f'update_{owner.num_updates:07d}_{stage}.pt'
    payload = anomaly_payload(trainer, start, ro, target, before, rng, stage, error)
    with path.open('xb') as stream:
        torch.save(payload, stream)
    with (owner.log_dir / 'anomalies.jsonl').open('a') as stream:
        stream.write(json.dumps({'iteration': owner.iteration, 'stage': stage,
                                 'path': str(path), 'error': payload['error']}) + '\n')
    if getattr(owner.cfg.stability, 'capture_events', False):
        from supermimic.hoi.event_capture import persist_boundary
        persist_boundary(owner, stage, str(path))


def stable_update(trainer, buffer):
    """Validate the full batch first; Actor commits last; restore both Adams on error.

    With unit weights and MSE, the gradients/targets equal the original update.
    No RNG is sampled by diagnostics or rollback snapshots.
    """
    cfg, stability = trainer.cfg, trainer.stability
    before = {
        'policy': copy.deepcopy(trainer.policy.state_dict()),
        'critic': copy.deepcopy(trainer.critic.state_dict()),
        'actor_optimizer': copy.deepcopy(trainer.opt.state_dict()),
        'critic_optimizer': copy.deepcopy(trainer.critic_opt.state_dict()),
    }
    owner = getattr(trainer, 'stability_owner', None)
    steps_before = None if owner is None else dict(owner.learning_safety.steps)
    target_before = None
    if owner is not None and hasattr(owner,'target_critic'):
        target_before=(copy.deepcopy(owner.target_critic.state_dict()),owner.target_critic_steps.clone())
        before['target_critic']=target_before[0]
        before['target_critic_steps']=target_before[1]
    rng = rng_state()
    start = ro = Y = None
    trainer._event_critic_data = None
    stage = 'sample'
    try:
        from supermimic.hoi.frozen_starts import sample_policy_starts
        start = sample_policy_starts(trainer, buffer)
        stage = 'imagination'
        with frozen_parameters(trainer.wm, trainer.critic):
            loss, J, ro, inputs, xi = trainer.actor_loss(start)
            active = torch.ones_like(ro.rewards, dtype=torch.bool) if ro.valid is None else ro.valid
            state_valid = torch.ones(ro.states.shape[:2], device=ro.states.device, dtype=torch.bool)
            if ro.lengths is not None:
                state_valid = torch.arange(len(ro.states), device=ro.states.device)[:, None] <= ro.lengths[None]
            finite('Active imagined data', ro.states[state_valid], ro.actions[active],
                   ro.rewards[active], ro.dhat[1:][active], ro.survival[:-1][active], loss)
            stage = 'targets'
            X, Y, values, targets = trainer.critic_batch(ro, xi, inputs)
            if stability.capture_events:
                trainer._event_critic_data = {'inputs': X, 'values': values, 'targets': targets,
                                              'xi': xi, 'rng_before_minibatches': rng_state()}
            finite('Pre-update Critic data', X, Y, values[state_valid])
            weight = critic_weights(ro, survival_weight=stability.critic_survival_weight)
            if Y.shape != weight.shape:
                raise ValueError('Critic sample/weight alignment mismatch')
            if stability.capture_events:
                maximum = float(Y.abs().max())
                if maximum > stability.target_alert_abs:
                    from supermimic.hoi.event_capture import EventCaptured
                    stage = 'finite_target_event'
                    raise EventCaptured(f'abs(TD target)={maximum}; stopped before Actor backward/Critic fitting')
                if maximum > getattr(owner, '_event_tail_max', -1.):
                    from supermimic.hoi.event_capture import retain_tail
                    retain_tail(owner, maximum, anomaly_payload(trainer, start, ro, Y, before, rng, 'maximum_tail'))
            # Outside capture mode, large finite targets are alerts only.
            alerts = getattr(trainer, '_stability_alerts', 0)
            if float(Y.abs().max()) > stability.target_alert_abs and alerts < stability.max_alert_snapshots:
                save_anomaly(trainer, start, ro, Y, before, rng, 'finite_target_alert')
                trainer._stability_alerts = alerts + 1
            stage = 'actor_backward'
            trainer.opt.zero_grad(set_to_none=True)
            loss.backward()
            allreduce_grads(trainer.policy)
            gn = torch.nn.utils.clip_grad_norm_(trainer.policy.parameters(), cfg.grad_clip_norm)
            finite('Actor gradient norm', gn)
            torch.nn.utils.clip_grad_value_(trainer.policy.parameters(), cfg.grad_clip_value)

        losses, raw_losses, grad_norms, residuals, masses = [], [], [], [], []
        epoch_losses = []
        physical_losses = []
        imagined_losses = []
        for epoch in range(cfg.critic_epochs):
            epoch_values, epoch_mass = [], []
            for mb, idx in enumerate(trainer.critic_minibatch_indices(len(Y), Y.device, masked=ro.valid is not None)):
                stage = f'critic_e{epoch}_m{mb}'
                # Avoid invoking the network on zero-weight samples.
                idx = idx[weight[idx] > 0]
                if idx.numel() == 0:
                    continue
                pred = trainer.critic(*(x[idx] for x in X))
                closs = weighted_critic_loss(pred, Y[idx], weight[idx], stability.critic_loss, stability.huber_delta)
                imagined_losses.append(float(closs.detach()))
                if owner is not None and getattr(owner.cfg, 'physical_critic', None) is not None and owner.cfg.physical_critic.weight:
                    from supermimic.hoi.physical_critic import physical_auxiliary_loss
                    physical_loss = physical_auxiliary_loss(trainer)
                    if physical_loss is not None:
                        physical_losses.append(float(physical_loss.detach()))
                        closs = closs + owner.cfg.physical_critic.weight * physical_loss
                finite('Critic loss', closs)
                residual = pred.detach() - Y[idx]
                # Float64 diagnostics retain raw MSE even for extreme finite tails.
                raw_losses.append(float(residual.double().square().mean()))
                if epoch == 0:
                    residuals.append(residual)
                trainer.critic_opt.zero_grad(set_to_none=True)
                closs.backward()
                allreduce_grads(trainer.critic)
                cgn = torch.nn.utils.clip_grad_norm_(trainer.critic.parameters(), cfg.critic_grad_clip)
                finite('Critic gradient norm', cgn)
                trainer.critic_opt.step()
                value, mass = float(closs.detach()), float(weight[idx].sum())
                losses.append(value); masses.append(mass); grad_norms.append(float(cgn))
                epoch_values.append(value * mass); epoch_mass.append(mass)
            if not epoch_mass:
                raise ValueError('No positive-weight Critic minibatches')
            epoch_losses.append(sum(epoch_values) / sum(epoch_mass))
        stage = 'actor_step'
        trainer.opt.step()
        metrics = {
            'imag_objective': float(J.detach()),
            'imag_return_undisc': float((torch.where(active, ro.survival[:-1], 0) * torch.where(active, ro.rewards, 0)).sum(0).mean().detach()),
            'imag_reward_mean': float(ro.rewards[active].mean().detach()),
            'imag_survival_H': float(ro.survival[-1].mean().detach()),
            'imag_dhat_mean': float(ro.dhat[1:][active].mean().detach()),
            'imag_survival_mean': float(ro.survival[:-1][active].mean().detach()),
            'policy_grad_norm': float(gn),
            'action_abs_mean': float(ro.actions[active].abs().mean().detach()),
            'critic_loss': sum(l * m for l, m in zip(losses, masses)) / sum(masses),
            'critic_loss_last': losses[-1], 'critic_loss_max': max(losses),
            'critic_loss_first_epoch': epoch_losses[0], 'critic_loss_last_epoch': epoch_losses[-1],
            'critic_raw_mse_max': max(raw_losses), 'critic_grad_norm_max': max(grad_norms),
            'critic_value_mean': float(values[state_valid].mean()), 'critic_target_mean': float(Y.mean()),
            'critic_weight_effective_samples': float(weight.sum().square() / weight.square().sum()),
            'critic_samples': len(Y), 'critic_weight_mean': float(weight.mean()),
            'critic_extreme_target_count': int((Y.abs() > stability.target_alert_abs).sum()),
            'actor_lr': trainer.opt.param_groups[0]['lr'], 'critic_lr': trainer.critic_opt.param_groups[0]['lr'],
            'critic_imagined_loss_mean': sum(imagined_losses)/len(imagined_losses),
            'critic_physical_minibatches': len(physical_losses),
        }
        if physical_losses:
            metrics['critic_physical_loss_mean'] = sum(physical_losses)/len(physical_losses)
            metrics['critic_physical_data_age'] = steps_before['actor']-int(owner.physical_value_cache.actor_update)
        metrics.update(getattr(trainer,'behavior_anchor_metrics',{}))
        metrics.update(getattr(trainer,'value_bound_metrics',{}))
        metrics.update(getattr(trainer,'frozen_start_metrics',{}))
        if owner is not None and getattr(owner.cfg, 'coverage', None) is not None and owner.cfg.coverage.enabled:
            from supermimic.hoi.coverage import sampled_phase_metrics
            if start.episode_start_frame is None:
                raise ValueError('Coverage experiment is missing sampled episode origins')
            metrics.update({k: float(v) for k,v in sampled_phase_metrics(start.local_frame,start.episode_start_frame).items()})
        if ro.lengths is not None:
            metrics['imag_terminal_survival_mean'] = float(ro.survival[ro.lengths, torch.arange(ro.lengths.numel(), device=ro.lengths.device)].mean().detach())
        metrics.update({'imag_r/' + k: v for k, v in ro.reward_terms.items()})
        for prefix, values_to_log in (
            ('target', Y), ('value', values[state_valid]), ('td_error', torch.cat(residuals)),
            ('action_abs', ro.actions[active].abs()), ('survival', ro.survival[:-1][active]),
        ):
            metrics.update(distribution(prefix, values_to_log))
        previous = ro.previous_actions[:-1] if ro.previous_actions is not None else torch.cat((start.prev_action[None], ro.actions[:-1]), 0)
        metrics.update(distribution('action_delta_l2', (ro.actions - previous)[active].norm(dim=-1)))
        finite('Stable update metrics', metrics)
        if target_before is not None:
            from supermimic.hoi.target_critic import advance_target
            advance_target(owner)
            finite('Target Critic after EMA',owner.target_critic.state_dict())
            metrics['target_critic_updates']=int(owner.target_critic_steps)
            metrics['target_critic_tau']=stability.target_critic_tau
            metrics['td_uses_target_critic']=True
            metrics['actor_uses_target_critic']=stability.actor_use_target_critic
        trainer._event_critic_data = None
        return metrics
    except BaseException as error:
        # Full Actor/Critic transaction restoration, including optimizer moments.
        trainer.policy.load_state_dict(before['policy'])
        trainer.critic.load_state_dict(before['critic'])
        trainer.opt.load_state_dict(before['actor_optimizer'])
        trainer.critic_opt.load_state_dict(before['critic_optimizer'])
        trainer.opt.zero_grad(set_to_none=True)
        trainer.critic_opt.zero_grad(set_to_none=True)
        if target_before is not None:
            owner.target_critic.load_state_dict(target_before[0])
            owner.target_critic_steps.copy_(target_before[1])
        if owner is not None:
            owner.learning_safety.steps.update(steps_before)
        save_anomaly(trainer, start, ro, Y, before, rng, stage, error)
        raise
