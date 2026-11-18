"""Known finite-task upper return bound; never a fabricated lower bound."""
import math

import torch


def discounted_upper_bound(remaining, max_step_reward, gamma, *, dtype):
    if not math.isfinite(max_step_reward) or max_step_reward <= 0:
        raise ValueError('A positive finite production reward upper bound is required')
    if not math.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError('Discount must be in [0,1]')
    if bool((remaining < 0).any()):
        raise ValueError('Remaining natural horizon cannot be negative')
    t = remaining.to(dtype=dtype)
    if gamma == 1:
        return max_step_reward * t
    if gamma == 0:
        return max_step_reward * (t > 0).to(dtype)
    return max_step_reward * (-torch.expm1(t * math.log(gamma))) / (1 - gamma)


def rollout_bounds(trainer, ro):
    context = ro.context
    remaining = context.registry.lengths(context.start.clip_id)[None] - 1 - context.local_frames
    return discounted_upper_bound(remaining, trainer.reward.max_step_reward, trainer.cfg.gamma, dtype=ro.states.dtype)


def project(trainer, values, upper, valid, label):
    if values.shape != upper.shape or valid.shape != values.shape:
        raise ValueError('Value-bound sample alignment differs')
    excess = (values.detach() - upper)[valid]
    metrics = getattr(trainer, 'value_bound_metrics', {})
    metrics.update({f'value_bound/{label}_fraction': float((excess > 0).float().mean()) if excess.numel() else 0.,
                    f'value_bound/{label}_raw_excess_max': float(excess.clamp_min(0).max()) if excess.numel() else 0.})
    trainer.value_bound_metrics = metrics
    # Values used for diagnostics and raw regression predictions stay untouched.
    # Negative failures retain their magnitude; this is an upper projection only.
    return torch.minimum(values, upper)
