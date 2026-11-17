"""Explicit opt-in experiments for the 2026-11-16 stability plan."""

from dataclasses import dataclass
from typing import Literal
import math


@dataclass
class StabilityCfg:
    enabled: bool = False
    capture_events: bool = False  # Full pre-WM boundary; stop before fitting extreme targets.
    critic_survival_weight: bool = False
    critic_loss: Literal['mse', 'huber'] = 'mse'
    huber_delta: float = 1.0
    target_alert_abs: float = 1000.0
    max_alert_snapshots: int = 3
    evaluation_snapshot_interval: int = 250  # Actor updates; compact, never resumable.
    stop_after_actor_updates: int | None = None  # Operational experiment segment limit.
    actor_decay_updates: int | None = None
    actor_hold_updates: int = 1000
    actor_final_ratio: float = 0.1
    actor_update_offset: int = 0  # Inherited updates at an explicit experiment fork.
    target_critic_tau: float | None = None  # Once per successful Actor update.
    actor_use_target_critic: bool = False  # Separate ablation from target-only TD.
    critic_remaining_time: bool = False  # Critic only; finite-horizon identifiability.
    critic_horizon_scale: bool = False  # V=(1-gamma**T)*raw network; known natural horizon.
    finite_horizon_value_bound: bool = False  # Project bootstrap/targets to the known upper return bound.
    policy_discount_experiment: bool = False  # Explicit objective migration; preserve sampler semantics.

    def validate(self):
        if self.capture_events and not self.enabled:
            raise ValueError("Event capture requires stability.enabled")
        if self.critic_loss not in ('mse', 'huber'):
            raise ValueError('Unknown stability Critic loss')
        if any(not math.isfinite(x) or x <= 0 for x in (self.huber_delta, self.target_alert_abs)):
            raise ValueError('Stability scales must be finite and positive')
        if self.max_alert_snapshots < 0:
            raise ValueError('Invalid anomaly snapshot count')
        if self.evaluation_snapshot_interval < 1 or (self.stop_after_actor_updates is not None and self.stop_after_actor_updates < 1):
            raise ValueError('Stability update intervals must be positive')
        if self.actor_hold_updates < 0 or (self.actor_decay_updates is not None and self.actor_decay_updates <= self.actor_hold_updates):
            raise ValueError('Actor LR decay must end after its hold interval')
        if self.actor_update_offset < 0:
            raise ValueError('Actor update offset cannot be negative')
        if self.target_critic_tau is not None and (not self.enabled or not math.isfinite(self.target_critic_tau) or not 0<self.target_critic_tau<=1):
            raise ValueError('Target Critic requires stability.enabled and tau in (0,1]')
        if self.actor_use_target_critic and self.target_critic_tau is None:
            raise ValueError('Actor target value requires a target Critic')
        if self.critic_remaining_time and not self.enabled:
            raise ValueError('Critic remaining time requires stability.enabled')
        if self.critic_horizon_scale and not self.critic_remaining_time:
            raise ValueError('Critic horizon scale requires remaining-time input')
        if self.finite_horizon_value_bound and not self.enabled:
            raise ValueError('Finite-horizon value bounds require stability.enabled')
        if self.policy_discount_experiment and not self.enabled:
            raise ValueError('Policy discount experiments require stability.enabled')
        if not math.isfinite(self.actor_final_ratio) or not 0 < self.actor_final_ratio <= 1:
            raise ValueError('Invalid Actor schedule final ratio')
        if self.actor_decay_updates is not None and not self.enabled:
            raise ValueError('Actor-update schedule requires stability.enabled')
        if not self.enabled and (self.critic_survival_weight or self.critic_loss != 'mse'):
            raise ValueError('Critic stability experiments require stability.enabled')


def actor_update_lr_factor(cfg, actor_updates):
    """Count actual completed Actor updates; WM startup and wall time are excluded."""
    if cfg.actor_decay_updates is None:
        raise ValueError('No Actor-update LR schedule selected')
    if actor_updates < 0:
        raise ValueError('Actor update count cannot be negative')
    fraction = min(1., max(0., (actor_updates-cfg.actor_hold_updates)/(cfg.actor_decay_updates-cfg.actor_hold_updates)))
    return cfg.actor_final_ratio + (1-cfg.actor_final_ratio)*.5*(1+math.cos(math.pi*fraction))
