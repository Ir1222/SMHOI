"""Explicit opt-in experiments for the 2026-11-16 stability plan."""

from dataclasses import dataclass
from typing import Literal
import math


@dataclass
class StabilityCfg:
    enabled: bool = False
    critic_survival_weight: bool = False
    critic_loss: Literal['mse', 'huber'] = 'mse'
    huber_delta: float = 1.0
    target_alert_abs: float = 1000.0
    max_alert_snapshots: int = 3
    evaluation_snapshot_interval: int = 250  # Actor updates; compact, never resumable.
    stop_after_actor_updates: int | None = None  # Operational experiment segment limit.

    def validate(self):
        if self.critic_loss not in ('mse', 'huber'):
            raise ValueError('Unknown stability Critic loss')
        if any(not math.isfinite(x) or x <= 0 for x in (self.huber_delta, self.target_alert_abs)):
            raise ValueError('Stability scales must be finite and positive')
        if self.max_alert_snapshots < 0:
            raise ValueError('Invalid anomaly snapshot count')
        if self.evaluation_snapshot_interval < 1 or (self.stop_after_actor_updates is not None and self.stop_after_actor_updates < 1):
            raise ValueError('Stability update intervals must be positive')
        if not self.enabled and (self.critic_survival_weight or self.critic_loss != 'mse'):
            raise ValueError('Critic stability experiments require stability.enabled')
