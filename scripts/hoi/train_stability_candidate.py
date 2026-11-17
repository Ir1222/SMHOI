"""Instantiate controlled candidates from the archived best configuration."""

import argparse
import json
from pathlib import Path
import torch

from supermimic.hoi.play import _restore_config
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.train import execute


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--variant', choices=['b0','s1','s2'], required=True)
    p.add_argument('--actor-updates', type=int, default=500)
    p.add_argument('--max-hours',type=float,help='Operational wall-time cap; Actor update budget stays explicit')
    p.add_argument('--checkpoint-interval',type=int,help='Full recovery saves in environment iterations; evaluation cadence is unchanged')
    p.add_argument('--capture-events', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--initialize', type=Path, default=Path('logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt'))
    p.add_argument('--initialization-layout', choices=['anchor', 'legacy'], default='anchor',
                   help='Weights-only source layout: anchor 5000 or legacy non-anchor 18350')
    p.add_argument('--full-start-ratio', type=float, default=0.)
    p.add_argument('--phase-uniform-ratio', type=float, default=0.)
    p.add_argument('--normalized-hard-ratio', type=float, default=0.)
    p.add_argument('--actor-lr', type=float)
    p.add_argument('--critic-lr', type=float)
    p.add_argument('--policy-gamma', type=float,
                   help='Explicit Actor/TD discount experiment; retain inherited sampler discount and normalization')
    p.add_argument('--actor-decay-updates', type=int)
    p.add_argument('--physical-critic-weight', type=float, default=0.)
    p.add_argument('--physical-critic-interval',type=int,help='Frozen physical MC collection interval in Actor updates')
    p.add_argument('--physical-critic-max-age',type=int,help='Maximum age of cached physical MC data in Actor updates')
    p.add_argument('--frozen-start-ratio',type=float)
    p.add_argument('--frozen-start-interval',type=int)
    p.add_argument('--frozen-start-max-age',type=int)
    p.add_argument('--wm-failure-window-ratio', type=float)
    p.add_argument('--behavior-anchor-weight',type=float)
    p.add_argument('--behavior-teacher',type=Path)
    p.add_argument('--target-critic-tau',type=float)
    p.add_argument('--actor-use-target-critic',action='store_true')
    p.add_argument('--critic-remaining-time',action='store_true')
    p.add_argument('--critic-horizon-scale',action='store_true')
    p.add_argument('--finite-horizon-value-bound', action='store_true')
    p.add_argument('--fork-from',type=Path)
    p.add_argument('--fork-rng-seed',type=int)
    args = p.parse_args()
    if args.fork_from is not None and args.initialization_layout != 'anchor':
        p.error('--initialization-layout legacy applies only to weights-only --initialize')
    inherited=0
    if args.fork_from is not None:
        saved=torch.load(args.fork_from,map_location='cpu',weights_only=True,mmap=True)
        base=saved['config']; inherited=saved['optimizer_steps']['actor']
    else:
        base = json.loads(Path('docs/hoi/best_known_20261116/config.json').read_text())
    cfg = _restore_config(HOITrainConfig(), base)
    cfg.log_root, cfg.run_name, cfg.seed = args.output.parent, args.output.name, args.seed
    cfg.resume = cfg.initialize_from = cfg.initialize_anchor_from = None
    if args.fork_from is None:
        if args.initialization_layout == 'legacy':
            cfg.initialize_from = args.initialize
        else:
            cfg.initialize_anchor_from = args.initialize
    if args.fork_from is not None:
        cfg.fork_from=args.fork_from; cfg.fork_rng_seed=args.fork_rng_seed
        cfg.stability.actor_update_offset=inherited
        cfg.seed=base['seed'] if args.fork_rng_seed is None else args.fork_rng_seed
    cfg.stability.enabled = True
    cfg.stability.capture_events = args.capture_events
    cfg.stability.critic_survival_weight = args.variant in ('s1','s2')
    cfg.stability.critic_loss = 'huber' if args.variant == 's2' else 'mse'
    cfg.stability.stop_after_actor_updates = inherited+args.actor_updates
    if args.max_hours is not None:
        cfg.schedule.max_hours=args.max_hours
    if args.checkpoint_interval is not None:
        cfg.schedule.checkpoint_interval=args.checkpoint_interval
    if any((args.full_start_ratio,args.phase_uniform_ratio,args.normalized_hard_ratio)):
        cfg.coverage.full_start_ratio = args.full_start_ratio
        cfg.coverage.phase_uniform_ratio = args.phase_uniform_ratio
        cfg.coverage.normalized_hard_ratio = args.normalized_hard_ratio
    if args.actor_lr is not None:
        cfg.policy_trainer.lr = args.actor_lr
    if args.critic_lr is not None:
        cfg.policy_trainer.critic_lr = args.critic_lr
    if args.policy_gamma is not None:
        cfg.sampler_gamma = cfg.effective_sampler_gamma
        cfg.policy_trainer.gamma = args.policy_gamma
        cfg.stability.policy_discount_experiment = True
    if args.actor_decay_updates is not None:
        cfg.stability.actor_decay_updates = args.actor_decay_updates
    if args.frozen_start_ratio is not None:
        cfg.frozen_starts.ratio=args.frozen_start_ratio
    if args.frozen_start_interval is not None:
        cfg.frozen_starts.collect_interval=args.frozen_start_interval
    if args.frozen_start_max_age is not None:
        cfg.frozen_starts.max_age_updates=args.frozen_start_max_age
    if args.wm_failure_window_ratio is not None:
        cfg.wm_failure_window_ratio = args.wm_failure_window_ratio
    if args.behavior_anchor_weight is not None:
        cfg.behavior_anchor.weight=args.behavior_anchor_weight
    if args.behavior_teacher is not None:
        from supermimic.hoi.reference import sha256
        cfg.behavior_anchor.teacher_checkpoint=str(args.behavior_teacher.resolve())
        cfg.behavior_anchor.teacher_sha256=sha256(args.behavior_teacher)
    if args.physical_critic_weight:
        cfg.physical_critic.weight = args.physical_critic_weight
    if args.physical_critic_interval is not None:
        cfg.physical_critic.collect_interval=args.physical_critic_interval
    if args.physical_critic_max_age is not None:
        cfg.physical_critic.max_age_updates=args.physical_critic_max_age
    if args.target_critic_tau is not None:
        cfg.stability.target_critic_tau=args.target_critic_tau
    if args.actor_use_target_critic:
        cfg.stability.actor_use_target_critic=True
    if args.critic_remaining_time:
        cfg.stability.critic_remaining_time=True
    if args.critic_horizon_scale:
        cfg.stability.critic_horizon_scale=True
    if args.finite_horizon_value_bound:
        cfg.stability.finite_horizon_value_bound=True
    cfg.validate()
    execute(cfg)


if __name__ == '__main__':
    main()
