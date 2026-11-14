"""Decompose a frozen Actor objective's raw BPTT gradient without optimization.

Actual production rollout and reward tensors are captured, not reimplemented.
The result describes one fixed diagnostic batch before Adam/clipping; it does
not prove a causal training failure or simulate a real optimizer update.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard, finite
from supermimic.imagination.policy_trainer import frozen_parameters


class CaptureStep:
    def __init__(self, original):
        self.original = original
        self.terms = []

    def __call__(self, *args, **kwargs):
        result = self.original(*args, **kwargs)
        self.terms.append(result[2])  # Production term-vector, with its autograd graph.
        return result

    def __getattr__(self, key):
        return getattr(self.original, key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Positive diagnostic batch required')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg = _restore_config(HOITrainConfig(), saved['config'])
    cfg = replace(cfg, log_root=args.output.parent, run_name=args.output.name, resume=args.checkpoint)
    with SolverGuard() as guard:
        trainer = HOITrainer(cfg, guard)
        original = trainer.policy_trainer.step_fn
        try:
            before = dict(trainer.learning_safety.steps)
            policy_before = ck.cpu_tree(trainer.policy.state_dict())
            torch.manual_seed(args.seed)
            start = trainer.buffer.sample_starts(args.batch_size, cfg.policy_trainer.history)
            torch.save(ck.cpu_tree(vars(start)), args.output/'starts.pt')
            capture = CaptureStep(original)
            trainer.policy_trainer.step_fn = capture
            named = list(trainer.policy.named_parameters())
            gradients, stats = {}, {}
            with frozen_parameters(trainer.wm, trainer.critic):
                _, objective, rollout, _, _ = trainer.policy_trainer.actor_loss(start)
                assert len(capture.terms) == cfg.policy_trainer.horizon
                components = {name: objective.new_zeros(()) for name in
                              ('robot_tracking', 'regularization', 'box_tracking', 'proximity')}
                slices = {'robot_tracking': slice(0, 6), 'regularization': slice(6, 8),
                          'box_tracking': slice(8, 12), 'proximity': slice(12, 13)}
                for step, terms in enumerate(capture.terms):
                    rows = rollout.valid[step].nonzero().squeeze(-1)
                    assert terms.shape == (13, len(rows))
                    coefficient = cfg.policy_trainer.gamma**step * rollout.survival[step, rows] / args.batch_size
                    for name, columns in slices.items():
                        components[name] = components[name] + (terms[columns].sum(0)*coefficient).sum()
                immediate = sum(components.values())
                expected_immediate = (
                    cfg.policy_trainer.gamma**torch.arange(cfg.policy_trainer.horizon, device=trainer.device)[:, None]
                    * torch.where(rollout.valid, rollout.survival[:-1]*rollout.rewards, 0)
                ).sum(0).mean()
                torch.testing.assert_close(immediate, expected_immediate, atol=2e-6, rtol=2e-6)
                components['critic_bootstrap'] = objective-immediate
                components['total'] = objective
                for i, (name, value) in enumerate(components.items()):
                    trainer.policy.zero_grad(set_to_none=True)
                    value.backward(retain_graph=i < len(components)-1)
                    values = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                              for _, p in named]
                    finite('frozen Actor gradient decomposition', values)
                    gradients[name] = torch.cat([v.flatten() for v in values])
                    group = {}
                    for (parameter_name, _), gradient in zip(named, values):
                        prefix = parameter_name.split('.')[0]
                        group[prefix] = group.get(prefix, gradient.new_zeros(())) + gradient.square().sum()
                    stats[name] = {'objective': float(value.detach()),
                                   'raw_gradient_l2': float(gradients[name].norm()),
                                   'gradient_groups_l2': {key: float(x.sqrt()) for key, x in group.items()}}
            total = gradients['total']
            parts = sum(v for k, v in gradients.items() if k != 'total')
            error = float((total-parts).norm()/total.norm().clamp_min(1e-12))
            cosine = {}
            for left, a in gradients.items():
                cosine[left] = {right: float(torch.dot(a, b)/(a.norm()*b.norm()).clamp_min(1e-20))
                                for right, b in gradients.items()}
            assert trainer.learning_safety.steps == before
            for key, value in trainer.policy.state_dict().items():
                assert torch.equal(value.cpu(), policy_before[key]), key
            result = {
                'checkpoint': str(args.checkpoint), 'checkpoint_sha256': sha256(args.checkpoint),
                'script_sha256': sha256(Path(__file__)), 'starts_sha256': sha256(args.output/'starts.pt'),
                'source_actor_updates': saved['optimizer_steps']['actor'],
                'seed': args.seed, 'diagnostic_batch': args.batch_size,
                'horizon': cfg.policy_trainer.horizon, 'optimizer_updates': 0, 'physical_steps': 0,
                'actor_state_unchanged': True, 'components': stats, 'gradient_cosine': cosine,
                'gradient_sum_relative_l2_error': error,
                'meaning': 'Raw ascent gradients of the unchanged production objective on one reproducible Replay batch. '
                           'Each reward component includes its survival-factor derivative. Before clipping/Adam, '
                           'not the actual optimizer update direction, not a causal ablation or task-success measure.',
            }
            (args.output/'gradient_sources.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            print(json.dumps(result, allow_nan=False))
        finally:
            trainer.policy_trainer.step_fn = original
            trainer.close()


if __name__ == '__main__':
    main()
