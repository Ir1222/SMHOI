"""Decompose a frozen Actor objective's raw BPTT gradient without optimization.

Actual production rollout and reward tensors are captured, not reimplemented.
Raw gradients and a read-only hypothetical Adam step describe one diagnostic
batch; neither establishes a causal failure or measures physical improvement.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.play import _restore_config
from supermimic.hoi.policy_features import CRITIC_SLICES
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



@torch.no_grad()
def hypothetical_adam_delta(optimizer, parameters, ascent_gradient, horizon, clip_norm, clip_value):
    """Read-only next-step direction for this diagnostic batch, including stored moments."""
    gradient = -ascent_gradient/horizon
    factor = (clip_norm/(gradient.norm()+1e-6)).clamp(max=1)
    gradient = (gradient*factor).clamp(-clip_value, clip_value)
    groups = {id(p): group for group in optimizer.param_groups for p in group['params']}
    values, offset = [], 0
    for parameter in parameters:
        group = groups[id(parameter)]
        assert not group.get('amsgrad') and not group.get('maximize') and group.get('weight_decay', 0) == 0
        state = optimizer.state.get(parameter, {})
        grad = gradient[offset:offset+parameter.numel()].view_as(parameter)
        offset += parameter.numel()
        step = int(state.get('step', 0))+1
        beta1, beta2 = group['betas']
        first = state.get('exp_avg', torch.zeros_like(parameter))*beta1 + grad*(1-beta1)
        second = state.get('exp_avg_sq', torch.zeros_like(parameter))*beta2 + grad.square()*(1-beta2)
        denom = second.sqrt()/(1-beta2**step)**.5 + group['eps']
        values.append((-group['lr']/(1-beta1**step)*first/denom).flatten())
    assert offset == ascent_gradient.numel()
    return torch.cat(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--robot-subterms', action='store_true', help='Also measure each unchanged Robot reward component')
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
                _, objective, rollout, inputs, xi_norm = trainer.policy_trainer.actor_loss(start)
                assert len(capture.terms) == cfg.policy_trainer.horizon
                components = {name: objective.new_zeros(()) for name in
                              ('robot_tracking', 'regularization', 'box_tracking', 'proximity')}
                robot_parts = ({name: objective.new_zeros(()) for name in capture.term_names[:6]}
                               if args.robot_subterms else {})
                slices = {'robot_tracking': slice(0, 6), 'regularization': slice(6, 8),
                          'box_tracking': slice(8, 12), 'proximity': slice(12, 13)}
                for step, terms in enumerate(capture.terms):
                    rows = rollout.valid[step].nonzero().squeeze(-1)
                    assert terms.shape == (13, len(rows))
                    coefficient = cfg.policy_trainer.gamma**step * rollout.survival[step, rows] / args.batch_size
                    for name, columns in slices.items():
                        components[name] = components[name] + (terms[columns].sum(0)*coefficient).sum()
                    for index, name in enumerate(robot_parts):
                        robot_parts[name] = robot_parts[name] + (terms[index]*coefficient).sum()
                immediate = sum(components.values())
                expected_immediate = (
                    cfg.policy_trainer.gamma**torch.arange(cfg.policy_trainer.horizon, device=trainer.device)[:, None]
                    * torch.where(rollout.valid, rollout.survival[:-1]*rollout.rewards, 0)
                ).sum(0).mean()
                torch.testing.assert_close(immediate, expected_immediate, atol=2e-6, rtol=2e-6)
                components['critic_bootstrap'] = objective-immediate
                primary_names = tuple(components)
                if robot_parts:
                    torch.testing.assert_close(sum(robot_parts.values()), components['robot_tracking'], atol=2e-6, rtol=2e-6)
                components.update({f'robot_term/{name}': value for name, value in robot_parts.items()})
                # Same scalar terminal value, but cut only its direct previous-action input path.
                feat, goals, root_error = inputs
                rows = rollout.bootstrap.nonzero().squeeze(-1)
                lengths = rollout.lengths[rows]
                previous = CRITIC_SLICES['previous_clean_action']
                selected = feat[lengths, rows]
                cut = torch.cat((selected[:, :previous.start], selected[:, previous].detach(),
                                 selected[:, previous.stop:]), -1)
                value = trainer.critic(cut, goals[lengths, rows], xi_norm[rows], root_error[lengths, rows])
                without_direct_action = (cfg.policy_trainer.gamma**lengths
                                         * rollout.survival[lengths, rows]*value).sum()/args.batch_size
                torch.testing.assert_close(without_direct_action, components['critic_bootstrap'], atol=2e-6, rtol=2e-6)
                components['critic_direct_previous_action_path'] = components['critic_bootstrap']-without_direct_action
                components['critic_other_paths'] = without_direct_action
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
            parts = sum(gradients[name] for name in primary_names)
            error = float((total-parts).norm()/total.norm().clamp_min(1e-12))
            cosine = {}
            for left, a in gradients.items():
                cosine[left] = {right: float(torch.dot(a, b)/(a.norm()*b.norm()).clamp_min(1e-20))
                                for right, b in gradients.items()}
            delta = hypothetical_adam_delta(trainer.policy_trainer.opt, [p for _, p in named], total,
                                             cfg.policy_trainer.horizon, cfg.policy_trainer.grad_clip_norm,
                                             cfg.policy_trainer.grad_clip_value)
            finite('hypothetical Adam direction', delta)
            adam_direction = {
                'parameter_step_l2': float(delta.norm()),
                'component_directional_derivative': {key: float(torch.dot(value, delta)) for key, value in gradients.items()},
                'component_cosine_with_step': {key: float(torch.dot(value, delta)/(value.norm()*delta.norm()).clamp_min(1e-20))
                                               for key, value in gradients.items()},
                'meaning': 'Predicted next Adam delta for this diagnostic batch and saved optimizer moments, '
                           'without applying it; local derivatives through the current learned WM, not physical outcomes.',
            }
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
                'gradient_sum_relative_l2_error': error, 'primary_components': list(primary_names),
                'robot_subterms_included': args.robot_subterms,
                'hypothetical_adam_direction': adam_direction,
                'meaning': 'Raw ascent gradients of the unchanged production objective on one recorded Replay batch. '
                           'Each reward component includes its survival-factor derivative. Raw gradient sections precede clipping/Adam; '
                           'the separately reported hypothetical step includes saved Adam moments without applying updates. '
                           'Not a causal ablation or task-success measure.',
            }
            (args.output/'gradient_sources.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            print(json.dumps(result, allow_nan=False))
        finally:
            trainer.policy_trainer.step_fn = original
            trainer.close()


if __name__ == '__main__':
    main()
