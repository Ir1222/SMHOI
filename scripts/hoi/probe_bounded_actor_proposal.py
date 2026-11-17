"""Single-factor Actor proposal on a recorded batch, without native stepping."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import torch

from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.imagination import HOIStartBatch
from supermimic.hoi.play import PlayConfig, load_play_source
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard, finite
from supermimic.imagination.policy_trainer import frozen_parameters
from supermimic.training.distributed import allreduce_grads
from probe_actor_update_response import assert_tree_equal
from probe_teacher_actions import checkpoint


def maximum_difference(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in a if a[k].is_floating_point())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--proposal-directory', type=Path, required=True)
    p.add_argument('--old-source-manifest', type=Path, required=True)
    p.add_argument('--new-source-manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--memory-fraction', type=float, default=.26)
    p.add_argument('--diagnostic-batch-limit', type=int, help='Software smoke only; disables historical full-batch proposal comparison')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    if not 0 < a.memory_fraction <= 1:
        raise ValueError('Invalid diagnostic memory fraction')
    torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    old_manifest = json.loads(a.old_source_manifest.read_text())
    new_manifest = json.loads(a.new_source_manifest.read_text())
    cfg, evaluation = load_play_source(PlayConfig(a.proposal_directory / 'baseline_evaluation.pt', a.output / 'runtime'))
    recorded = torch.load(a.proposal_directory / 'sampled_actor_batch.pt', map_location='cpu', weights_only=True)
    if a.diagnostic_batch_limit is not None:
        n = a.diagnostic_batch_limit
        if not 1 <= n < 4096:
            raise ValueError('Smoke subset must be smaller than the original4096 batch')
        for key, value in recorded['start'].items():
            if isinstance(value, torch.Tensor):
                recorded['start'][key] = value[:, :n] if key in ('hist_states', 'hist_actions') else value[:n]
            elif key == 'reference_sha256':
                recorded['start'][key] = value[:n]
    previous = torch.load(a.proposal_directory / 'actor_proposal.pt', map_location='cpu', weights_only=True)
    with checkpoint(a.checkpoint) as (saved, source_sha):
        if saved['identity']['code_sha256'] != old_manifest['code_sha256']:
            raise ValueError('Unexpected source implementation')
        assert_tree_equal(saved['models']['policy'], previous['original'])
        with SolverGuard() as guard:
            owner = HOITrainer(cfg, guard)
            try:
                if owner.identity['code_sha256'] != new_manifest['code_sha256']:
                    raise ValueError('Candidate source differs from frozen manifest')
                for key in owner.identity.keys() - {'native_model', 'code_sha256'}:
                    if owner.identity[key] != saved['identity'][key]:
                        raise ValueError('Fixed physical/dependency identity changed: ' + key)
                for name in ('wm', 'policy', 'critic'):
                    getattr(owner, name).load_state_dict(saved['models'][name], strict=True)
                start = HOIStartBatch(**{k: v.to(owner.device) if isinstance(v, torch.Tensor) else v
                                         for k, v in recorded['start'].items()})
                if len(start.frame) != (a.diagnostic_batch_limit or 4096):
                    raise ValueError('The original4096 sampled starts are required')
                results, policies = {}, {}
                trainer = owner.policy_trainer
                for label, bounded in [('baseline', False), ('baseline_repeat', False), ('bounded', True)]:
                    owner.policy.load_state_dict(saved['models']['policy'])
                    trainer.opt.load_state_dict(ck.cpu_tree(saved['optimizers']['actor']))
                    trainer.stability.finite_horizon_value_bound = bounded
                    trainer.value_bound_metrics = {}
                    ck.restore_rng(recorded['imagination_rng'])
                    torch.cuda.empty_cache()
                    with frozen_parameters(owner.wm, owner.critic):
                        loss, score, ro, inputs, xi = trainer.actor_loss(start)
                        finite('Conditional bounded proposal', loss, score, ro.rewards)
                        trainer.opt.zero_grad(set_to_none=True)
                        loss.backward()
                        allreduce_grads(owner.policy)
                        grad = torch.nn.utils.clip_grad_norm_(owner.policy.parameters(), trainer.cfg.grad_clip_norm)
                        finite('Conditional bounded gradient', grad)
                        torch.nn.utils.clip_grad_value_(owner.policy.parameters(), trainer.cfg.grad_clip_value)
                        trainer.opt.step()
                    policies[label] = ck.cpu_tree(owner.policy.state_dict())
                    results[label] = {'objective_before': float(score.detach()), 'gradient_norm': float(grad),
                                      'value_bounds': dict(trainer.value_bound_metrics),
                                      'max_parameter_change': maximum_difference(policies[label], saved['models']['policy'])}
                    del loss, score, ro, inputs, xi
                    for name in ('wm', 'critic'):
                        assert_tree_equal(getattr(owner, name).state_dict(), saved['models'][name], name)
                repeat = maximum_difference(policies['baseline'], policies['baseline_repeat'])
                prior = maximum_difference(policies['baseline'], previous['proposed']) if a.diagnostic_batch_limit is None else None
                if repeat > 2e-6 or (prior is not None and prior > 2e-6):
                    raise ValueError(f'Unresolved baseline proposal mismatch: repeat={repeat}, historical={prior}')
                if owner.learning_safety.steps != {'wm': 0, 'actor': 3, 'critic': 0}:
                    raise ValueError('Expected exactly three scratch Actor steps')
                for label in ('baseline', 'bounded'):
                    config = deepcopy(saved['config'])
                    config['stability']['finite_horizon_value_bound'] = label == 'bounded'
                    artifact = {'schema': saved['schema'], 'artifact_kind': 'evaluation weights',
                        'features': saved['features'], 'identity': owner.identity, 'config': config,
                        'models': {**saved['models'], 'policy': policies[label]},
                        'optimizer_steps': saved['optimizer_steps'], 'counters': saved['counters'],
                        'diagnostic_intervention': {'kind': 'one conditional Actor Adam proposal',
                            'batch_size': len(start.frame), 'software_smoke_only': a.diagnostic_batch_limit is not None,
                            'finite_horizon_value_bound': label == 'bounded', 'source_checkpoint_sha256': source_sha,
                            'committed_training_updates': 0, 'full_resume_allowed': False}}
                    torch.save(artifact, a.output / (label + '_evaluation.pt'))
                report = {'source_checkpoint_sha256': source_sha, 'source_identity': saved['identity'],
                    'diagnostic_identity': owner.identity, 'script_sha256': sha256(Path(__file__)),
                    'recorded_batch_sha256': sha256(a.proposal_directory / 'sampled_actor_batch.pt'),
                    'scratch_actor_updates': 3, 'physical_steps': 0, 'wm_critic_updates': 0,
                    'batch_size': len(start.frame), 'software_smoke_only': a.diagnostic_batch_limit is not None,
                    'committed_training_updates': 0, 'branches': results,
                    'baseline_repeat_max_parameter_difference': repeat,
                    'baseline_historical_max_parameter_difference': prior,
                    'bounded_baseline_max_parameter_difference': maximum_difference(policies['bounded'], policies['baseline']),
                    'scope': 'Recorded Actor batch (or explicitly named first-N software-smoke subset) and source Actor Adam; no new sampling or preceding WM update. One environment constructs fixed physical features only. Explicit code migration, all other physical/dependency identities checked. This is not full native resume or a long-training test.',
                    'automatic_promotion': False}
                (a.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
                print(json.dumps({k: v for k, v in report.items() if 'identity' not in k}), flush=True)
            finally:
                owner.close()


if __name__ == '__main__':
    main()
