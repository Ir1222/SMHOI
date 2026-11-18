"""Separate changed H16 reached states from changed continuation policy."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import torch

from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard
from probe_actor_remaining_return import native, summarize
from probe_actor_update_response import assert_restored, assert_tree_equal
from probe_native_action_response import stats
from probe_teacher_actions import checkpoint


class FixedContinuation:
    def __init__(self, owner, original):
        self.head = owner.act
        self.tail = deepcopy(owner.policy).requires_grad_(False).eval()
        self.tail.load_state_dict(original)
        self.calls = 0

    @torch.no_grad()
    def __call__(self, obs):
        self.calls += 1
        if self.calls <= 16:
            return self.head(obs)
        return self.tail(obs['policy'], obs['goal'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--proposal-directory', type=Path, required=True)
    p.add_argument('--same-start-directory', type=Path, required=True)
    p.add_argument('--remaining-directory', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(.24)
    proposal = torch.load(a.proposal_directory / 'actor_proposal.pt', map_location='cpu', weights_only=True)
    context = torch.load(a.proposal_directory / 'native_initial_context.pt', map_location='cpu', weights_only=True)
    prediction = torch.load(a.same_start_directory / 'per_world_components.pt', map_location='cpu', weights_only=True)
    baseline, repeat, full = [torch.load(a.remaining_directory / (k + '_remaining.pt'), map_location='cpu', weights_only=True, mmap=True)
                              for k in ('baseline', 'baseline_repeat', 'full')]
    with checkpoint(a.checkpoint) as (saved, source_sha):
        if source_sha != context['source_checkpoint_sha256']:
            raise ValueError('Native source differs')
        assert_tree_equal(saved['models']['policy'], proposal['original'])
        cfg = replace(_restore_config(HOITrainConfig(), saved['config']), log_root=a.output, run_name='runtime', resume=None)
        if cfg.env.num_envs != 4096:
            raise ValueError('Expected the original4096 native workspace')
        with SolverGuard() as guard:
            owner = HOITrainer(cfg, guard)
            try:
                continuation = FixedContinuation(owner, proposal['original'])
                owner.act = continuation
                branch = native(owner, saved, proposal['proposed'], 'full_prefix_baseline_tail', context, full['first_action'], baseline)
                assert_tree_equal(continuation.tail.state_dict(), proposal['original'], 'continuation_policy')
                torch.save(branch, a.output / 'fixed_continuation.pt')
                noise_error = float((branch['action_noise'] - baseline['action_noise']).abs().max())
                if noise_error > 2e-6:
                    raise ValueError('Action noise differs')
                predicted = prediction['full']['vectors']['imagined_tail'] - prediction['baseline']['vectors']['imagined_tail']
                result = {
                    'source_checkpoint_sha256': source_sha, 'script_sha256': sha256(Path(__file__)),
                    'physical_environment_transitions': 4096 * len(branch['rows']['valid']), 'new_optimizer_updates': 0,
                    'action_noise_max_difference': noise_error,
                    'same_full_prefix_immediate_difference': stats(branch['vectors']['native_immediate'] - full['vectors']['native_immediate']),
                    'same_full_prefix_critic_tail_difference': stats(branch['vectors']['native_critic_tail'] - full['vectors']['native_critic_tail']),
                    'changed_continuation_tail_difference_full_minus_fixed': stats(full['vectors']['measured_tail'] - branch['vectors']['measured_tail']),
                    'phases': summarize(branch, baseline, repeat, predicted),
                    'guard': guard.evidence(),
                    'scope': 'First16 actions use the saved proposed Actor; subsequent feedback uses frozen original Actor. Same original native worlds and step RNG. This separates reached-state effects from changing the subsequent policy, with native numerical and action-noise limitations retained. No new proposal or learning; not a long-training fix.',
                    'automatic_promotion': False}
                ck.restore(owner, saved); assert_restored(owner, saved)
                result['all_models_optimizers_counters_restored'] = True
                (a.output / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
            finally:
                owner.close()


if __name__ == '__main__':
    main()
