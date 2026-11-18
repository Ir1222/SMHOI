"""Measure remaining native returns of an already saved conditional Actor step.

Restore all 4096 worlds, never resample starts or step an optimizer. A repeated
baseline measures physical numerical variation. Rewards after each original
episode's first terminal are excluded, including after an early failure.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch

from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard, finite
from probe_actor_update_response import assert_restored, assert_tree_equal
from probe_native_action_response import PHASES, stats, tensor_sha
from probe_teacher_actions import checkpoint


def discounted_parts(reward, valid, gamma, split=16):
    """Return components in initial-state units, without any value bootstrap."""
    weights = gamma ** torch.arange(len(reward), dtype=torch.float64)
    measured = torch.where(valid, reward.double(), 0) * weights[:, None]
    return measured[:split].sum(0), measured[split:].sum(0)


@torch.no_grad()
def native(owner, saved, policy, label, context, prior_action, baseline=None):
    ck.restore(owner, saved)
    owner.policy.load_state_dict(policy, strict=True)
    observation, _ = owner.env.reset()
    r = owner.recorder
    initial = {k: getattr(r, k).cpu().clone() for k in
               ('state', 'xi', 'frame', 'clip', 'previous_action')}
    initial.update(policy_observation=observation['policy'].cpu().clone(),
                   goal=observation['goal'].cpu().clone())
    history = {k: tensor_sha(getattr(r, k)) for k in
               ('history_states', 'history_actions', 'history_observations')}
    goal_error = 0.
    for key, value in context['initial'].items():
        if key != 'goal':
            assert_tree_equal(initial[key], value, 'prior_initial/' + key)
    prior_goal_error = float((initial['goal'] - context['initial']['goal']).abs().max())
    if prior_goal_error > 1e-5:
        raise ValueError('Recomputed initial goal differs from earlier proposal')
    observation['goal'] = context['initial']['goal'].to(owner.device)
    initial['goal'] = context['initial']['goal'].clone()
    if baseline is not None:
        for key in initial.keys() - {'goal'}:
            assert_tree_equal(initial[key], baseline['initial'][key], 'initial/' + key)
        if history != baseline['history_sha256']:
            raise ValueError('Initial history differs')
        goal_error = float((initial['goal'] - baseline['initial']['goal']).abs().max())
        if goal_error > 1e-5:
            raise ValueError('Recomputed initial goal differs')
        observation['goal'] = baseline['initial']['goal'].to(owner.device)
        initial['goal'] = baseline['initial']['goal'].clone()
    horizon = int((r.last_frame - r.frame).max())
    if not 16 <= horizon <= 839:
        raise ValueError('Unexpected remaining episode budget')
    if baseline is not None and horizon != len(baseline['step_rng']):
        raise ValueError('Remaining episode budgets differ')
    n = owner.env.num_envs
    ids = torch.arange(n, device=owner.device)
    alive = torch.ones(n, dtype=torch.bool, device=owner.device)
    keys = ('reward', 'valid', 'physical_failure', 'timeout', 'clip_end',
            'root_xy_m', 'box_position_m')
    rows = {k: [] for k in keys}
    draws, noises = [], []
    tail_value = torch.zeros(n)
    first_action = None
    last_state = initial['state'].clone()
    for t in range(horizon):
        action = owner.act(observation)
        finite('Remaining-return action', action)
        if first_action is None:
            first_action = action.cpu().clone()
            if float((first_action - prior_action).abs().max()) > 2e-5:
                raise ValueError('First action does not match saved proposal experiment')
        if baseline is not None:
            ck.restore_rng(baseline['step_rng'][t])
        draws.append(ck.rng_state())
        valid = alive.clone()
        if t == 0:
            allocated = torch.cuda.memory_allocated()
            reserved = torch.cuda.memory_reserved()
            # Strict restoration uses temporary copies of large native tensors.
            # Release only this process's unused Torch blocks before Warp lazily
            # instantiates its graph. Model/runtime tensors and RNG are intact.
            torch.cuda.empty_cache()
            print(json.dumps({'branch': label, 'before_first_physics': {
                'torch_allocated_bytes': allocated, 'torch_reserved_before': reserved,
                'torch_reserved_after': torch.cuda.memory_reserved(),
                'device_free_bytes': torch.cuda.mem_get_info()[0]}}), flush=True)
        observation, _, term, timeout, _ = owner.env.step(action)
        last = r.last
        frame = last['frame'] + 1
        clip = initial['clip'].to(owner.device)
        ref = r.registry.gather(clip, frame)
        state = last['next_state']
        root = owner.wm.heads.root_error_features(state[:, :71], ref.robot)
        fields = owner.buffer.fields
        row = {'reward': last['reward'], 'valid': valid,
               'physical_failure': fields['physical_failure'][ids, last['row']],
               'timeout': fields['timeout'][ids, last['row']],
               'clip_end': fields['clip_end'][ids, last['row']],
               'root_xy_m': root[:, :2].norm(dim=-1),
               'box_position_m': (state[:, 71:74] - ref.box.position).norm(dim=-1)}
        finite('Remaining-return reward and state', row['reward'], state)
        for key in keys:
            rows[key].append(row[key].cpu().clone())
        last_state[valid.cpu()] = state[valid].cpu()
        noises.append((last['executed_action'] - action).cpu().clone())
        alive &= ~(term | timeout)
        if t == 15:
            reached = alive.nonzero().squeeze(-1)
            tail_value[reached.cpu()] = (owner.policy_trainer.cfg.gamma ** 16 *
                r.value(state[reached], action[reached], clip[reached], frame[reached],
                        initial['xi'].to(owner.device)[reached])).cpu()
        if (t + 1) % 100 == 0 or t + 1 == horizon:
            print(json.dumps({'branch': label, 'vector_steps': t + 1,
                              'original_episodes_alive': int(alive.sum())}), flush=True)
    if alive.any():
        raise ValueError('Some original episodes did not terminate within their remaining frames')
    assert_restored(owner, saved, policy)
    rows = {k: torch.stack(v) for k, v in rows.items()}
    immediate, tail = discounted_parts(rows['reward'], rows['valid'], owner.policy_trainer.cfg.gamma)
    return {'initial': initial, 'history_sha256': history, 'rows': rows,
            'initial_recomputed_goal_max_difference': goal_error,
            'initial_prior_goal_max_difference': prior_goal_error,
            'step_rng': draws, 'action_noise': torch.stack(noises),
            'first_action': first_action, 'last_original_state': last_state,
            'vectors': {'native_immediate': immediate, 'measured_tail': tail,
                        'measured_total': immediate + tail, 'native_critic_tail': tail_value}}


def summarize(branch, baseline, repeat, predicted):
    frames = baseline['initial']['frame']
    output = {}
    for phase, (lo, hi) in PHASES.items():
        mask = (frames >= lo) & (frames < hi)
        values = {}
        for key, vector in branch['vectors'].items():
            delta = vector - baseline['vectors'][key]
            repeat_delta = repeat['vectors'][key] - baseline['vectors'][key]
            values[key] = {'value': stats(vector[mask]), 'paired_change': stats(delta[mask]),
                          'baseline_repeat_change': stats(repeat_delta[mask])}
        values['imagined_tail_change_from_prior_same_start'] = stats(predicted[mask])
        measured = branch['vectors']['measured_tail'] - baseline['vectors']['measured_tail']
        repeat_error = repeat['vectors']['measured_tail'] - baseline['vectors']['measured_tail']
        resolved = mask & (measured.abs() > 2 * repeat_error.abs() + 1e-6) & (predicted.abs() > 1e-6)
        values['tail_direction'] = {
            'resolved_worlds': int(resolved.sum()),
            'resolved_agreement': float((measured[resolved].sign() == predicted[resolved].sign()).double().mean()) if resolved.any() else None,
            'scope': 'Descriptive comparison to one native repeat, not a statistical confidence bound.'}
        for name, data in [('branch', branch), ('baseline', baseline)]:
            rows = data['rows']; valid = rows['valid'][:, mask]
            values[name + '_original_episodes'] = {
                k: int((rows[k][:, mask] & valid).any(0).sum())
                for k in ('physical_failure', 'timeout', 'clip_end')}
            values[name + '_tracking'] = {k: stats(rows[k][:, mask][valid]) for k in ('root_xy_m', 'box_position_m')}
        output[phase] = {'worlds': int(mask.sum()), 'metrics': values}
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--proposal-directory', type=Path, required=True)
    p.add_argument('--same-start-directory', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    # Bound this diagnostic's Torch allocations while the event capture shares
    # the GPU. Native Warp allocations are separate and recorded in run notes.
    torch.cuda.set_per_process_memory_fraction(.24)
    proposal_path = a.proposal_directory / 'actor_proposal.pt'
    proposal = torch.load(proposal_path, map_location='cpu', weights_only=True)
    context = torch.load(a.proposal_directory / 'native_initial_context.pt', map_location='cpu', weights_only=True)
    prediction_path = a.same_start_directory / 'per_world_components.pt'
    prediction = torch.load(prediction_path, map_location='cpu', weights_only=True)
    start_time = time.time()
    with checkpoint(a.checkpoint) as (saved, source_sha):
        if source_sha != context['source_checkpoint_sha256']:
            raise ValueError('Saved physical source differs from previous diagnostic')
        assert_tree_equal(saved['models']['policy'], proposal['original'], 'saved_original')
        cfg = _restore_config(HOITrainConfig(), saved['config'])
        if cfg.env.num_envs != 4096 or cfg.policy_trainer.horizon != 16:
            raise ValueError('Declared native 4096-world H16 source required')
        cfg = replace(cfg, log_root=a.output, run_name='runtime', resume=None)
        with SolverGuard() as guard:
            owner = HOITrainer(cfg, guard)
            try:
                branches = {}
                for label in ('baseline', 'baseline_repeat', 'full'):
                    policy = proposal['proposed' if label == 'full' else 'original']
                    prior = torch.load(a.proposal_directory / (('full' if label == 'full' else 'baseline') + '_branch.pt'), map_location='cpu', weights_only=True)
                    branch = native(owner, saved, policy, label, context, prior['records'][0]['action'], branches.get('baseline'))
                    for key, value in context['initial'].items():
                        assert_tree_equal(branch['initial'][key], value, 'prior_initial/' + key)
                    branch['first_action_prior_max_difference'] = float((branch['first_action'] - prior['records'][0]['action']).abs().max())
                    if branch['first_action_prior_max_difference'] > 2e-5:
                        raise ValueError('First action does not match saved proposal experiment')
                    torch.save(branch, a.output / (label + '_remaining.pt'))
                    branches[label] = branch
                base = branches['baseline']
                noise_error = {k: float((b['action_noise'] - base['action_noise']).abs().max()) for k, b in branches.items()}
                if max(noise_error.values()) > 2e-6:
                    raise ValueError('Per-step executed action noise did not match')
                ck.restore(owner, saved); assert_restored(owner, saved)
                result = {
                    'source_checkpoint_sha256': source_sha, 'proposal_sha256': sha256(proposal_path),
                    'script_sha256': sha256(Path(__file__)), 'previous_prediction_sha256': sha256(prediction_path),
                    'source_actor_updates': saved['optimizer_steps']['actor'], 'new_optimizer_updates': 0,
                    'physical_environment_transitions': 4096 * sum(len(b['rows']['valid']) for b in branches.values()),
                    'matched_action_noise_max_difference': noise_error,
                    'all_models_optimizers_counters_restored': True,
                    'branches': {k: summarize(b, base, branches['baseline_repeat'],
                        prediction['full' if k == 'full' else 'baseline']['vectors']['imagined_tail'] - prediction['baseline']['vectors']['imagined_tail'])
                        for k, b in branches.items()},
                    'elapsed_seconds': time.time() - start_time, 'guard': guard.evidence(),
                    'scope': 'One existing conditional Actor proposal at saved C1 WM/Critic, no preceding production WM update. Complete remaining original episodes from matched native training states, including failures; no reset rewards, no bootstrap in measured return. Training noise retained, one native baseline repeat. Not a long-training or frame0 success-rate result.',
                    'automatic_promotion': False}
                (a.output / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
            finally:
                owner.close()
    print(json.dumps({'status': 'complete', 'output': str(a.output)}), flush=True)


if __name__ == '__main__':
    main()
