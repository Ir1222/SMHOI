"""Bounded native interventions from a frozen teacher on identical saved worlds.

Each branch restores the entire native workspace, Replay, histories and RNG.
Actions are recomputed at each reached observation; this is an eight-step local
feedback intervention, not a full-episode policy evaluation or a learning run.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import tempfile

import torch

from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.contact_validation import actual_contact
from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard, finite
from supermimic.hoi.training_scene import CALIBRATION


BRANCHES = (('student', 0., False), ('student_repeat', 0., False),
            ('left_025', .25, True), ('all_025', .25, False),
            ('left_100', 1., True), ('all_100', 1., False))


@contextmanager
def checkpoint(path):
    if path.suffix == '.zst':
        metadata = json.loads(path.with_suffix('.archive.json').read_text())
        with tempfile.TemporaryDirectory(prefix='hoi_teacher_probe_') as tmp:
            restored = Path(tmp) / 'state.pt'
            subprocess.run(['zstd', '-q', '-d', str(path), '-o', str(restored)], check=True)
            if sha256(restored) != metadata['sha256']:
                raise ValueError('Archive roundtrip hash differs')
            yield torch.load(restored, map_location='cpu', weights_only=True, mmap=True), metadata['sha256']
    else:
        yield torch.load(path, map_location='cpu', weights_only=True, mmap=True), sha256(path)


def stats(x):
    x = x.detach().double().flatten()
    if not len(x):
        return None
    return dict(mean=float(x.mean()), p95=float(x.quantile(.95)), min=float(x.min()), max=float(x.max()))


@torch.no_grad()
def run_branch(owner, saved, teacher, left, alpha, left_only, calibration, rng=None, reference_initial=None):
    ck.restore(owner, saved)
    observation, _ = owner.env.reset()  # The strict restore sets resume_pending.
    r = owner.recorder
    initial = dict(state=r.state.cpu().clone(), frame=r.frame.cpu().clone(),
                   episode=r.buffer.ep_counter.cpu().clone(), policy=observation['policy'].cpu().clone(),
                   goal=observation['goal'].cpu().clone())
    goal_difference = 0.
    if reference_initial is not None:
        for key in ('state', 'frame', 'episode', 'policy'):
            if not torch.equal(initial[key], reference_initial[key]):
                raise ValueError('Unequal restored initial '+key)
        goal_difference = float((initial['goal']-reference_initial['goal']).abs().max())
        print(json.dumps(dict(initial_goal_max_difference=goal_difference)), flush=True)
        if goal_difference > 1e-5:
            raise ValueError('Initial recomputed goal differs beyond float roundoff')
        # Supply exactly the same first observation at the same physical state.
        # Record the independent recomputation difference instead of claiming it
        # is bitwise reproducible. Later observations follow each native branch.
        observation['goal'] = reference_initial['goal'].to(owner.device)
        initial['goal'] = reference_initial['goal'].clone()
    ids = torch.arange(owner.env.num_envs, device=owner.device)
    alive = torch.ones(owner.env.num_envs, dtype=torch.bool, device=owner.device)
    records, noises, draws, actions = [], [], [], []
    for step in range(8):
        student_action = owner.act(observation)
        teacher_action = teacher(observation['policy'], observation['goal'])
        action = student_action.clone()
        columns = left if left_only else slice(None)
        action[:, columns] += alpha * (teacher_action[:, columns] - student_action[:, columns])
        finite('Teacher intervention actions', action)
        if rng is not None:
            ck.restore_rng(rng[step])
        draws.append(ck.rng_state())
        valid = alive.clone()
        observation, _, term, timeout, _ = owner.env.step(action)
        last = r.last
        noises.append((last['executed_action'] - action).cpu())
        actions.append(action.cpu())
        ref = r.registry.gather(r.clip, last['frame'] + 1)
        state = last['next_state']
        errors = r.wm.heads.root_error_features(state[:, :71], ref.robot)
        contacts = actual_contact(owner.buffer.fields['force_raw_world'][ids, last['row']].cpu().numpy(),
                                  calibration['thresholds_N_LR'], calibration['occupancy_cutoffs_LR'])
        records.append(dict(step=step+1, valid=valid.cpu(), term=term.cpu().clone(), timeout=timeout.cpu().clone(),
                            physical_failure=owner.buffer.fields['physical_failure'][ids, last['row']].cpu(),
                            state=state.cpu().clone(), frame=last['frame'].cpu().clone()+1,
                            root_xy_m=errors[:, :2].norm(dim=-1).cpu(), root_yaw_rad=errors[:, 3].abs().cpu(),
                            box_position_m=(state[:, 71:74]-ref.box.position).norm(dim=-1).cpu(),
                            reward=last['reward'].cpu().clone(), desired=ref.box.contact.cpu(),
                            hands=torch.from_numpy(contacts['hands']),
                            bilateral=torch.from_numpy(contacts['bilateral'])))
        alive &= ~(term | timeout)
    return dict(initial=initial, records=records, action_noise=torch.stack(noises),
                clean_actions=torch.stack(actions), step_rng=draws,
                initial_recomputed_goal_max_difference=goal_difference)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    teacher_saved = torch.load(args.teacher, map_location='cpu', weights_only=True)
    calibration = json.loads(CALIBRATION.read_text())
    args.output.mkdir(exist_ok=False, parents=True)
    with checkpoint(args.checkpoint) as (saved, source_hash):
        if saved['features'] != teacher_saved['features']:
            raise ValueError('Teacher action/observation feature schema differs')
        for key in saved['identity'].keys() - {'native_model'}:
            if saved['identity'][key] != teacher_saved['identity'][key]:
                raise ValueError('Teacher physical/code identity differs: '+key)
        if saved['config']['reward'] != teacher_saved['config']['reward']:
            raise ValueError('Teacher reference reward differs')
        cfg = _restore_config(HOITrainConfig(), saved['config'])
        cfg = replace(cfg, log_root=args.output, run_name='runtime', resume=None)
        with SolverGuard() as guard:
            owner = HOITrainer(cfg, guard)
            try:
                teacher = deepcopy(owner.policy).requires_grad_(False).eval()
                teacher.load_state_dict(teacher_saved['models']['policy'], strict=True)
                for module in (owner.policy, owner.critic, owner.wm):
                    module.eval()
                names = tuple(owner.recorder.io.joint_names)
                left = [i for i, name in enumerate(names) if name.startswith('left_') and
                        any(k in name for k in ('shoulder', 'elbow', 'wrist'))]
                if len(left) != 7:
                    raise ValueError('Expected seven named left-arm joints')
                branches = {}
                for label, alpha, left_only in BRANCHES:
                    branches[label] = run_branch(owner, saved, teacher, left, alpha, left_only, calibration,
                                                 branches['student']['step_rng'] if branches else None,
                                                 branches['student']['initial'] if branches else None)
                    torch.save(branches[label], args.output/(label+'_branch.pt'))
                    print(json.dumps(dict(branch=label, vector_steps=8)), flush=True)
                base = branches['student']
                for other in branches.values():
                    for key, value in base['initial'].items():
                        if not torch.equal(value, other['initial'][key]):
                            raise ValueError('Unequal restored initial '+key)
                noise_error = {name: float((value['action_noise']-base['action_noise']).abs().max())
                               for name, value in branches.items()}
                if max(noise_error.values()) > 2e-6:
                    raise ValueError('Executed action noise did not match across branches')
                initial = base['initial']; frame = initial['frame']
                old = saved['runtime']['last_transition']; ids = torch.arange(len(frame))
                old_contact = actual_contact(saved['runtime']['replay_fields']['force_raw_world'][ids, old['row']].numpy(),
                                             calibration['thresholds_N_LR'], calibration['occupancy_cutoffs_LR'])
                aligned = (old['frame']+1 == frame) & (old['episode'] == initial['episode'])
                carry = (frame >= 260) & (frame <= 541)
                cohorts = dict(all_worlds=torch.ones_like(frame, dtype=torch.bool), carry=carry,
                               carry_initial_left_missing=carry & aligned & ~torch.from_numpy(old_contact['hands'][:, 0]))
                results = []
                for step in (1, 8):
                    common = torch.stack([b['records'][step-1]['valid'] for b in branches.values()]).all(0)
                    groups = {}
                    for cohort, select in cohorts.items():
                        mask = select & common
                        values = {}
                        for name, b in branches.items():
                            row = b['records'][step-1]
                            values[name] = dict(common_worlds=int(mask.sum()),
                                physical_failures_so_far=int((select & torch.stack([r['physical_failure'] & r['valid'] for r in b['records'][:step]]).any(0)).sum()),
                                timeouts_so_far=int((select & torch.stack([r['timeout'] & r['valid'] for r in b['records'][:step]]).any(0)).sum()),
                                metrics={key: stats(row[key][mask]) for key in ('root_xy_m','root_yaw_rad','box_position_m','reward')},
                                left_contact_fraction=float(row['hands'][mask, 0].double().mean()) if mask.any() else None,
                                bilateral_fraction=float(row['bilateral'][mask].double().mean()) if mask.any() else None,
                                contact_disagreements_vs_base=int((row['bilateral'][mask] != base['records'][step-1]['bilateral'][mask]).sum()),
                                paired_change_vs_base={key: stats((row[key]-base['records'][step-1][key])[mask])
                                                       for key in ('root_xy_m','box_position_m','reward')})
                        groups[cohort] = dict(initial_worlds=int(select.sum()), excluded_after_any_branch_reset=int((select & ~common).sum()), branches=values)
                    results.append(dict(step=step, cohorts=groups))
                for name, model in [('policy',owner.policy),('critic',owner.critic),('wm',owner.wm)]:
                    for key, value in model.state_dict().items():
                        if not torch.equal(value.cpu(), saved['models'][name][key]):
                            raise ValueError('Student model mutated')
                for key, value in teacher.state_dict().items():
                    if not torch.equal(value.cpu(), teacher_saved['models']['policy'][key]):
                        raise ValueError('Teacher mutated')
                if owner.learning_safety.steps != saved['optimizer_steps']:
                    raise ValueError('Unexpected optimization')
                report = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=source_hash,
                    teacher=str(args.teacher), teacher_sha256=sha256(args.teacher), script_sha256=sha256(Path(__file__)),
                    source_actor_updates=saved['optimizer_steps']['actor'], optimizer_updates=0,
                    physical_vector_steps=8*len(branches), physical_environment_transitions=8*len(branches)*len(frame),
                    initial_state_history_goals_bitwise_equal=True, action_noise_max_error=noise_error,
                    initial_goal_shared_from_first_branch=True,
                    initial_recomputed_goal_max_difference={name:b['initial_recomputed_goal_max_difference'] for name,b in branches.items()},
                    left_arm_joints=[names[i] for i in left], action_difference_at_initial={
                        name:stats((b['clean_actions'][0]-base['clean_actions'][0]).norm(dim=-1)) for name,b in branches.items()},
                    results=results, scope='Training-state, eight-step feedback interventions. No fitting or full-episode success claim. '
                    'Common before-reset worlds for paired metrics; all initial-world physical failures reported separately. '
                    'Carry cohort initial frames260..541; prior-contact subset requires matching saved episode/frame. '
                    'Repeated baseline quantifies native nondeterminism; preserved training noise, assets and solver.',
                    guard=guard.evidence())
                (args.output/'teacher_actions.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
                print(json.dumps(dict(status='complete',physical_environment_transitions=report['physical_environment_transitions'],optimizer_updates=0)),flush=True)
            finally:
                owner.close()


if __name__ == '__main__':
    main()
