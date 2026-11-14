"""Frozen WM action-response diagnostic against matched native physical branches.

Restores the complete same checkpoint before each branch. The two baseline
branches estimate native repeat variation. A third branch adds a fixed signed
0.05 clean-action perturbation to arm joints, with matching action-noise RNG.
No optimizer update or training-source/config change is performed. All worlds
are retained until a branch crosses a reset boundary; contact subsets are only
reported additionally. This is a finite intervention, not a Jacobian proof.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from supermimic.hoi import training_checkpoint as ck
from supermimic.hoi.contact_validation import actual_contact
from supermimic.hoi.play import _restore_config
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.training_safety import SolverGuard, finite
from supermimic.hoi.training_scene import CALIBRATION


def summary(x):
    x = x.detach().float().flatten().cpu()
    if not len(x):
        return {'count': 0}
    return {'count': len(x), 'mean': float(x.mean()), 'median': float(x.median()),
            'p90': float(x.quantile(.9)), 'max': float(x.max())}


@torch.no_grad()
def branch(trainer, saved, perturbation, calibration, rng_schedule=None):
    ck.restore(trainer, saved)
    obs, _ = trainer.env.reset()  # resume_pending returns saved observations without physical reset.
    trainer.wm.eval()
    trainer.policy.eval()
    r = trainer.recorder
    initial = r.state.clone()
    context = r.xi.clone()
    frames = r.frame.clone()
    action = trainer.act(obs) + perturbation
    predicted = initial.clone()
    alive = torch.ones(trainer.env.num_envs, dtype=torch.bool, device=trainer.device)
    contact_seen = torch.zeros_like(alive)
    records, executed, draws = [], [], []
    for step in range(1, 9):
        # Different terminal worlds can consume different sampler random draws.
        # Match every physical step's input RNG to baseline, not just the first.
        if rng_schedule is not None:
            ck.restore_rng(rng_schedule[step-1])
        draws.append(ck.rng_state())
        valid = alive.clone()
        _, _, term, timeout, _ = trainer.env.step(action)
        last = r.last
        actual = last['next_state'].clone()
        executed_action = last['executed_action'].clone()
        predicted = trainer.wm.predict(predicted, executed_action, context)
        finite('action-response prediction', predicted)
        ids = torch.arange(trainer.env.num_envs, device=trainer.device)
        forces = trainer.buffer.fields['force_raw_world'][ids, last['row']].cpu().numpy()
        contacts = actual_contact(forces, calibration['thresholds_N_LR'], calibration['occupancy_cutoffs_LR'])
        contact_seen |= valid & torch.from_numpy(contacts['any']).to(trainer.device)
        executed.append(executed_action.cpu())
        if step in (1, 8):
            records.append({'step': step, 'actual_box': actual[:, 71:74].cpu(),
                            'predicted_box': predicted[:, 71:74].cpu(),
                            'valid': valid.cpu(), 'contact_seen': contact_seen.cpu(),
                            'actual_state': actual.cpu(), 'predicted_state': predicted.cpu()})
        alive &= ~(term | timeout)
    return {'initial_state': initial.cpu(), 'initial_frame': frames.cpu(),
            'clean_action': action.cpu(), 'executed_actions': torch.stack(executed),
            'records': records, 'step_rng_states': draws}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg = _restore_config(HOITrainConfig(), saved['config'])
    cfg = replace(cfg, log_root=args.output.parent, run_name=args.output.name, resume=args.checkpoint)
    calibration = json.loads(CALIBRATION.read_text())
    with SolverGuard() as guard:
        trainer = HOITrainer(cfg, guard)
        try:
            steps_before = dict(trainer.learning_safety.steps)
            names = tuple(trainer.recorder.io.joint_names)
            arms = [i for i, name in enumerate(names) if any(k in name for k in ('shoulder', 'elbow', 'wrist'))]
            assert len(arms) == 14, names
            generator = torch.Generator(device='cpu').manual_seed(2026)
            direction = torch.zeros(cfg.env.num_envs, 29)
            direction[:, arms] = torch.randint(0, 2, (cfg.env.num_envs, len(arms)), generator=generator).float()*2-1
            delta = direction.to(trainer.device)*.05
            branches = [branch(trainer, saved, torch.zeros_like(delta), calibration)]
            draws = branches[0]['step_rng_states']
            branches.append(branch(trainer, saved, torch.zeros_like(delta), calibration, draws))
            branches.append(branch(trainer, saved, delta, calibration, draws))
            for other in branches[1:]:
                assert torch.equal(branches[0]['initial_state'], other['initial_state'])
                assert torch.equal(branches[0]['initial_frame'], other['initial_frame'])
            repeat_action_error = float((branches[1]['executed_actions']-branches[0]['executed_actions']).abs().max())
            expected_delta = delta.cpu()[None]
            perturbation_error = float((branches[2]['executed_actions']-branches[0]['executed_actions']-expected_delta).abs().max())
            # Independently expose the checks instead of claiming same-noise branches if they differ.
            matched_execution = repeat_action_error <= 2e-6 and perturbation_error <= 2e-6
            results = []
            for base, repeat, perturbed in zip(*(b['records'] for b in branches)):
                valid = base['valid'] & repeat['valid'] & perturbed['valid']
                contact = base['contact_seen'] | perturbed['contact_seen']
                actual_delta = perturbed['actual_box']-base['actual_box']
                predicted_delta = perturbed['predicted_box']-base['predicted_box']
                repeat_delta = repeat['actual_box']-base['actual_box']
                actual_norm = actual_delta.norm(dim=-1)
                predicted_norm = predicted_delta.norm(dim=-1)
                repeat_norm = repeat_delta.norm(dim=-1)
                error = (predicted_delta-actual_delta).norm(dim=-1)
                # Fixed descriptive signal cut: >0.1mm and >3x same-state repeat variation.
                signal = (actual_norm > .0001) & (actual_norm > 3*repeat_norm)
                cosine = (actual_delta*predicted_delta).sum(-1)/(actual_norm*predicted_norm).clamp_min(1e-12)
                groups = {}
                for name, select in [('all_valid', valid), ('actual_contact', valid & contact),
                                     ('no_actual_contact', valid & ~contact), ('resolved_response', valid & signal),
                                     ('contact_resolved_response', valid & contact & signal)]:
                    groups[name] = {
                        'worlds': int(select.sum()),
                        'actual_delta_m': summary(actual_norm[select]),
                        'predicted_delta_m': summary(predicted_norm[select]),
                        'repeat_noise_m': summary(repeat_norm[select]),
                        'response_prediction_error_m': summary(error[select]),
                        'zero_response_baseline_error_m': summary(actual_norm[select]),
                        'cosine_mean': float(cosine[select].mean()) if select.any() else None,
                    }
                controls = {}
                for name, columns, unit in [('all_robot_joints', list(range(7, 36)), 'rad'),
                                            ('arm_joints', [7+i for i in arms], 'rad'),
                                            ('robot_root_position', [0, 1, 2], 'm')]:
                    actual = (perturbed['actual_state']-base['actual_state'])[:, columns][valid]
                    prediction = (perturbed['predicted_state']-base['predicted_state'])[:, columns][valid]
                    repeated = (repeat['actual_state']-base['actual_state'])[:, columns][valid]
                    norm = actual.norm(dim=-1)
                    predicted_size = prediction.norm(dim=-1)
                    controls[name] = {
                        'unit': unit, 'worlds': int(valid.sum()),
                        'actual_response': summary(norm), 'predicted_response': summary(predicted_size),
                        'response_error': summary((prediction-actual).norm(dim=-1)),
                        'zero_response_baseline_error': summary(norm),
                        'repeat_noise': summary(repeated.norm(dim=-1)),
                        'cosine_mean': float(((actual*prediction).sum(-1)/(norm*predicted_size).clamp_min(1e-12)).mean()),
                    }
                results.append({'step': base['step'], 'excluded_after_reset': int((~valid).sum()),
                                'groups': groups, 'robot_positive_controls': controls})
            assert trainer.learning_safety.steps == steps_before
            result = {
                'checkpoint': str(args.checkpoint), 'checkpoint_sha256': sha256(args.checkpoint),
                'source_actor_updates': saved['optimizer_steps']['actor'],
                'script_sha256': sha256(Path(__file__)), 'optimizer_updates': 0,
                'physical_vector_steps': 24, 'envs': cfg.env.num_envs,
                'arm_joints': [names[i] for i in arms], 'clean_action_delta_abs': .05, 'perturbation_seed': 2026,
                'initial_state_bitwise_equal': True, 'per_step_input_rng_matched': True,
                'executed_delta_matches_intended': matched_execution,
                'repeat_executed_action_max_abs_error': repeat_action_error,
                'perturbed_executed_action_max_abs_delta_error': perturbation_error,
                'signal_definition': 'actual Box delta >0.0001m and >3*repeat delta; descriptive subset, not pass criterion',
                'results': results,
                'scope': 'Same checkpoint states, repeated open-loop initial Actor command for8steps. '
                         'Finite arm-action intervention with native noise; no parameter fitting. '
                         'Prediction sensitivity is not carrying success or a linear Jacobian guarantee.',
                'guard': guard.evidence(),
            }
            torch.save(branches, args.output/'action_branches.pt')
            (args.output/'action_response.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            print(json.dumps({k:v for k,v in result.items() if k!='guard'}, allow_nan=False))
        finally:
            trainer.close()


if __name__ == '__main__':
    main()
