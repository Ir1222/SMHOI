"""Fixed-start physical evaluation and frozen WM errors; never fits on evaluation data."""

import argparse
import json
from pathlib import Path

import torch

from supermimic.hoi.play import PlayConfig, load_play_source, validate_play_identity
from supermimic.hoi.reference import sha256
from supermimic.hoi.training import HOITrainer
from supermimic.hoi.training_safety import SolverGuard, finite
from supermimic.hoi.training_scene import CALIBRATION


@torch.no_grad()
def prediction_errors(trainer, episodes):
    result = []
    for episode in episodes:
        data = episode['transitions']
        if len(data) < 8:
            result.append({'start_frame': episode['start_frame'], 'windows': 0})
            continue
        states = torch.stack([r['state'] for r in data]).to(trainer.device)
        targets = torch.stack([r['next_state'] for r in data]).to(trainer.device)
        actions = torch.stack([r['executed_action'] for r in data]).to(trainer.device)
        contexts = torch.stack([r['xi'] for r in data]).to(trainer.device)
        starts = torch.arange(len(data) - 7, device=trainer.device)
        learned = prior = states[starts]
        errors = {}
        moving = (targets[starts + 7, 71:74] - states[starts, 71:74]).norm(dim=-1) > .005
        for k in range(8):
            learned = trainer.wm.predict(learned, actions[starts + k], contexts[starts])
            prior = trainer.wm.spec.integrate(prior, torch.zeros(len(starts), 82, device=trainer.device))
            if k not in (0, 7):
                continue
            target = targets[starts + k]
            for label, prediction in (('learned', learned), ('prior', prior)):
                physical = trainer.wm.spec.error_vector(prediction, target)
                position = (prediction[:, 71:74] - target[:, 71:74]).norm(dim=-1)
                prefix = f'{label}/{k + 1}step/'
                errors[prefix + 'robot_mse'] = float(physical[:, :70].square().mean())
                errors[prefix + 'box_position_m'] = float(position.mean())
                errors[prefix + 'box_velocity_m_s'] = float((prediction[:, 78:81] - target[:, 78:81]).norm(dim=-1).mean())
                if moving.any():
                    errors[prefix + 'moving_box_position_m'] = float(position[moving].mean())
        finite('held-out prediction', errors)
        result.append({'start_frame': episode['start_frame'], 'windows': len(starts),
                       'moving_windows': int(moving.sum()), 'errors': errors})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--starts', type=int, nargs='+', default=[0, 200, 350, 430, 490, 650, 800])
    p.add_argument('--fixed-data', type=Path)
    args = p.parse_args()
    if len(set(args.starts)) != len(args.starts) or any(s < 0 or s >= 839 for s in args.starts):
        p.error('Unique fixed reference starts in 0..838 required')
    train, saved = load_play_source(PlayConfig(args.checkpoint, args.output))
    train.seed = 2026
    from supermimic.hoi.contact_validation import actual_contact, confusion

    calibration = json.loads(CALIBRATION.read_text())
    episodes, summaries = [], []
    with SolverGuard() as guard:
        trainer = HOITrainer(train, guard)
        try:
            validate_play_identity(saved, trainer.identity)
            for name in ('wm', 'policy', 'critic'):
                getattr(trainer, name).load_state_dict(saved['models'][name], strict=True)
                getattr(trainer, name).eval()
            for start in args.starts:
                train.reset_frames = (start,)
                rows, rewards, errors = [], [], []
                reason = 'step_limit'
                with torch.no_grad():
                    obs, _ = trainer.env.reset()
                    for _ in range(839 - start):
                        state = trainer.recorder.state[0].clone()
                        xi = trainer.recorder.xi[0].clone()
                        action = trainer.act(obs)
                        obs, reward, term, timeout, _ = trainer.env.step(action)
                        last = trainer.recorder.last
                        row = int(last['row'][0])
                        actual_frame = int(last['frame'][0]) + 1
                        reference = trainer.recorder.registry.gather(torch.zeros(1, dtype=torch.long, device=train.device),
                                                                    torch.tensor([actual_frame], device=train.device))
                        next_state = last['next_state'][0]
                        fields = trainer.buffer.fields
                        rows.append({k: v.detach().cpu().clone() for k, v in {
                            'state': state, 'next_state': next_state,
                            'executed_action': last['executed_action'][0], 'xi': xi,
                            'force_raw_world': fields['force_raw_world'][0, row],
                            'desired_contact': reference.box.contact[0],
                        }.items()})
                        rewards.append(float(reward[0]))
                        errors.append(float((next_state[71:74] - reference.box.position[0]).norm()))
                        if term[0] or timeout[0]:
                            reason = '+'.join(k for k in ('robot_failure', 'object_failure', 'clip_end', 'timeout')
                                              if bool(fields[k][0, row]))
                            break
                episodes.append({'start_frame': start, 'transitions': rows})
                measured = actual_contact(
                    torch.stack([r['force_raw_world'] for r in rows]).numpy(),
                    calibration['thresholds_N_LR'], calibration['occupancy_cutoffs_LR']
                )
                desired = torch.stack([r['desired_contact'] for r in rows]).numpy().astype(bool)
                terminal = rows[-1]['next_state']
                summaries.append({'start_frame': start, 'scope': 'full_task' if start == 0 else 'regional_diagnostic',
                                  'steps': len(rows), 'available_steps': 839 - start,
                                  'survival_fraction': len(rows)/(839-start), 'end_reason': reason,
                                  'reward_sum': sum(rewards), 'reward_mean': sum(rewards)/max(1,len(rewards)),
                                  'box_position_error_mean_m': sum(errors)/max(1,len(errors)),
                                  'box_position_error_max_m': max(errors, default=0),
                                  'contact_any': confusion(desired, measured['any']),
                                  'contact_bilateral': confusion(desired, measured['bilateral']),
                                  'contact_fraction_LR': measured['hands'].mean(axis=0).tolist(),
                                  'peak_net_hand_force_N': float(measured['magnitude_N'].max()),
                                  'final_box_position_m': terminal[71:74].tolist(),
                                  'final_box_speed_m_s': float(terminal[78:81].norm()),
                                  'task_success': None})
            payload = {'protocol': 'fixed-start-v1', 'reference_sha256': trainer.identity['reference_sha256'],
                       'source_checkpoint_sha256': sha256(args.checkpoint), 'episodes': episodes}
            torch.save(payload, args.output/'trajectories.pt')
            result = {'protocol': 'fixed-start-v1', 'checkpoint': str(args.checkpoint),
                      'evaluation_script_sha256': sha256(Path(__file__)),
                      'checkpoint_sha256': payload['source_checkpoint_sha256'],
                      'source_actor_updates': saved['optimizer_steps']['actor'], 'episodes': summaries,
                      'prediction_own_new_trajectories': prediction_errors(trainer, episodes),
                      'optimizer_updates_during_evaluation': dict(trainer.learning_safety.steps),
                      'guard': guard.evidence(), 'task_success': None}
            if args.fixed_data:
                fixed = torch.load(args.fixed_data, map_location='cpu', weights_only=True)
                if fixed['reference_sha256'] != trainer.identity['reference_sha256']:
                    raise ValueError('Fixed evaluation reference differs')
                result['fixed_data_sha256'] = sha256(args.fixed_data)
                result['prediction_fixed_trajectories'] = prediction_errors(trainer, fixed['episodes'])
            assert not any(trainer.learning_safety.steps.values())
            (args.output/'evaluation.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            print(json.dumps({k:v for k,v in result.items() if k!='guard'}, allow_nan=False), flush=True)
        finally:
            trainer.close()


if __name__ == '__main__':
    main()
