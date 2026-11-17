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



def value_calibration(rewards, predictions, gamma, end_reason):
    """Measured returns to physical failure/clip end; never a training TD target."""
    terminal_parts=set(end_reason.split('+'))
    absorbing_reasons={'robot_failure','object_failure','clip_end'}
    if not terminal_parts or not terminal_parts <= absorbing_reasons:
        return {'available': False, 'reason': 'Episode boundary is not an observed absorbing terminal'}
    returns, total = [], 0.0
    for reward in reversed(rewards):
        total = reward+gamma*total
        returns.append(total)
    returns.reverse()
    independent = sum(gamma**step*reward for step, reward in enumerate(rewards))
    assert abs(returns[0]-independent) < 1e-9
    expected = torch.tensor(returns, dtype=torch.float64)
    predicted = torch.tensor(predictions, dtype=torch.float64)
    assert predicted.shape == expected.shape
    error = predicted-expected
    return {'available': True, 'gamma': gamma, 'states': len(returns),
            'initial_value': predictions[0], 'initial_measured_discounted_return': returns[0],
            'mean_signed_error': float(error.mean()), 'mean_absolute_error': float(error.abs().mean()),
            'rmse': float(error.square().mean().sqrt()), 'max_absolute_error': float(error.abs().max()),
            'meaning': 'Frozen Critic versus one noise-free physical Actor episode to failure or clip end. '
                       'Correlated states, repeated validation data; calibration diagnostic, not gradient validation or task success.'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--starts', type=int, nargs='+', default=[0, 200, 350, 430, 490, 650, 800])
    p.add_argument('--seed', type=int, default=2026, help='Evaluation seed; use 0 to match default GUI playback')
    p.add_argument('--fixed-data', type=Path)
    p.add_argument('--value-calibration', action='store_true', help='Additionally compare frozen values to measured physical returns')
    p.add_argument('--tracking-metrics', action='store_true', help='Full physical tracking and predeclared task gates')
    p.add_argument('--dataset-role', choices=('evaluation','critic_training','model_training'), default='evaluation')
    p.add_argument('--scenario-file', type=Path)
    p.add_argument('--scenario-split', choices=('validation','final_test'), default='validation')
    p.add_argument('--scenario-ids', nargs='+')
    p.add_argument('--audit-scenarios-only', action='store_true')
    p.add_argument('--teacher-checkpoint', type=Path, help='Explicit evaluation-only action intervention')
    p.add_argument('--teacher-fraction', type=float, default=.25)
    p.add_argument('--teacher-joints', choices=('all','left_arm'), default='all')
    p.add_argument('--diagnostic-action-noise-std', type=float, help='Isolated noise diagnostic; excluded from nominal selection')
    args = p.parse_args()
    from evaluation_noise_probe import validate_noise_probe, configure_noise_probe
    try:
        validate_noise_probe(args)
    except ValueError as error:
        p.error(str(error))
    if args.teacher_checkpoint and (args.dataset_role != 'evaluation' or not 0 < args.teacher_fraction <= 1):
        p.error('Teacher blends require evaluation data and fraction in (0,1]')
    if len(set(args.starts)) != len(args.starts) or any(s < 0 or s >= 839 for s in args.starts):
        p.error('Unique fixed reference starts in 0..838 required')
    scenarios = [None]
    if args.scenario_file:
        if args.starts != [0] or args.dataset_role != 'evaluation':
            p.error('Perturbation scenarios are isolated evaluation data and require --starts 0')
        from evaluation_initial_states import load_scenarios, qualify, apply_perturbation
        scenarios = load_scenarios(args.scenario_file,args.scenario_split,args.scenario_ids)
    elif args.scenario_ids or args.audit_scenarios_only:
        p.error('Scenario options require --scenario-file')
    train, saved = load_play_source(PlayConfig(args.checkpoint, args.output))
    train.seed = args.seed
    noise_intervention = configure_noise_probe(train,saved,args.diagnostic_action_noise_std)
    from evaluation_weight_probe import checkpoint_intervention
    weight_intervention = checkpoint_intervention(saved,args)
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
            intervention = weight_intervention or noise_intervention
            if intervention:
                (args.output/'policy_intervention.json').write_text(json.dumps(intervention,indent=2)+'\n')
            if args.teacher_checkpoint:
                from teacher_policy_probe import install_teacher_blend
                intervention = install_teacher_blend(trainer,args.teacher_checkpoint,args.teacher_fraction,args.teacher_joints)
                (args.output/'policy_intervention.json').write_text(json.dumps(intervention,indent=2)+'\n')
            scenario_audits = [] if not args.scenario_file else [qualify(trainer,s) for s in scenarios]
            if args.scenario_file:
                (args.output/'scenario_audit.json').write_text(json.dumps(scenario_audits,indent=2)+'\n')
                if args.audit_scenarios_only:
                    print(json.dumps({'scenarios':len(scenario_audits),
                        'qualified':sum(a['qualified_relative_to_baseline'] for a in scenario_audits),
                        'optimizer_steps':dict(trainer.learning_safety.steps),'physical_control_steps':0}),flush=True)
                    return
                if not all(a['qualified_relative_to_baseline'] for a in scenario_audits):
                    raise ValueError('Unqualified perturbation; inspect scenario_audit.json, do not silently omit failures')
            for start, scenario in ((start,scenario) for scenario in scenarios for start in args.starts):
                train.reset_frames = (start,)
                rows, rewards, errors, values = [], [], [], []
                reason = 'step_limit'
                with torch.no_grad():
                    obs, _ = trainer.env.reset()
                    if scenario is not None:
                        obs = apply_perturbation(trainer,scenario)
                    for _ in range(839 - start):
                        state = trainer.recorder.state[0].clone()
                        xi = trainer.recorder.xi[0].clone()
                        previous_action = trainer.recorder.previous_action[0].clone()
                        if args.value_calibration:
                            recorder = trainer.recorder
                            values.append(float(recorder.value(recorder.state, recorder.previous_action,
                                                                recorder.clip, recorder.frame, recorder.xi)[0]))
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
                            'previous_clean_action': previous_action, 'reward': reward[0],
                            'executed_action': last['executed_action'][0], 'xi': xi,
                            'force_raw_world': fields['force_raw_world'][0, row],
                            'desired_contact': reference.box.contact[0],
                        }.items()})
                        if noise_intervention:
                            rows[-1]['clean_action']=action[0].detach().cpu().clone()
                        rewards.append(float(reward[0]))
                        errors.append(float((next_state[71:74] - reference.box.position[0]).norm()))
                        if term[0] or timeout[0]:
                            reason = '+'.join(k for k in ('robot_failure', 'object_failure', 'clip_end', 'timeout')
                                              if bool(fields[k][0, row]))
                            break
                episodes.append({'start_frame': start, 'transitions': rows})
                if scenario is not None:
                    episodes[-1]['scenario'] = scenario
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
                if scenario is not None:
                    summaries[-1]['scenario'] = scenario
                if args.value_calibration:
                    summaries[-1]['critic_physical_return_calibration'] = value_calibration(
                        rewards, values, train.policy_trainer.gamma, reason)
                    for row, value in zip(rows, values):
                        row['critic_value_start'] = torch.tensor(value)
                if args.tracking_metrics:
                    from tracking_metrics import tracking_metrics
                    metrics = tracking_metrics(trainer, episodes[-1], summaries[-1])
                    summaries[-1]['tracking'] = metrics
                    summaries[-1]['task_success'] = metrics['task_success']
            payload = {'protocol': 'fixed-start-v1', 'reference_sha256': trainer.identity['reference_sha256'],
                       'dataset_role': args.dataset_role,
                       'source_checkpoint_sha256': sha256(args.checkpoint), 'episodes': episodes}
            if intervention:
                payload.update(protocol=intervention.get('protocol','fixed-start-teacher-blend-v1'),policy_intervention=intervention)
            if args.scenario_file:
                payload.update(scenario_manifest_sha256=sha256(args.scenario_file),scenario_split=args.scenario_split)
            torch.save(payload, args.output/'trajectories.pt')
            result = {'protocol': 'fixed-start-v1', 'checkpoint': str(args.checkpoint), 'seed': args.seed,
                      'dataset_role': args.dataset_role,
                      'collection_policy': {'action_noise_std':train.env.action_noise_std,'obs_noise':train.env.obs_noise},
                      'evaluation_script_sha256': sha256(Path(__file__)),
                      'checkpoint_sha256': payload['source_checkpoint_sha256'],
                      'source_actor_updates': saved['optimizer_steps']['actor'], 'episodes': summaries,
                      'prediction_own_new_trajectories': prediction_errors(trainer, episodes),
                      'optimizer_updates_during_evaluation': dict(trainer.learning_safety.steps),
                      'guard': guard.evidence(), 'task_success': None}
            if intervention:
                result.update(protocol=payload['protocol'],policy_intervention=intervention)
            if noise_intervention:
                noise=torch.stack([r['executed_action']-r['clean_action'] for e in episodes for r in e['transitions']]).double()
                result['measured_action_noise']={'samples':noise.numel(),'mean':float(noise.mean()),
                    'std':float(noise.std(unbiased=False)),'rms':float(noise.square().mean().sqrt()),
                    'maximum_absolute':float(noise.abs().max())}
            if args.tracking_metrics:
                full = [e for e in summaries if e['scope'] == 'full_task']
                result['task_success'] = full[0]['task_success'] if len(full) == 1 else None
                result['tracking_protocol'] = 'tracking-v1-20261116'
                result['tracking_metrics_sha256'] = sha256(Path(__file__).with_name('tracking_metrics.py'))
            if args.scenario_file:
                result['scenario_manifest_sha256'] = sha256(args.scenario_file)
                result['scenario_split'] = args.scenario_split
                result['scenario_audits'] = scenario_audits
                result['scenario_task_success_count'] = sum(e['task_success'] is True for e in summaries)
                result['scenario_count'] = len(summaries)
            if args.fixed_data:
                fixed = torch.load(args.fixed_data, map_location='cpu', weights_only=True)
                if fixed['reference_sha256'] != trainer.identity['reference_sha256']:
                    raise ValueError('Fixed evaluation reference differs')
                result['fixed_data_sha256'] = sha256(args.fixed_data)
                result['prediction_fixed_trajectories'] = prediction_errors(trainer, fixed['episodes'])
            assert not any(trainer.learning_safety.steps.values())
            if noise_intervention:
                for name in ('wm','policy','critic'):
                    for key,value in getattr(trainer,name).state_dict().items():
                        if not torch.equal(value.cpu(),saved['models'][name][key]):
                            raise ValueError('Noise diagnostic modified model tensors')
                result['model_state_unchanged']=True
            (args.output/'evaluation.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            print(json.dumps({k:v for k,v in result.items() if k!='guard'}, allow_nan=False), flush=True)
        finally:
            trainer.close()


if __name__ == '__main__':
    main()
