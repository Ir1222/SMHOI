"""Freeze native counterfactual branches, then compare WMs on identical responses.

The frozen states/actions/physical outcomes are validation data, never fitted.
No environment step or optimizer update occurs in evaluate mode. The native
same-state repeat sets the fixed response-resolution mask for every candidate.
"""

import argparse
import json
from pathlib import Path

import torch
from validate_action_response import summary

from supermimic.hoi.reference import sha256


def freeze(args):
    report = json.loads(args.response.read_text())
    checkpoint = Path(report['checkpoint'])
    assert report['checkpoint_sha256'] == sha256(checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    path = args.response.parent/'action_branches.pt'
    branches = torch.load(path, map_location='cpu', weights_only=True)
    recorder = saved['runtime']['recorder']
    assert len(branches) == 3
    for branch in branches:
        assert torch.equal(branch['initial_state'], recorder['state'])
        assert torch.equal(branch['initial_frame'], recorder['frame'])
        assert branch['executed_actions'].shape == (8, len(recorder['state']), 29)
        assert [x['step'] for x in branch['records']] == [1, 8]
    payload = {
        'schema': 'fixed-action-response-v1', 'identity': saved['identity'],
        'source_checkpoint_sha256': report['checkpoint_sha256'],
        'source_response_sha256': sha256(args.response),
        'source_branches_sha256': sha256(path), 'source_response': str(args.response),
        'context': recorder['xi'], 'branches': branches,
        'scope': 'Native action interventions from one saved checkpoint; repeatedly used validation set, never training data.',
    }
    assert not torch.cuda.is_initialized()
    with args.output.open('xb') as stream:
        torch.save(payload, stream)
    print(json.dumps({'data': str(args.output), 'sha256': sha256(args.output),
                      'worlds': len(recorder['state']), 'physical_steps': 0, 'optimizer_updates': 0}))


def score(branches, predicted):
    results = []
    for index in range(2):
        base, repeated, altered = [b['records'][index] for b in branches]
        valid = base['valid'] & repeated['valid'] & altered['valid']
        contact = base['contact_seen'] | altered['contact_seen']
        actual = altered['actual_box']-base['actual_box']
        estimate = predicted[2][index][:, 71:74]-predicted[0][index][:, 71:74]
        noise = (repeated['actual_box']-base['actual_box']).norm(dim=-1)
        size, predicted_size = actual.norm(dim=-1), estimate.norm(dim=-1)
        error = (estimate-actual).norm(dim=-1)
        cosine = (actual*estimate).sum(-1)/(size*predicted_size).clamp_min(1e-12)
        signal = (size > .0001) & (size > 3*noise)
        groups = {}
        for name, mask in [('all_valid', valid), ('actual_contact', valid & contact),
                           ('no_actual_contact', valid & ~contact), ('resolved_response', valid & signal),
                           ('contact_resolved_response', valid & contact & signal)]:
            groups[name] = {'worlds': int(mask.sum()), 'actual_delta_m': summary(size[mask]),
                            'predicted_delta_m': summary(predicted_size[mask]),
                            'repeat_noise_m': summary(noise[mask]),
                            'response_prediction_error_m': summary(error[mask]),
                            'zero_response_baseline_error_m': summary(size[mask]),
                            'cosine_mean': float(cosine[mask].mean()) if mask.any() else None}
        controls = {}
        for name, cols, unit in [('all_robot_joints', slice(7, 36), 'rad'),
                                 ('robot_root_position', slice(0, 3), 'm')]:
            truth = (altered['actual_state']-base['actual_state'])[valid, cols]
            estimate = (predicted[2][index]-predicted[0][index])[valid, cols]
            size = truth.norm(dim=-1)
            controls[name] = {'unit': unit, 'actual_response': summary(size),
                              'response_error': summary((estimate-truth).norm(dim=-1)),
                              'cosine_mean': float(((truth*estimate).sum(-1)/(size*estimate.norm(dim=-1)).clamp_min(1e-12)).mean()) if len(truth) else None}
        results.append({'step': base['step'], 'excluded_after_reset': int((~valid).sum()),
                        'groups': groups, 'robot_positive_controls': controls})
    return results


def validate_compatible_source(data,saved,trainer):
    """WM-only comparison across policy/code versions, retaining physical checks."""
    response=Path(data['source_response'])
    if sha256(response)!=data['source_response_sha256']:raise ValueError('Source response report changed')
    report=json.loads(response.read_text());source_path=Path(report['checkpoint'])
    if sha256(source_path)!=data['source_checkpoint_sha256'] or report['checkpoint_sha256']!=data['source_checkpoint_sha256']:
        raise ValueError('Source native checkpoint differs')
    source=torch.load(source_path,map_location='cpu',weights_only=True,mmap=True)
    if source['identity']!=data['identity']:raise ValueError('Source physical data identity differs')
    for key in trainer.identity.keys()-{'code_sha256','policy_schema','native_model'}:
        if source['identity'].get(key)!=trainer.identity[key]:raise ValueError('Changed physical data identity: '+key)
    for key in ('compiled_arrays_sha256','options'):
        if source['identity']['native_model'][key]!=trainer.identity['native_model'][key]:
            raise ValueError('Changed native physical model: '+key)
    if source['config']['world_model']!=saved['config']['world_model']:
        raise ValueError('Changed physical WM configuration')
    for key,value in trainer.wm.named_buffers():
        if not torch.equal(value.cpu(),source['models']['wm'][key]):raise ValueError('Changed WM fixed buffer: '+key)
    return {'mode':'explicit compatible WM-only physical source',
            'excluded_identity_keys':['code_sha256','policy_schema'],
            'native_model_checks':['compiled_arrays_sha256','options'],
            'native_model_scope':'One evaluation world; physical arrays and options must match the source.',
            'source_checkpoint_sha256':data['source_checkpoint_sha256'],
            'physical_identities_native_arrays_options_wm_config_and_buffers_checked':True}


def evaluate(args):
    from supermimic.hoi.play import PlayConfig, load_play_source, validate_play_identity
    from supermimic.hoi.training import HOITrainer
    from supermimic.hoi.training_safety import SolverGuard, finite

    data = torch.load(args.data, map_location='cpu', weights_only=True)
    assert data['schema'] == 'fixed-action-response-v1'
    cfg, saved = load_play_source(PlayConfig(args.checkpoint, args.output))
    with SolverGuard() as guard:
        trainer = HOITrainer(cfg, guard)
        try:
            validate_play_identity(saved, trainer.identity)
            if args.compatible_physical_source:
                compatibility=validate_compatible_source(data,saved,trainer)
            else:
                validate_play_identity({'identity': data['identity']}, trainer.identity)
                compatibility={'mode':'original strict identity'}
            trainer.wm.load_state_dict(saved['models']['wm'], strict=True)
            trainer.wm.eval()
            context = data['context'].to(trainer.device)
            predictions = []
            with torch.no_grad():
                for branch in data['branches']:
                    state = branch['initial_state'].to(trainer.device)
                    values = []
                    for step, action in enumerate(branch['executed_actions'], 1):
                        state = trainer.wm.predict(state, action.to(trainer.device), context)
                        finite('fixed action-response prediction', state)
                        if step in (1, 8):
                            values.append(state.cpu())
                    predictions.append(values)
            checkpoint_hash = sha256(args.checkpoint)
            baseline_error = None
            if checkpoint_hash == data['source_checkpoint_sha256']:
                baseline_error = 0.0
                for branch, values in zip(data['branches'], predictions):
                    for record, value in zip(branch['records'], values):
                        baseline_error = max(baseline_error, float((value-record['predicted_state']).abs().max()))
                        torch.testing.assert_close(value, record['predicted_state'], atol=2e-6, rtol=2e-6)
            assert not any(trainer.learning_safety.steps.values())
            result = {
                'schema': data['schema'], 'checkpoint': str(args.checkpoint), 'checkpoint_sha256': checkpoint_hash,
                'source_actor_updates': saved['optimizer_steps']['actor'], 'fixed_data_sha256': sha256(args.data),
                'script_sha256': sha256(Path(__file__)),
                'summary_helper_sha256': sha256(Path(__file__).with_name('validate_action_response.py')),
                'physical_steps': 0, 'optimizer_updates': dict(trainer.learning_safety.steps),
                'same_model_reproduction_max_state_error': baseline_error,
                'source_compatibility':compatibility,
                'results': score(data['branches'], predictions),
                'meaning': 'All candidate WMs see identical native states/executed actions/responses and identical contact/resolution masks. '
                           'Additional fixed validation diagnostic, no fitting or task-success inference.',
                'guard': guard.evidence(),
            }
            if args.phase_breakdown:
                frames=data['branches'][0]['initial_frame'];result['phases']={}
                for name,(lo,hi) in {'approach':(0,260),'carry':(260,490),'place':(490,550),
                                    'release':(550,620),'return':(620,840)}.items():
                    mask=(frames>=lo)&(frames<hi)
                    scoped=[{'records':[{key:(value[mask] if isinstance(value,torch.Tensor) else value)
                        for key,value in record.items()} for record in branch['records']]} for branch in data['branches']]
                    phase_predictions=[[value[mask] for value in branch] for branch in predictions]
                    result['phases'][name]={'initial_worlds':int(mask.sum()),'results':score(scoped,phase_predictions)}
            torch.save(predictions, args.output/'predicted.pt')
            (args.output/'fixed_response.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            print(json.dumps({k:v for k,v in result.items() if k!='guard'}, allow_nan=False))
        finally:
            trainer.close()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--response', type=Path, required=True)
    f.add_argument('--output', type=Path, required=True)
    e = sub.add_parser('evaluate')
    e.add_argument('--checkpoint', type=Path, required=True)
    e.add_argument('--data', type=Path, required=True)
    e.add_argument('--output', type=Path, required=True)
    e.add_argument('--compatible-physical-source',action='store_true',
                   help='Explicit WM-only cross-version comparison; verify native physics and WM contract')
    e.add_argument('--phase-breakdown',action='store_true')
    args = parser.parse_args()
    (freeze if args.mode == 'freeze' else evaluate)(args)


if __name__ == '__main__':
    main()
