"""Compare the registered discount experiment with the already completed control."""
from pathlib import Path
import hashlib
import importlib.util
import json

HERE = Path(__file__).resolve().parent
PAIR = HERE.parent / 'finite_bound_screen'
HELPER = PAIR / 'assess_results.py'
spec = importlib.util.spec_from_file_location('paired_assessment', HELPER)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def main():
    registered = helper.read(HERE / 'manifest.json')
    control = helper.read(PAIR / 'manifest.json')['stages']['control']
    templates = {'control': control, 'g1': registered['stages']['g1']}
    result = {'queue_status': helper.read(HERE / 'status.json'), 'stages': {},
              'helper_sha256': hashlib.sha256(HELPER.read_bytes()).hexdigest(),
              'scope': 'Reuse completed control. G0 uses different gammas and cannot rank the two policies; '
                       'use fixed physical task/tracking metrics or rescore identical reward sequences. '
                       'One training random stream; repeated evaluation seeds are not independent training seeds. '
                       'No final_test or automatic promotion.'}
    configs = {}
    lines = ['# G1与同期control实测', '', result['scope'], '',
             '| 分支/快照 | 步数 | 任务/Tracking | Root均值/p95 cm | Box均值/p95/末次 cm | 双手召回 |',
             '|---|---:|---|---:|---:|---:|']
    for label, template in templates.items():
        stage = helper.summarize_stage(label, template)
        run = Path(template['run'])
        if (run / 'config.json').exists():
            configs[label] = helper.read(run / 'config.json')
        if (run / 'initialization.json').exists():
            initial = helper.read(run / 'initialization.json')
            stage['initialization'] = {k: initial.get(k) for k in
                ('source_sha256', 'source_iteration', 'source_optimizer_steps', 'source_code_sha256',
                 'target_code_sha256', 'restored', 'new_auxiliary_state', 'policy_discount_change')}
        for e in stage['evaluations']:
            raw = helper.read(Path(e['source']))
            episode = next(x for x in raw['episodes'] if x['start_frame'] == 0)
            e['G0_gamma'] = episode['critic_physical_return_calibration'].get('gamma')
            lines.append(f"| {label}/{e['label']} | {e['steps']} | {e['task_success']}/{e['tracking_gate']} | "
                         f"{100*e['root_mean_m']:.2f}/{100*e['root_p95_m']:.2f} | "
                         f"{100*e['box_mean_m']:.2f}/{100*e['box_p95_m']:.2f}/{100*e['box_final_m']:.2f} | "
                         f"{100*e['bilateral_recall']:.2f}% |")
        result['stages'][label] = stage
    if len(configs) == 2:
        result['config_differences'] = [{**{k:v for k,v in row.items() if k!='bounded'}, 'g1':row['bounded']}
                                      for row in helper.config_differences(configs['control'], configs['g1'])]
    (HERE / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    lines += ['', '提前终止的误差只覆盖已到达帧，不能当作完整任务成功。全部姿态/速度及预算见[comparison.json](comparison.json)。', '']
    (HERE / 'COMPARISON.md').write_text('\n'.join(lines))
    print(json.dumps({label:{'status':s['status'],'logged_updates':s['learning']['logged_policy_updates'],
                             'evaluations':len(s['evaluations'])} for label,s in result['stages'].items()}))


if __name__ == '__main__':
    main()
