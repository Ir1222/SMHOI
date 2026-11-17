"""Summarize the registered pair without inferring success from missing evidence.

Run from the repository root. Read-only toward all experiment artifacts; writes
comparison.json and COMPARISON.md beside this file. No final-test evaluation.
"""
from pathlib import Path
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_differences(a, b, prefix=''):
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for key in sorted(a.keys() | b.keys()):
            name = prefix + '.' + key if prefix else key
            if key not in a or key not in b:
                result.append({'field': name, 'control': a.get(key), 'bounded': b.get(key)})
            else:
                result.extend(config_differences(a[key], b[key], name))
        return result
    return [] if a == b else [{'field': prefix, 'control': a, 'bounded': b}]


def summarize_stage(label, template):
    destination = Path(template['output'])
    run = Path(template['run'])
    summary_path = destination / 'summary.json'
    result = {'status': 'pending', 'evaluations': [], 'learning': {}}
    if summary_path.exists():
        result.update(summary=read(summary_path), status=read(summary_path)['status'])
    for path in sorted(destination.glob('*/evaluation.json')):
        evaluation = read(path)
        for episode in evaluation['episodes']:
            if episode['start_frame'] != 0:
                continue
            tracking = episode['tracking']; all_errors = tracking['all']
            calibration = episode['critic_physical_return_calibration']
            result['evaluations'].append({
                'label': path.parent.name,
                'source': str(path), 'sha256': digest(path),
                'actor_updates': evaluation['source_actor_updates'],
                'seed': evaluation['seed'], 'dataset_role': evaluation['dataset_role'],
                'steps': episode['steps'], 'end_reason': episode['end_reason'],
                'task_success': episode['task_success'],
                'tracking_gate': tracking['tracking_gate_pass'],
                'root_mean_m': all_errors['root_xy_m']['mean'],
                'root_p95_m': all_errors['root_xy_m']['p95'],
                'box_mean_m': all_errors['box_position_m']['mean'],
                'box_p95_m': all_errors['box_position_m']['p95'],
                'box_final_m': tracking['final_box_error_m'],
                'bilateral_recall': episode['contact_bilateral']['recall'],
                'all_errors': all_errors, 'motion_quality': tracking.get('motion_quality'),
                'placement': tracking['placement'],
                'G0': calibration.get('initial_measured_discounted_return'),
                'value_bias': calibration.get('mean_signed_error'),
            })
    learning_path = run / 'learning.jsonl'
    rows = []
    if learning_path.exists():
        for line in learning_path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # A live writer may not have completed the last line.
            if row.get('policy'):
                rows.append(row)
    result['learning']['logged_policy_updates'] = len(rows)
    if rows:
        if not summary_path.exists():
            result['status'] = 'started_awaiting_terminal_summary'
        result['learning']['last_optimizer_steps'] = rows[-1]['optimizer_steps']
        metrics = ['critic_raw_mse_max', 'target/min', 'target/max', 'value/min', 'value/max',
                   'policy_grad_norm', 'critic_grad_norm_max']
        metrics += sorted({k for row in rows for k in row['policy'] if 'value_bound/' in k})
        for key in dict.fromkeys(metrics):
            values = [row['policy'][key] for row in rows if key in row['policy']]
            finite = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
            result['learning'][key] = {
                'count': len(values), 'finite_count': len(finite),
                'min': min(finite) if finite else None, 'max': max(finite) if finite else None,
                'last': values[-1] if values else None,
            }
    return result


def main():
    manifest = read(HERE / 'manifest.json')
    results = {label: summarize_stage(label, spec) for label, spec in manifest['stages'].items()}
    result = {
        'manifest_sha256': digest(HERE / 'manifest.json'),
        'queue_status': read(HERE / 'status.json'), 'stages': results,
        'scope': 'One paired training continuation; rollout seeds are not independent training seeds. '
                 'No automatic promotion. Compare real task and all tracking metrics, including failures. '
                 'Historical C1 is a reference, not a simultaneous control. No final_test used.',
    }
    recovery_path = result['queue_status'].get('recovery_status')
    if recovery_path and Path(recovery_path).exists():
        result['recovery_queue_status'] = read(Path(recovery_path))
    configs = {label: Path(spec['run']) / 'config.json' for label, spec in manifest['stages'].items()}
    if all(path.exists() for path in configs.values()):
        result['resolved_config_differences'] = config_differences(read(configs['control']), read(configs['bounded']))
    (HERE / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    lines = ['# V4训练配对实测汇总', '',
             '本表按实际已生成文件汇总；pending不是完成，loss降低不是策略修复。'
             '每支一个训练随机流，seed0/1/2是冻结模型的重复rollout。原best不自动替换。', '',
             '| 分支/快照 | 实际Actor | 步数 | 任务/Tracking | Root均值/p95 cm | Box均值/p95/最终 cm | 双手召回 |',
             '|---|---:|---:|---|---:|---:|---:|']
    for label, stage in results.items():
        for e in stage['evaluations']:
            lines.append(f"| {label}/{e['label']} | {e['actor_updates']} | {e['steps']} | "
                         f"{e['task_success']}/{e['tracking_gate']} | "
                         f"{e['root_mean_m']*100:.2f}/{e['root_p95_m']*100:.2f} | "
                         f"{e['box_mean_m']*100:.2f}/{e['box_p95_m']*100:.2f}/{e['box_final_m']*100:.2f} | "
                         f"{e['bilateral_recall']*100:.2f}% |")
    lines += ['', '## 执行状态', '']
    lines += [f"- {label}: {stage['status']}；已记录{stage['learning']['logged_policy_updates']}次policy更新。" for label, stage in results.items()]
    lines += ['', '全部姿态、速度、接触、放置及原始loss/价值上界统计保留于[comparison.json](comparison.json)。',
              '最终结论须结合真实预算和相对同期control的结果人工评估；短筛不能证明长训稳定。', '']
    (HERE / 'COMPARISON.md').write_text('\n'.join(lines))
    print(json.dumps({label: {'status': stage['status'], 'evaluations': len(stage['evaluations'])} for label, stage in results.items()}))


if __name__ == '__main__':
    main()
