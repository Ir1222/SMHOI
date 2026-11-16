"""Summarize measured candidates without promoting a model from training loss."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(root, output):
    records=[]
    for prefix in ('baseline_eval_', 'b0_', 's1_', 's2_', 'b0f_', 's1f_', 's2f_'):
        for path in sorted(output.glob(prefix+'*/evaluation.json')):
            report=json.loads(path.read_text())
            if report.get('scenario_manifest_sha256') or report.get('dataset_role','evaluation')!='evaluation':
                continue  # Perturbed initial states and training data are separate populations.
            for episode in report['episodes']:
                if episode['start_frame']!=0 or 'tracking' not in episode:
                    continue
                metrics=episode['tracking']
                records.append({'name':path.parent.name,'steps':episode['steps'],
                    'terminal':episode['end_reason'],'task_success':episode['task_success'],
                    'tracking_gate':metrics['tracking_gate_pass'],
                    'root_mean_m':metrics['all']['root_xy_m']['mean'],
                    'root_p95_m':metrics['all']['root_xy_m']['p95'],
                    'box_mean_m':metrics['all']['box_position_m']['mean'],
                    'box_p95_m':metrics['all']['box_position_m']['p95'],
                    'box_final_m':metrics['final_box_error_m'],
                    'evidence':str(path.relative_to(root))})
    # Original saved trajectories scored under the same fixed protocol.
    for path in sorted(output.glob('baseline_score_*/tracking.json')):
        scored=json.loads(path.read_text())
        metrics=next(e for e in scored['episodes'] if e['start_frame']==0)
        original=json.loads((root/scored['evaluation']).read_text())
        episode=next(e for e in original['episodes'] if e['start_frame']==0)
        records.append({'name':path.parent.name,'steps':episode['steps'],'terminal':episode['end_reason'],
            'task_success':metrics['task_success'],'tracking_gate':metrics['tracking_gate_pass'],
            'root_mean_m':metrics['all']['root_xy_m']['mean'],'root_p95_m':metrics['all']['root_xy_m']['p95'],
            'box_mean_m':metrics['all']['box_position_m']['mean'],'box_p95_m':metrics['all']['box_position_m']['p95'],
            'box_final_m':metrics['final_box_error_m'],'evidence':str(path.relative_to(root))})
    training=[]
    for path in sorted((root/'logs/hoi_stability_20261116').glob('*_seed0_u500/learning.jsonl')):
        rows=[]
        for line in path.read_text().splitlines():
            try:
                item=json.loads(line)
            except json.JSONDecodeError:  # Concurrent writer may have an incomplete last line.
                continue
            if item['policy']:
                rows.append(item)
        if not rows:
            continue
        metrics={}
        for key in ('critic_loss','critic_loss_max','target/min','target/max','policy_grad_norm','action_delta_l2/max'):
            values=np.array([r['policy'][key] for r in rows])
            metrics[key]={'min':float(values.min()),'median':float(np.median(values)),
                          'max':float(values.max()),'last':float(values[-1])}
        training.append({'name':path.parent.name,'recorded_actor_updates':len(rows),
                         'absolute_actor_updates':rows[-1]['optimizer_steps']['actor'],
                         'metrics':metrics,'evidence':str(path.relative_to(root))})
    result={'physical_evaluations':records,'training':training,
            'decision':'No automatic promotion. Require complete task, joint tracking and long-run validation.'}
    (output/'measured_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 稳定性实验实测汇总','',
           '状态：短筛进行中；未产生通过长期验收的新最优模型。所有行均为 frame-0 完整起点；提前失败计为失败。',
           '', '重建训练状态的 B0/S1/S2 与完整状态分叉的 B0F/S1F/S2F 分开比较；每条轨迹是一次重复，不能将帧数当作独立样本量。',
           '', '| 模型/更新/seed | 步数 | 任务门槛 | Root mean / p95 (cm) | Box mean / p95 / final (cm) |',
           '|---|---:|---|---:|---:|']
    for r in records:
        evidence=Path(r['evidence']).relative_to(output.relative_to(root))
        lines.append(f"| [{r['name']}]({evidence}) | {r['steps']} | {'通过' if r['task_success'] else '未通过'} | "
                     f"{100*r['root_mean_m']:.2f} / {100*r['root_p95_m']:.2f} | "
                     f"{100*r['box_mean_m']:.2f} / {100*r['box_p95_m']:.2f} / {100*r['box_final_m']:.2f} |")
    lines+=['','![短筛训练损失与实际跟踪](figures/short_screen.png)','','## 解读边界','',
            '- 原5000虽然是优秀相对基线，但已测三次搬运最大误差均略超过预先固定的30cm过程门槛，且Root/Box tracking未达到计划目标；最终稳定放置单列保留。',
            '- B0/S1在没有非有限异常和百万级Critic尖峰的情况下，也发生了明显物理退化。因此消除尖峰并不等于解决策略退化；初始化扰动、完整任务覆盖、价值梯度和模型误差需要继续分开检验。',
            '- 不同策略各自轨迹上的Critic RMSE或WM误差同时受状态分布影响；不能跨策略直接把更低的误差归为模型变好。',
            '- 旧Critic也不是物理真值：它对已经改善的S2/250仍偏好旧Actor。交叉排序仅是局部诊断，不能据此认定所有新价值反馈都错误。',
            '- 单个扰动样本只用于确认评估链路，不计入名义表，也不足以估计总体泛化成功率。',
            '', '额外的身体/关节/Box姿态速度非退化门槛见 `docs/hoi/tracking_nonregression_20261117.json`；已有tracking-v1分数不因此重写。', '', '完整逐指标数据见 [measured_summary.json](measured_summary.json)。']
    (output/'MEASURED_RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'evaluations':len(records),'training_runs':len(training)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,default=Path('outputs/hoi/stability_20261116'))
    args=parser.parse_args(); root=Path(__file__).resolve().parents[2]
    summarize(root,args.output.resolve())
