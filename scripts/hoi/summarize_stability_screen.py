"""Summarize measured candidates without promoting a model from training loss."""

import argparse
import json
from pathlib import Path

import numpy as np


def complete_jsonl(path):
    if not path.exists():
        return []
    rows=[]
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # A concurrent writer may not have finished its last line.
    return rows


def evaluation_record(report, episode, path, root, *, name=None, origin=None):
    if report.get('scenario_manifest_sha256') or report.get('dataset_role','evaluation')!='evaluation':
        return None
    if report.get('policy_intervention') or report.get('protocol') in {'fixed-start-teacher-blend-v1','fixed-start-action-noise-probe-v1'}:
        return None  # Interventions are not this checkpoint's nominal Actor score.
    if episode['start_frame']!=0 or 'tracking' not in episode:
        return None
    metrics=episode['tracking']
    record={'name':name or path.parent.name,'steps':episode['steps'],
        'terminal':episode['end_reason'],'task_success':episode['task_success'],
        'tracking_gate':metrics['tracking_gate_pass'],
        'root_mean_m':metrics['all']['root_xy_m']['mean'],
        'root_p95_m':metrics['all']['root_xy_m']['p95'],
        'box_mean_m':metrics['all']['box_position_m']['mean'],
        'box_p95_m':metrics['all']['box_position_m']['p95'],
        'box_final_m':metrics['final_box_error_m'],
        'evaluation_seed':report.get('seed'),
        'absolute_actor_updates':report.get('source_actor_updates'),
        'evidence':str(path.relative_to(root))}
    if origin is not None:
        record.update(origin)
        record['additional_actor_updates']=report['source_actor_updates']-origin['initial_actor_updates']
        if record['additional_actor_updates']<0:
            raise ValueError('Evaluation precedes its declared experiment origin')
    return record


def supervised_records(root, output):
    """Read registered campaign trials; omit software checks and training collectors."""
    records=[];runs={}
    for spec_path in sorted(output.glob('*/experiment_spec.json')):
        registered=output/'planned_specs'/(spec_path.parent.name+'.json')
        if not registered.exists():
            continue
        spec=json.loads(spec_path.read_text())
        if spec!=json.loads(registered.read_text()):
            raise ValueError('Executed spec differs from registered spec: '+str(spec_path))
        events=complete_jsonl(spec_path.parent/'events.jsonl')
        starts=[e for e in events if e['event']=='training_started']
        if not starts:
            continue  # Supervisor has not yet initialized its source checkpoint.
        if len(starts)!=1:
            raise ValueError('Ambiguous training origin: '+str(spec_path))
        origin={'mode':spec['mode'],'initial_actor_updates':starts[0]['initial_actor_updates'],
                'experiment_actor_update_offset':starts[0]['experiment_actor_update_offset'],
                'requested_additional_actor_updates':spec['actor_updates']}
        if 'initial_iteration' in starts[0]:
            origin['initial_iteration']=starts[0]['initial_iteration']
        runs[(root/Path(spec['run'])).resolve()]=origin
        paths=list(spec_path.parent.glob('actor_*_seed*/evaluation.json'))
        family=spec_path.parent.name.rsplit('_seed',1)[0]
        paths.extend(output.glob(family+'_u*_eval_seed*/evaluation.json'))
        for path in sorted(paths):
            report=json.loads(path.read_text())
            expected_run=(root/Path(spec['run'])).resolve()
            if report.get('checkpoint') and Path(report['checkpoint']).resolve().parent!=expected_run:
                if path.parent.parent==spec_path.parent:
                    raise ValueError('Supervised evaluation uses a different candidate: '+str(path))
                continue  # Another training seed may share the same family label.
            for episode in report['episodes']:
                record=evaluation_record(report,episode,path,root,
                    name=str(path.parent.relative_to(output)),origin=origin)
                if record is not None:
                    records.append(record)
    return records,runs


def physical_critic_usage(rows,collections):
    """Distinguish newly collected records from caches actually used before a stop."""
    known={row['actor_updates']:row for row in collections}
    if len(known)!=len(collections):raise ValueError('Duplicate physical collection source counter')
    used={}
    for row in rows:
        metrics=row.get('policy') or {};batches=metrics.get('critic_physical_minibatches',0)
        if not batches:continue
        age=metrics['critic_physical_data_age']
        if age<0:raise ValueError('Physical cache comes from a future Actor')
        # Logged counter is after the Actor step; cache age was measured before it.
        source=row['optimizer_steps']['actor']-1-age
        item=used.setdefault(source,{'source_actor_updates':source,'actor_updates_using_cache':0,
                                    'auxiliary_minibatches':0,'maximum_age_updates':0})
        item['actor_updates_using_cache']+=1;item['auxiliary_minibatches']+=batches
        item['maximum_age_updates']=max(item['maximum_age_updates'],age)
    if not collections and not used:return None
    return {'collected_transition_records':sum(r['samples'] for r in collections),
        'local_records_from_sources_used_in_segment':sum(r['samples'] for k,r in known.items() if k in used),
        'local_records_not_yet_used_in_segment':sum(r['samples'] for k,r in known.items() if k not in used),
        'source_usage':[used[k] for k in sorted(used)],
        'used_sources_not_collected_in_this_segment':[k for k in sorted(used) if k not in known],
        'scope':'Counts are collected records, not independent samples or repeated minibatch draws. '
                'Collection occurs after an update; a final cache can be retained for future resume without affecting this segment model.'}


def frozen_start_usage(rows, collections):
    """Count sampled starts separately from unique collected transition records."""
    known = {row['actor_updates']: row for row in collections}
    if len(known) != len(collections):
        raise ValueError('Duplicate frozen-start collection counter')
    used = {}
    for row in rows:
        metrics = row.get('policy') or {}
        draws = metrics.get('frozen_starts/samples', 0)
        if not draws:
            continue
        age = metrics['frozen_starts/source_age']
        if age < 0:
            raise ValueError('Frozen starts come from a future Actor')
        source = row['optimizer_steps']['actor'] - 1 - age
        item = used.setdefault(source, {'source_actor_updates': source,
            'actor_updates_using_cache': 0, 'sampled_start_draws': 0, 'maximum_age_updates': 0})
        item['actor_updates_using_cache'] += 1
        item['sampled_start_draws'] += draws
        item['maximum_age_updates'] = max(item['maximum_age_updates'], age)
    if not collections and not used:
        return None
    return {'collected_transition_records': sum(r['samples'] for r in collections),
        'local_records_from_sources_used_in_segment': sum(r['samples'] for k, r in known.items() if k in used),
        'local_records_not_yet_used_in_segment': sum(r['samples'] for k, r in known.items() if k not in used),
        'sampled_start_draws': sum(r['sampled_start_draws'] for r in used.values()),
        'source_usage': [used[k] for k in sorted(used)],
        'used_sources_not_collected_in_this_segment': [k for k in sorted(used) if k not in known],
        'scope': 'Draws can repeat correlated starts within one trajectory. Shared Actor/Critic imagined batches; '
                 'no extra supervised WM records. Final post-update collection is not already consumed.'}


def summarize(root, output):
    records=[]
    for prefix in ('baseline_eval_', 'b0_', 's1_', 's2_', 'b0f_', 's1f_', 's2f_'):
        for path in sorted(output.glob(prefix+'*/evaluation.json')):
            report=json.loads(path.read_text())
            for episode in report['episodes']:
                record=evaluation_record(report,episode,path,root)
                if record is not None:
                    records.append(record)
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
    supervised,runs=supervised_records(root,output)
    records.extend(supervised)
    training=[]
    paths=set((root/'logs/hoi_stability_20261116').glob('*_seed0_u500/learning.jsonl'))
    paths.update(run/'learning.jsonl' for run in runs)
    for path in sorted(paths):
        all_rows=complete_jsonl(path)
        rows=[item for item in all_rows if item['policy']]
        if not rows:
            continue
        metrics={}
        for key in ('critic_loss','critic_loss_max','target/min','target/max','policy_grad_norm','action_delta_l2/max'):
            values=np.array([r['policy'][key] for r in rows])
            metrics[key]={'min':float(values.min()),'median':float(np.median(values)),
                          'max':float(values.max()),'last':float(values[-1])}
        coverage={}
        for stream in ('wm','policy'):
            available=[r[stream] for r in all_rows if r.get(stream)]
            keys=sorted({k for r in available for k in r if k.startswith('sampled/')})
            coverage[stream]={key:{'mean':float(np.mean([r[key] for r in available if key in r])),
                                  'last_100_mean':float(np.mean([r[key] for r in available[-100:] if key in r])),
                                  'reported_batches':sum(key in r for r in available)} for key in keys}
        config=json.loads((path.parent/'config.json').read_text())
        origin=runs.get(path.parent,{})
        initial_iteration=origin.get('initial_iteration')
        if initial_iteration is None and origin.get('mode')!='resume':
            initialization_path=path.parent/'initialization.json'
            initialization=json.loads(initialization_path.read_text()) if initialization_path.exists() else {}
            initial_iteration=initialization.get('source_iteration') if 'full-state experiment fork' in initialization.get('kind','') else 0
        checkpoints=complete_jsonl(path.parent/'checkpoints.jsonl')
        through=max([all_rows[-1]['iteration'],*[e['iteration'] for e in checkpoints]])
        collections=complete_jsonl(path.parent/'physical_critic.jsonl')
        frozen_collections=complete_jsonl(path.parent/'frozen_starts.jsonl')
        budget={'through_recorded_iteration':through,'initial_iteration':initial_iteration,
                'training_environment_transitions':None if initial_iteration is None else (through-initial_iteration)*config['env']['num_envs'],
                'extra_critic_training_transitions':sum(e['samples'] for e in collections),
                'extra_frozen_start_training_transitions':sum(e['samples'] for e in frozen_collections),
                'scope':'Observed in this segment; excludes inherited Replay and evaluation interactions. Active runs may have newer unlogged environment steps.'}
        training.append({'name':path.parent.name,'recorded_actor_updates':len(rows),
                         'absolute_actor_updates':rows[-1]['optimizer_steps']['actor'],
                         'metrics':metrics,'actual_sampled_coverage':coverage,
                         'physical_critic_usage':physical_critic_usage(all_rows,collections),
                         'frozen_start_usage':frozen_start_usage(all_rows,frozen_collections),
                         **origin,'interaction_budget':budget,'evidence':str(path.relative_to(root))})
    result={'physical_evaluations':records,'training':training,
            'decision':'No automatic promotion. Require complete task, joint tracking and long-run validation.'}
    (output/'measured_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 稳定性实验实测汇总','',
           '状态：短筛进行中；未产生通过长期验收的新最优模型。所有行均为 frame-0 完整起点；提前失败计为失败。',
           '', '重建训练状态的 B0/S1/S2 与完整状态分叉的 B0F/S1F/S2F 分开比较；C1及后续候选同样按initialize/fork分别比较。每条轨迹是一次重复，不能将帧数当作独立样本量。监督器目录中的actor编号为绝对计数，表中另列本段新增更新。',
           '', '| 模型/更新/seed | 本段新增Actor | 步数 | 任务门槛 | Root mean / p95 (cm) | Box mean / p95 / final (cm) |',
           '|---|---:|---:|---|---:|---:|']
    for r in records:
        evidence=Path(r['evidence']).relative_to(output.relative_to(root))
        lines.append(f"| [{r['name']}]({evidence}) | {r.get('additional_actor_updates','见名称')} | {r['steps']} | {'通过' if r['task_success'] else '未通过'} | "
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
