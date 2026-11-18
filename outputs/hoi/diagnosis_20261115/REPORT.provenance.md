**诊断证据来源与可复算边界**

调研日期：2026-11-15。对象：`logs/hoi_refined_full_v3_continue` 和 `/home/han/pyx/SuperMimic-Reproduced/logs/hdmi_robot_only`。遵循deep-research的researcher、verifier、reviewer交叉检查角色；会话没有可执行的`/deepresearch`入口，因此以现有工具完成源文件阅读、在线原文核查与独立审阅。报告沿用项目已有`outputs/hoi/`落盘约定。

本次不改训练代码、参数、模型或参考，不开展训练消融。新增实测使用现有`evaluate_suite.py`和`diagnose_reward_balance.py`。用户关于参考穿透可由真实接触处理的说明已纳入报告：保留当前reference，穿透仅列为待验证候选，非自动要求修改。

| 文件 | 来源及用途 |
|---|---|
| `tb_scalars.json` | EventAccumulator读取两组tb目录全部scalar，保留step/value/wall_time |
| `eval_final/evaluation.json` | 最终18350 checkpoint，start0/350/490冻结物理评估，seed2026，零动作/观测噪声 |
| `eval_final/trajectories.pt` | 完整states/actions/raw force/rewards/value，独立保存全部三个episode，非环形buffer抽样 |
| `physical_start0.csv`等 | 从上述轨迹重建各项奖励、全局rootXY、箱体误差、EEF点距离、手力与真实折扣回报 |
| `drift_decomposition.json` | 同一start0状态的pelvis yaw误差及箱体相对heading位置误差分解；用rotations.py转换 |
| `reward_balance.json` | 现有reward balance脚本校验真实reward与重建reward一致 |
| `sampling_final.json` | 现有inspect_sampling.py从最终checkpoint读取return采样分布，不执行采样 |
| `baseline_sampling.json` | robot-only latest checkpoint（iteration12000）bin_return/bin_memory按相同采样公式计算 |
| `context_audit.json` | 当前refined与robot-only NPZ比较、run自带reset_geometry手箱穿透统计、参考语义点距离 |
| `source_hashes.json` | 主要输入及分析脚本SHA256；最终checkpoint哈希由evaluation.json记录 |
| `summary.json` | TB末20点均值、按阶段真实轨迹摘要、当前资产质量/几何 |
| `analyze_evidence.py` | 重建奖励、导出CSV与三张图；只读原输入，写本目录派生文件 |
| `audit_context.py` | 生成参考比较、几何审计和源文件哈希 |

最终HOI checkpoint SHA256：`3f9e57a50ced3d772b2d5d24ec70dd2ec11dd7c2a7520aee8ada3e67cb71f17c`。
当前refined reference SHA256：`f6ba446c16e71ab3cffb09ec015ca9a224305f6ac82d01f3631d4d5990a5b5d7`。
两份原GUI播放使用同一checkpoint；其末段结果与新seed2026评估不同，报告明确分别标注，未混拼时间线。

评估命令（输出目录已存在时应换新目录，避免覆盖证据）：

```bash
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/hoi/evaluate_suite.py \
  --checkpoint logs/hoi_refined_full_v3_continue/hoi_0018350.pt \
  --output outputs/hoi/diagnosis_20261115/eval_final \
  --starts 0 350 490 --value-calibration
```

CPU分析：

```bash
env -u PYTHONPATH CUDA_VISIBLE_DEVICES='' .venv/bin/python outputs/hoi/diagnosis_20261115/analyze_evidence.py
env -u PYTHONPATH CUDA_VISIBLE_DEVICES='' .venv/bin/python outputs/hoi/diagnosis_20261115/audit_context.py
```

力聚合：原始形状`[T,4,2,2,3]`分别为控制步、物理子步、左右手、每手两个primary body、xyz；`raw.sum(dim=3).mean(dim=1)`得到每手平均世界系受力。项目已定义为hand-on-box。该净力不能还原各接触点的法向、切向、摩擦裕量或力矩，所以没有声称已测量精确滑移率或完整wrench闭合。

box位置/高度始终指对象root原点，不是COM。机器人XY采用pelvis，TB的global root reward使用tracking配置anchor，相关位置误差没有冒充完全相同定义。静态reset穿透不是动态策略穿透。倾斜终止的0.8是重力投影差，不是弧度。

TB `wm/online_nse`在HOI是82维robot+box误差、基线是70维robot误差；不同口径已经在图中注明。`prediction/learned/*`的robot投影虽为70维，但32窗口抽样与online_nse的1024窗口也不同。critic loss只作为诊断，不用其比值证明根因。

每阶段只有一次新增冻结轨迹，另有两份已有GUI回放；未声称统计显著性、训练种子平均成功率或单因素因果。start490是理想参考reset区域评估，跳过此前搬运，不计完整任务成功。未测试腕力矩饱和、逐接触点滑移或WM动作Jacobian；相应内容列为候选和后续实验。

外部来源均为论文原文、作者项目页或官方文档；搜索摘要不作为唯一结论依据：

- [HDMI v3全文](https://arxiv.org/html/2509.16757v3)：§III-B公式1–2、表I/II、§V-A/B。用于确认force项、失去contact与tracking终止、reference imperfection与residual action消融。不据此宣称其结果可直接迁移到本项目。
- [SuperMimic v2 PDF](https://arxiv.org/pdf/2610.28480)：§6明确平地、无terrain/object交互的范围。用于限定robot-only外推。
- [PhysHOI PDF](https://arxiv.org/pdf/2312.04393)：接触图、§3初始化、附录A.2偏离参考提前终止；不把其接触图成功当成本项目应直接照抄乘法奖励的证据。
- [MuJoCo computation](https://mujoco.readthedocs.io/en/stable/computation/index.html)：condim、friction cone、软接触。用于说明接触维度与摩擦机制；未修改物理参数。
- [SHAC作者项目页](https://short-horizon-actor-critic.github.io/)：短horizon、critic与梯度困难。
- [AHAC论文](https://arxiv.org/abs/2405.17784)：刚性接触和一阶控制梯度误差。其对象为可微仿真，不直接证明本学习型WM出现同样问题。

核查过程中还读取DeepMimic摘要，但未用摘要证明RSI/early termination的具体实验结论，正式报告未依赖该项。
