# Anchor 长训退化与 Critic 尖峰诊断

分析日期：2026-11-16。对象：`hoi_refined_anchor_v2_6h_continuous`，对照 `hoi_refined_anchor_v1` 及 `hoi_refined_anchor_v1_continue`。

## 结论

连续训练已经复现严重的想象动作惩罚与极端负 TD target，因此 **resume 不是该异常的必要条件**。两次训练使用相同训练源码、初始化权重和学习参数；v2 增加了时间预算，没有修复此前暴露的异常路径。

需要区分两个问题：

1. **Critic 尖峰的直接来源**：少数想象分支产生极大动作变化惩罚，TD target 出现异常负尾部；Critic 对这些 imagined samples 做无存活权重的 MSE 拟合。Actor 的累计 survival 权重可以掩盖相同分支，所以 Actor 平均回报和梯度仍可能正常。
2. **长期完整 rollout 退化**：训练优化的是随机参考起点上的短想象及自举价值。冻结对照显示 Actor 梯度由 Critic 末端价值主导，新旧 Critic 对新旧 Actor 的排序发生反转；后期训练的物理分布大量覆盖局部片段，指标改善不能保证 frame-0 整段任务保持。学习率在这些迭代仍接近初始值，策略继续发生实质变化。

日志、源码与冻结对照支持以上机制，但 **没有保存 13844 的原始想象 batch 或紧邻该步的模型**，无法指认最先异常的世界、参考帧和想象时间步，也不能证明单个 Critic 尖峰就是此后所有退化的唯一原因。

## 执行范围与证据

读取全部逐更新日志、TensorBoard scalar、物理 tracking 日志及 checkpoint 的 Replay/采样器/优化器状态；另对 5000、10000、15000、19600 四个模型进行 seed=0、frame=0 和 frame=490 的冻结物理评估。进行同批 Replay 的目标/梯度分解、组件交换及重复抽样。

全部新评估与诊断的优化器更新为 0。训练源码、奖励、超参数和原始 checkpoint 未修改。单条固定起点评估用于诊断，不能给出成功率；GPU 物理轨迹与既有 GUI 播放不必逐帧相同。

- [完整逐更新与窗口统计](log_analysis.json)
- [Checkpoint 采样与 Replay 统计](checkpoint_statistics.json)
- [新物理评估汇总](evaluation_summary.json)
- [冻结目标、梯度与组件交换](frozen_comparison.json)
- [独立抽样排序复核](ranking_repeats.json)
- [输入与输出指纹](provenance.json)

## 异常发生在哪一步

| Run / iteration | Critic loss（记录值） | 最低 TD target | 动作变化惩罚均值 | Actor 梯度范数（裁剪前） |
|---|---:|---:|---:|---:|
| v2 / 8942 | 144.285 | -53006.1 | -1.37955 | 0.12631 |
| v2 / 13834 | 2727.90 | -8560.66 | -0.19135 | 0.14259 |
| v2 / 13844 | 8593825 | -1428859.125 | -31.82438 | 0.13134 |
| v2 / 15832 | 3.4842 | -101641.14 | -2.41277 | 0.13345 |
| v1_continue / 11807 | 5354.43 | -34864.0 | -1.02794 | 0.08762 |
| v1_continue / 11832 | 511.803 | -72735896 | -1647.03 | 0.11846 |
| v1_continue / 11837 | 9.9362e13 | -775118016 | -13856.62 | 9.9487e13 |

v2 的最大逐次尖峰是 **13844**，TensorBoard 将其汇总到 **13850**，该日志点约 **429828.66**。v2 在 11750–12200 的已记录 Critic loss 均值约 0.70–1.51，没有对应的百万级尖峰。v1_continue 在 11857 由 `Nonfinite Critic gradient norm` 自动中止，最后完整 learning 记录为 11854。

v2 全程 Actor 裁剪前范数最大 0.86447，未触发 norm=1 的 Actor 范数裁剪；v1_continue 则确有极端 Actor 梯度。不能将两者都描述为“Actor 梯度爆炸后崩溃”。v2 在 13847 的 Critic loss 已回到 1.2355，这只说明新的被记录 minibatch 数值正常。

![逐更新异常和目标曲线](figures/update_timeline.png)

## Critic 尖峰的具体传播路径

Actor 动作输出为线性层。想象闭环反复使用预测状态生成动作、再将动作输入世界模型。预测状态一旦离开训练覆盖范围，动作与下一步预测可相互放大。当前动作变化项为：

```text
r_action_rate = -0.002 × sum((a_t - a_(t-1))²)
```

这项无有限下界。在 v2/13844，其 batch 均值已经达到 -31.824，正奖励单步总上限只有 0.18；因此负异常无法解释为一般跟踪误差。TD(lambda) 递推把负奖励与价值估计合并，得到极端负 target，随后 MSE 平方放大误差。

Actor 和 Critic 的有效性处理不同：

- Actor 目标对第 t 步奖励乘累计 survival `c_t=Π(1-dhat)`。
- 想象 rollout 的 `context.valid` 由参考剩余长度、timeout 等边界决定；预测终止概率增大不会自动把后续 imagined rows 移出该 mask。
- Critic 的训练样本筛选使用 `ro.valid`，MSE 没有同样的累计 survival 权重。TD 中虽有下一步的 `(1-dhat)`，它不等于给每个 post-termination 样本的 loss 乘累计 survival。

因此，一个 survival 已接近零、但还在继续被计算的想象分支，可以几乎不影响 Actor 加权回报，却继续给 Critic 提供极端目标。

v2/13844 同时记录了 survival_H 均值 0.999581、加权短回报 1.96246、Actor 范数 0.13134，以及最低 target -1428859；这与上述路径一致。4096 条分支的平均 survival 接近 1，不能排除其中个别失控分支。先前失败诊断还用构造例验证了这条实现路径，见 [既有诊断](../failure_diagnosis_20261116/followup_analysis.json)；构造例不是该真实异常 batch 的重放。

Critic 梯度范数裁剪能限制更新尺度，但不会把错误 target 变正确，也不会恢复策略原来的行为。v1 的非有限范数可能来自实际非有限梯度，也可能来自有限 FP32 梯度在求范数时溢出；原失败梯度未保存，不能区分。v2 异常较轻、数值仍有限，所以继续运行。

实现位置：[rollout.py](../../../src/supermimic/imagination/rollout.py)、[objective.py](../../../src/supermimic/imagination/objective.py)、[policy_trainer.py](../../../src/supermimic/imagination/policy_trainer.py)、[rewards.py](../../../src/supermimic/envs/mdp/rewards.py)。

## 为什么 Critic loss 回落不能说明恢复

`policy_trainer.py` 在 5 epochs × 4 minibatches 中不断覆盖 `last=closs.detach()`，最后只记录 `float(last)`。这既不是整批 loss，也不是 20 次更新的平均或最大 loss。日志每 50 iterations 再平均约 20 次这样的记录值。

v2/15832 的最低 target 为 -101641，但最终记录 loss 只有 3.4842；v1/11832 的最低 target 为 -72735896，最终记录 loss 为 511.8。其他 minibatch 是否含极端样本、它们的 loss 和梯度峰值，没有完整保存。因此“曲线快速回到 1 附近”不能证明所有 Critic 样本恢复。

另外，Critic loss 衡量的是对模型生成的 TD 目标的拟合，不是对真实完整任务回报的校准。目标和输入分布都持续变化，低拟合误差可以与错误价值估计并存。

## Critic 确实主导 Actor，且偏好发生变化

Actor 使用 H=16、dt=0.02，只显式展开 0.32 秒：

```text
J = mean[ Σ gamma^t × survival_t × r_(t+1)
          + gamma^H × survival_H × V(s_H) ]
```

从 10000 checkpoint 的 Replay 固定抽取同一批起点，四个模型目标中的末端估值占比为 83.6%–84.8%。另取同一批 256 起点作原始 BPTT 梯度分解：

| Checkpoint | 即时奖励梯度 L2 | Critic bootstrap 梯度 L2 | 总梯度与 bootstrap 梯度 cosine |
|---|---:|---:|---:|
| 5000 | 0.6300 | 3.8942 | 0.9886 |
| 10000 | 0.3878 | 1.4961 | 0.9658 |
| 15000 | 0.8718 | 5.7669 | 0.9887 |
| 19600 | 0.6654 | 4.0781 | 0.9874 |

这些是裁剪和 Adam 之前的梯度，不是实际参数位移；Critic 占主导在早期也存在，不能单凭比例解释晚期退化。

进一步固定同一批 1024 起点和 **10000 的 WM**，只交换 Actor 与 Critic：

| Actor | 短期折扣奖励 | 用 10000 Critic 的 J | 用 19600 Critic 的 J |
|---|---:|---:|---:|
| 10000 | 1.71821 | 10.94829 | 9.05187 |
| 19600 | 1.54540 | 9.51988 | 10.18330 |

旧 Critic 更偏好旧 Actor，新 Critic 更偏好晚期 Actor，而晚期 Actor 的即时奖励更低。改用 19600 的 WM 仍得到相同排序：旧 Critic 下旧/新 Actor 的 J 为 10.90587/9.62405，新 Critic 下为 9.08068/10.25463。

另用三个独立采样 seed、每批 1024 个相同起点重复检查。在两种固定 WM 下，六组比较全部出现相同排序：旧 Critic 对旧 Actor 的 J 优势为 1.288–1.497；新 Critic 对晚期 Actor 的 J 优势为 1.083–1.284；旧 Actor 的短期奖励始终高出 0.169–0.186。这里变化的是 Replay 抽样 seed，没有重新训练。

![不同 Critic 对新旧 Actor 的评分排序](figures/critic_ranking.png)

这直接证明了价值函数能够改变本次优化目标对策略的排序；结合实际 rollout 退化，支持价值反馈偏差是重要机制。它不是“从训练中移除某个尖峰后重训”的因果消融，尚不能量化全部退化中各因素的贡献。

## 采样为什么掩盖完整任务问题

Return sampler 的难度权重使用 `softmax(-25 × bin_return / 18)`。`bin_return` 是到片段终点的折扣回报，天然依赖剩余长度；末尾即使表现正确，可累计回报也较少。当前实现没有按剩余长度或可达回报上界归一化这项难度。

直接从 checkpoint 读取并按实际公式重建下一次重置概率：

| Checkpoint | 800–839 帧所在末尾 bin 的重置概率 | Replay 中 620–839 帧占比 |
|---|---:|---:|
| 5000 | 52.66% | 47.69% |
| 10000 | 52.19% | 47.82% |
| 15000 | 51.99% | 47.56% |
| 19600 | 51.19% | 48.12% |

其余单个 bin 多为约 3%。这里的“uniform 50%”是按 bin 均匀混合，不保证均匀的完整任务覆盖。所有 checkpoint 都存在这种偏置，它不是 12000 步新发生的采样切换。

训练日志实际 reached states 中，frame 0–259 只占约 9%；620–839 约占 48%。在 19600 Replay 中，放置段样本只有约 51.2% 来自 frame260 之前重置的 episode，约 0.224% 来自恰好 frame0 重置的 episode。中途从参考状态直接开始的局部表现，与完整搬运累积误差下的表现不同。

Replay 每环境仅保留 256 行，约 5.12 秒控制数据；随机 reset 的完整 episode 平均约 213–219 步。训练不是反复检查一个固定的 839 步整段任务，更不是在固定验证集上优化。后期状态分布也会随 Actor 改变，即使大阶段占比基本稳定。

## 新物理评估确认了哪种退化

统一 seed=0，使用原物理场景、无动作噪声、冻结权重和 Critic，结果如下。每个 checkpoint 每个起点各一条轨迹。

| Checkpoint | 起点 | 步数 / 可用步数 | 结束原因 | Box 平均误差 | Root XY 平均误差 |
|---|---:|---:|---|---:|---:|
| 5000 | 0 | 839/839 | clip_end | 8.94 cm | 22.82 cm |
| 10000 | 0 | 839/839 | clip_end | 9.42 cm | 40.03 cm |
| 15000 | 0 | 794/839 | robot_failure | 6.55 cm | 39.23 cm |
| 19600 | 0 | 454/839 | robot_failure | 61.21 cm | 50.48 cm |
| 19600 | 490 | 349/349 | clip_end | 5.62 cm | 20.09 cm |

15000 本次放箱较准，但后续机器人失稳；既有 GUI 记录中也出现过掉箱。19600 从 frame0 开始的本次评估，参考接触开启期间双手同时接触召回为 0，箱子在搬运阶段没有被正确带走。与此同时，从 frame490 参考放置姿态开始，19600 仍能完成局部放置，末尾 Box 误差约 6.21 cm。

Root XY 在起步阶段的平均误差，10000 为 0.115 m，15000 为 0.451 m，19600 为 0.363 m；晚期退化不只是放置瞬间发生。10000 的返回阶段也已有明显全局路径偏差。因此不能把所有指标概括为“10000 前完全收敛、之后突然全部损坏”。

![统一评估的逐帧物理误差与价值偏差](figures/physical_evaluation.png)

## 为什么看起来收敛，完整 rollout 却变差

1. **显示范围与最后 minibatch 采样**：数百万级尖峰会压扁普通尺度曲线，平滑又会掩盖少量异常；最后一个 minibatch 的 loss 更无法代表全体样本。
2. **自举目标与真实奖励不同**：4000–5000 到 18600–19600 窗口，训练 J 均值 11.456→12.383，看似上升；但加权短回报 1.868→1.673，Robot 正奖励 0.07229→0.06258，真实训练归一化 episode return 0.7018→0.5864。不是所有曲线都在改善。
3. **平均 tracking 与局部 reset**：18000–19000 的训练 Box 平均误差只有约 8.68 cm，但该状态分布不要求箱子都是从最初平台一路搬过来的；这与 19600 的 frame0 失败不矛盾。
4. **WM 评估范围有限**：世界模型主要拟合真实 Replay 的 8 步已记录执行动作，策略却在预测状态上重新生成动作并闭环展开 16 步。v2/13844 的 WM 8-step 加权均方误差仍约 0.00879，不能据此排除少数 closed-loop imagined branches 失控。`prediction.jsonl` 还只抽取 32 个在线窗口，不是独立完整任务验收。
5. **Critic 价值未校准**：19600 从 frame490 开始的实际轨迹中，Critic 对物理剩余回报平均高估约 5.40，最后一状态预测 7.687，实际最后一步回报仅 0.1003。早期也有高估：5000 完整轨迹的末尾偏差并不更小，故“价值偏差随 iteration 单调增大”不成立。
6. **学习率没有进入收敛阶段**：10000/15000/19600 学习率约 1.99235e-4/1.98282e-4/1.97073e-4；结束时仅比初始低 1.46%。所谓 6 小时只是停止预算，余弦调度实际按 250000 iterations 衰减。后期仍在以接近初始学习率追逐变化的 WM、Replay 和 Critic。

物理轨迹存在严重有限时域价值高估；但当前 Critic 未输入剩余时间，尾部静止参考存在时间混淆。该问题可以解释部分末尾价值不准，不能单独解释极端负 target，也没有被证明是本次长训退化的唯一原因。clip-end bootstrap mask 已存在，不应误称缺失。

## 为什么两次在相近阶段出现，是否是 resume

v1_continue 从 10150 恢复，首先在 10674/10689 出现较小负尾部，在 11794 以后恶化，11857 中止。v2 没有执行 resume，在 8942 已出现同类异常，13844 达到本次最大峰，随后还在 15832、17189、18254 等步重复出现。

两次是从同一旧模型迁移、使用近乎相同日程的不同训练轨迹，都会逐步改变 Actor 访问的状态与动作，以及 WM/Critic 的拟合分布。它们在这一训练阶段接触相似脆弱路径是合理解释；日志中没有 10000 或 12000 切换算法、奖励或学习率的事件。不能据“相近 iteration”推断某个固定计数器 bug。

连续运行复现异常直接反驳了“必须经过 resume 才会发生”的解释。严格恢复代码还保存并校验了模型、三套优化器、Replay、sampler、RNG 和仿真状态；此前恢复检查也没有发现源 checkpoint 数值损坏。这些证据支持优先处理学习过程的异常尾部与目标偏差，而不是继续通过重新启动来规避。

## 修复与验证优先级

以下是后续独立实验建议，本次未实施训练变更。

1. **先把异常留下来**：记录全部 Critic minibatch 的 mean/max loss、target 分位数和 pre-clip norm；异常时保存对应起点、逐步 state/action/reward/dhat/survival、参考帧及更新前模型。固定间隔 frame0 物理评估作为 checkpoint 选择依据。
2. **阻断无效想象尾部污染**：验证与真实终止语义一致的 Critic 样本处理，特别是累计 survival 很低的后续分支。稳健损失、异常样本隔离可做独立对照；简单压低日志或仅增加 norm clipping 不会修正 target。若约束动作范围，真实与想象执行语义必须同步。
3. **修正长期任务覆盖**：在参考帧采样中保留明确的完整起点比例和阶段覆盖；比较按剩余长度/可达回报归一化难度与现有 raw return sampler。分别评估初始接触建立、搬运、放置和返回，避免用局部 reset 成绩代替全任务。
4. **降低后期持续改写已学行为的风险**：以保留的 5000/10000 为对照，单独试验较早的学习率衰减或较小 Actor LR；再单独测试价值反馈稳健化。不要同时修改多个因素后宣称找到根因。

一次只改变一项，对比相同初始权重、参考、训练预算、固定评估协议与多个 seed。当前最优配置记录和原始 checkpoint 继续保留，用于衡量修复是否真正改善完整 rollout。

## 复核脚本

- [analyze_logs.py](analyze_logs.py)：全量日志与 TensorBoard，生成窗口/事件统计和曲线。
- [checkpoint_stats.py](checkpoint_stats.py)：CPU 读取 checkpoint，重建 sampler 概率与 Replay 起点分布。
- [summarize_evaluations.py](summarize_evaluations.py)：已保存物理轨迹的阶段误差与价值校准。
- [frozen_compare.py](frozen_compare.py)：固定起点梯度分解和 WM/Actor/Critic 组件交换。
- [repeat_ranking.py](repeat_ranking.py)：三批独立起点重复排序检查。

物理评估使用仓库的 `scripts/hoi/evaluate_suite.py --starts 0 490 --seed 0 --value-calibration`，每个 checkpoint 输出到独立的 `eval_*_seed0` 目录。冻结诊断目录也必须使用新名称。
