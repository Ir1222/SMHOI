# 平均WM误差很小，关键失败窗口仍预测错误

这是对三条已保存失败轨迹的冻结模型诊断：从真实观测状态出发，输入之后真实执行过的动作，分别预测1、8、16步；不新增物理步、不更新参数。真实终止条件从保存状态重新计算，与原报告逐帧一致；结束时模型逐张量保持不变。**它不是Actor在模型内重新选择未来动作的闭环实验，不能单独证明策略利用模型误差，更不能倒推为历史iter13844第一次尖峰的已证实触发因素。**

[失败窗口图](figures/wm_failure_windows.png)将平均指标遗漏的部分展开。Robot实际终止规则是参考高度差绝对值>0.25m或tilt特征绝对值>0.8；tilt是重力投影差、无量纲，**不是0.8弧度**。

## 临近失败时的预测

|轨迹 / 真实终止|实际越界项|16步预测该项|16步root姿态预测误差|预测路径累计存活率|实际姿态代入同一head的累计存活率|
|---|---:|---:|---:|---:|---:|
|TD-only seed0 / frame781|tilt 0.844|0.543|0.329rad|99.982%|44.715%|
|TD-only seed1 / frame779|tilt 0.817|0.519|0.327rad|99.992%|65.748%|
|time+MC validation00 / frame794|height 0.256m|约0.196m|0.184rad|98.120%|19.821%|

存活率来自原learned termination head逐步输出的乘积；不是经验成功率。对TD-only seed0，8步也漏报：实际tilt=0.844，预测0.655、累计存活99.594%。1步已预测几何越界，但head的单步失败概率仍仅37.15%。把head输入替换成真实姿态能减少过度乐观，说明动力学预测误差是其中一个实际环节；即使如此，learned head也不是与硬终止条件等价的判定器。

不能把learned head简单换成硬阈值并假定解决：8/16步的预测姿态自身尚未越界，硬阈值同样会漏掉这两条倾倒。硬阈值还会改变BPTT梯度，因此任何可微保守终止项需要另作独立验证。

## 为什么平均误差看不出来

TD-only seed0所有8步窗口的Root XY预测均差只有0.288cm、p95只有0.553cm；但实际终止端点8步Root姿态误差0.203rad，16步扩大至0.329rad。训练WM窗口为8步，而Actor想象为16步（分别0.16/0.32秒）。较长预测在关键倾倒/高度下降窗口表现更乐观，不能用全轨迹平均或一步误差推断安全边界准确，也没有依据直接加长horizon。

完整走到839帧的无time MC对照另做同样检查：末帧16步Root姿态误差仅0.00994rad、height误差0.00087m，几何未失败，head也给出极低失败概率。这不是“所有窗口都预测坏”，而是当前少量失败窗口的关键偏差。该对照**仍因双手接触未过任务门槛**，这里的“完整”只指839步，不是整体任务已通过。

## 对实施顺序的影响

继续完成已经启动的Actor-target短筛，再按预备L1单独降低Actor LR，不能默认合入失败的target。若较低LR仍有Robot失稳，则在进入长训前增设有界的WM关键失败窗口/终止可靠性修正：先核查实际Replay和WM batch中临近失败窗口的覆盖，再单独比较对应训练采样/损失或可微终止校准。继续使用固定Robot/Box任务、tracking与非退化门槛，不以平均WM loss更小替代物理验证。

当前没有改WM、终止条件、奖励或horizon。原始证据位于`target_td_failure_windows_seed{0,1}/failure_windows.json`、`time_mc_failure_windows_validation00/failure_windows.json`、`no_time_mc_completed_windows_seed0/failure_windows.json`；累计概率复算见`wm_failure_oracle_survival.json`。

## Actor使用target的中期动作变化

该后续独立试验+250时仅运行35帧即Robot失败。首个记录状态、xi和previous clean action与C1、MC、TD-only seed0逐元素相同；执行动作L2分别为3.907、3.897、3.402、**11.954**，最后一个为Actor-target；其相对C1动作差L2为12.476。单位是归一化位置控制，不是rad或力矩。见`initial_action_comparison.json`。

这显示当前Actor-target配方已经发生较大初始动作变化，不能因为EMA参数变化较慢便假定Actor动作稳定；但这还不是逐次更新的信赖域测量或整个算法多seed结论。按原两次评估规则继续完成+500，未为这个中期结果临时改停止门槛。
