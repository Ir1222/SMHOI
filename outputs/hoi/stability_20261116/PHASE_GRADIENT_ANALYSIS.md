# 固定物理状态上的分阶段Actor梯度

共同来源是C1/+500/seed0的已记录完整轨迹，比较C1和V3/+500冻结模型。搬运和返回各选64个固定状态，放置选全部60个；两模型使用相同frame、state、前动作、10帧历史、xi与参考。各自WM/Actor/Critic产生各自的H=16想象轨迹，没有混用模型或重新执行物理动作。

工具捕获生产`HOIImagStep`的13项奖励张量，按真实gamma与live survival组合，使用同一生产Actor目标反传；没有拟合、优化器step、梯度裁剪或Adam更新。所有模型参数与buffer在结束时逐项核对未变。结果：[C1](c1_phase_gradients_v2/phase_gradients.json)、[V3](v3_phase_gradients_v2/phase_gradients.json)。

|阶段|C1 bootstrap / 即时奖励梯度范数|V3 bootstrap / 即时奖励梯度范数|C1 bootstrap与总梯度cos|V3 bootstrap与总梯度cos|
|---|---:|---:|---:|---:|
|搬运|4.53|3.33|0.980|0.973|
|放置|7.96|8.33|0.993|0.996|
|返回|8.32|6.06|0.993|0.986|

时间输入降低了部分阶段的相对bootstrap梯度量级，但没有消除Actor对价值导数的强依赖。放置阶段C1的bootstrap范数7.82、即时项0.98；V3分别10.26和1.23。全局torso位置单项范数仅0.128/0.150，和总梯度cos都约0.50。这里不能把单个原始梯度范数直接换算成参数更新占比，实际训练还有归一化、裁剪、Adam历史和批次分布。

同时，搬运阶段Box姿态奖励梯度与总梯度cos在C1/V3分别为+0.385/+0.634。所以这批状态**不支持“新bootstrap方向直接反对Box姿态奖励”这个简单解释**。V3实际搬运姿态更差，仍需考虑想象动力学的控制导数、访问状态分布和更新序列。物理MC监督只直接监督标量值，不能因为标量回报更准就自动证明输入导数正确。

## 数值核查与失败记录

首轮C1诊断设置了`1e-4`加和相对误差上限并触发失败，未输出正式拆分结果。第二轮保留实际残差并增加同一总目标的重复反传：C1三阶段残差为1.48e-4至3.35e-4，V3为1.56e-4至4.57e-4；每次总目标自重复均为0。结果中保留`additivity_within_1e_minus4: false`，没有修改门槛冒称严格通过。

额外的[C1搬运精度检查](c1_phase_gradients_ieee/phase_gradients.json)确认运行环境矩阵乘法为TF32。**只在该诊断进程**改为IEEE FP32后，加和残差降至2.33e-7；bootstrap范数4.640→4.641、即时项1.025→1.026、相互方向基本一致。该检查支持把上述大幅量级差异作为近似诊断使用，不能用来声称TF32导致训练退化或修改训练精度。实际训练进程与冻结源码未变。

另一次V3诊断在读取旧式PyTorch全局精度getter时失败：当前环境使用分backend新API，混用查询被拒绝。已改为新式`torch.backends.cuda.matmul.fp32_precision`读取并实际运行通过；失败发生在模型梯度计算前，属于诊断元数据接口问题，不是policy训练失败。原失败日志保留。

这些结果只描述一个共同物理数据源上的冻结局部目标，不是反事实物理成功率、因果训练消融或对整个Replay分布的统计估计。P4的MC对照继续，尚未根据这组梯度更改奖励。


## target候选诊断入口验证

探针现在显式恢复checkpoint中的`target_critic`，并记录Actor实际使用online还是target；缺少配置所需状态即拒绝。结束时逐张量核对WM、Actor、online Critic及target均未改变。旧源码尚无`episode_start_frame`时，只省略这个不参与梯度的来源字段，不重写历史模型或物理数据。

使用已有time+target恢复测试快照（Actor=5，H=4）完成真实GPU软件验证：16个共同carry起点，零物理步、零optimizer step，Actor末端确实使用已保存target，bootstrap梯度L2=3.8814。该微型接口验证不是500更新算法收益，不能与本页H=16正式梯度量值作效果比较。首次尝试因旧StartBatch字段不同报错，日志保留；修正后的结果见`target_phase_probe_software_check_v2/phase_gradients.json`。TF32相加残差仍原样报告，未变更训练精度。


## 无time MC分支的共同状态补充

使用同一C1 seed0已观测轨迹、同一phase抽样seed和H16，MC分支bootstrap/immediate原始Actor梯度范数比为carry 4.25、place 5.17、return 17.55，对总梯度余弦约0.973/0.982/0.999。全模型/固定buffer逐张量保持不变，零物理步、零优化。结果在`no_time_mc_phase_gradients/phase_gradients.json`。

该模型自己的物理位置跟踪比C1改善，而共同起点上的return梯度比例反而更高；所以“末端价值梯度占主导”本身不能证明这项梯度有害，也不能单凭这个比例设置截断或降低其权重。各模型后续想象状态不同，这仍不是共同动力学下的Actor因果比较。保留TF32相加残差约1.3e-4至3.6e-4，重复total梯度误差为0；未改变数值阈值或训练精度。
