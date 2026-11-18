# 2026-11-15：anchor 核实、实现与接触方案澄清

## 直接结论

机器上实际存在 `/home/han/pyx/SuperMimic-Reproduced`，没有找到
`/home/han/SuperMimic-Reproduced`。前者 `src/supermimic/config.py:35`
默认 `anchor_obs=False`；`logs/hdmi_robot_only/config.json:24,207`
的 env 和 policy_trainer 也都是 false。最新 HOI 18350 checkpoint 同样关闭。

这表明基线不提供显式当前全局位姿误差给 Actor；不意味着所有旧 Robot
tracking 都是假的。无负载时仍可依靠局部姿态/速度与动作序列完成较好跟踪。
先前固定起点评估证实，HOI 中全局漂移可以被局部坐标下较小的 tracking
误差掩盖；加入接触负载后反馈缺口更值得优先消融。

## 本次实际代码修改

1. 增加 opt-in anchor 特征版本，保留默认 false 的旧布局。当前参考 torso
   相对实际 torso 的位置3、旋转6保留全局位置/航向误差信息；不额外增加 yaw
   标量或 yaw reward。真实环境、想象训练、Critic 和 checkpoint 均接通。
2. 当前 anchor9 直接进入动作 decoder。goal830→839、decoder1058→1067、
   Critic1015→1024；未来 robot motion encoder 仍为680维，Joint WM 不变。
3. 新 `--initialize-from` 显式导入旧 HOI WM/Actor/Critic 权重，新增 decoder
   和 Critic 输入列初始化为0。固定归一化、物理/参考/依赖身份严格验证。
   全部优化器、Replay、sampler、RNG、schedule/startup重新建立。来源写入
   initialization.json 及后续checkpoint。这不属于原训练的完整 resume。
4. TensorBoard 增加 `tracking_global/`：实际 reached-state 的 root XY/yaw、
   Box全局位置误差，报告均值/p90，并分参考接触ON/OFF。仍需从frame0评估
   全任务成功；随机reset的并行世界统计不能替代成功率。

未改变参考、碰撞、摩擦、质量、reward、TD目标或reset分布。本阶段尚未加入
contact force/label奖励、成功判定或稀疏成功奖励，也未启动长训练。

## 为什么没有只给旧 encoder 增加9个输入

最初实现沿用原 Robot `anchor_obs` 的编码器入口，并实际迁移18350权重检查。
两世界、16步、起点350/430的样本中，32维 motion latent 全部达到
`abs(z)>0.9999`，tanh 已高度饱和。anchor新权重梯度范数约 `1.215e-10`，
整个 motion encoder 梯度约 `6.58e-8`，而decoder梯度约 `2.14`。

把**相同的9维反馈**直接送给decoder后，anchor新权重梯度约 `0.03378`。
这支持绕过旧编码器瓶颈，不能据此声称长训练一定成功或所有样本都饱和。
零列迁移在数学上保持初始策略函数；不同矩阵形状可产生浮点舍入差异。

证据：`tests/anchor_gradient_probe/validation.json`（编码器方案）和
`tests/anchor_release/validation.json`（decoder方案）。前者仅为诊断
尝试，最终交付为后者对应的直接decoder结构。

## 动作响应诊断补充

修改训练源码前，用原18350完整checkpoint反复恢复相同4096世界状态，执行
baseline、重复baseline、手臂clean action ±0.05三条分支，每条8步。
匹配逐步输入RNG，无优化器更新。碰到reset的世界从后续比较剔除。

| 第8步分组 | 世界数 | 实际Box响应均值 | WM响应均值 | 响应差误差 | 方向cosine均值 |
|---|---:|---:|---:|---:|---:|
| 期间测得接触 | 1440 | 3.678mm | 2.522mm | 2.077mm | 0.706 |
| 未测得接触 | 2538 | 0.0061mm | 0.2118mm | 0.2154mm | -0.001 |

同一步手臂关节响应cosine约0.989。WM不是完全没有动作到Box的响应，但接触
作用的幅度/方向仍有误差，无接触时也会产生虚假小响应。这是有限幅度、
8步开环干预，不是解析Jacobian认证，也不证明这是掉箱唯一原因。数据见
`action_response_final/action_response.json` 和 `action_branches.pt`。

## 接触部分应如何加入

[HDMI §III-B.3](https://arxiv.org/html/2509.16757v3#S3.SS2.SSS3) 的 Eq.1-2 是
参考接触意图门控下的“末端接近目标 × 足够的末端—物体接触力”，对活跃末端
求平均。它不是 reference force 轨迹回归，也不直接等同于两个contact label的
分类误差。力项达到阈值后饱和，本身不惩罚继续增大的力。

针对当前双手搬箱，应区分以下层次：

- **期望接触**：参考binary label说明何时需要接触；当前reference是全局单一
  label，若用于左右手需明确复制成双手期望，不伪称原始独立左右标注。
- **实际接触**：已有分离的左右手Box传感器及标定；当前仅用于记录/诊断。
  对reference分别比较两只手，并报告持续时间、掉接触与release后的残留接触。
- **力与滑动**：检测到接触不等于足够承重。独立左右力、接触占用、竖直承重
  及相对滑动都要检查；不能把约0.074N的检测阈值当成抓持目标。
- **策略反馈与训练奖励**：真实接触信息目前没有显式进入Actor，Actor只能
  从robot/box运动间接推断。新增接触观测和新增力奖励是不同改动，需分别消融。
- **可微一致性**：真实仿真力不能直接在 imagined state 中读取。需先用严格
  对齐的物理数据训练/验证可微接触与力估计，并检验接触切换、无接触假阳性
  和动作响应；否则只改真实reward，Actor的主要BPTT目标仍然缺少对应信号。

双手平均奖励可能容忍一手失去接触，可对min/product等双边聚合做对照。
成功奖励放在全局反馈、接触维持、真实/想象失败语义与阶段覆盖之后评估。
仅有末尾硬binary奖励既稀疏，也没有对动作的直接路径导数，不能自动解决掉箱。
参考中的局部穿透继续作为诊断项；本阶段没有修改参考或将修参考设为前置条件。

## 运行

```bash
bash configs/hoi/refined_anchor.sh hoi_refined_anchor_v1 \
  --initialize-from logs/hoi_refined_full_v3_continue/hoi_0018350.pt
```

这会启动新的4096环境实验，沿用单次最多3小时配置。原checkpoint不被覆盖。
新的anchor checkpoint续训用同一脚本加 `--resume 新checkpoint`，不同时传
`--initialize-from`。完整resume/play仍严格绑定源码；旧schema checkpoint原样
play/resume需其对应旧源码，当前代码通过明确权重迁移入口承接旧模型。

## 验证范围

- 47项相关特征、迁移、生命周期与Robot兼容检查。
- 两个真实环境、16个控制步：物理goal与每个live想象state构造的goal误差为0，
  新anchor列可获得非零梯度；优化器更新数为0。
- 新checkpoint保存/恢复：记录的state和history完全一致；重新构造的reference
  goal浮点差异最大约7.45e-8，Actor action差异为0，初始化来源保留。
- 未做正式学习后的完整起点搬运评估，因此不宣称掉箱已解决。

对应实现契约见 `docs/hoi/force_contact/p7/ANCHOR_IMPLEMENTATION_SPEC.md`。
