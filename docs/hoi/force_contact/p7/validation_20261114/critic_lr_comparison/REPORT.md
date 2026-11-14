# Critic学习率单变量对照与历史运行依赖修复

原来源阻塞记录保存在[BLOCKED_SOURCE_REPORT.md](BLOCKED_SOURCE_REPORT.md)，所有失败日志保留。用户确认删除旧仓库并明确要求不恢复、继续启动，运行依赖已修复，真实scratch、严格同配置续训和物理Actor播放已完成。

## 旧仓库的实际用途

`humanoid-amp-ppo`保存早期HDMI转换、资产审计和旧HOI源码。原加载器每次训练会重新打开manifest全部56项历史来源，其中42项来自该仓库；它们不参与当前训练的数据采集、模型执行或物理场景构造。reset与训练基线对比实际使用的是`SuperMimic-Reproduced`。将旧仓库恢复当作训练必需前提是不必要的工程依赖。

新增显式`load_runtime_manifest`，仅接受已固定SHA的M6.5物理manifest；核对实际安装的G1XML/constants和当前tracking环境文件。reference的NPZ/每数组校验、单bodyBox候选、contact calibration、支撑/接触参数、solver、compiled native model、checkpoint身份保持严格。原manifest字节及全部历史source记录不改，运行身份标注`NOT_RECHECKED_AT_RUNTIME`。完整历史审计仍走原`load_manifest`且在缺失来源时失败；不宣称历史来源重审通过。

19项回归测试通过，包括实际SIGINT/SIGTERM在WM更新后、Actor/Critic更新前触发时，仍完成当前更新并保存可重载快照；同时检查运行来源篡改拒绝、旧历史审计仍fail-closed、原Robot管线和README/viewer。新旧64环境17项物理/依赖/策略指纹全部相同，特别是`native_model`完整一致；详见[runtime_physics_comparison_v11.json](runtime_physics_comparison_v11.json)。

## 实验约束

基线`longer_default_v6`：E64、WM/Actor batch256、H32、WM-only50、UTD0.4、seed0、total320000、max_hours0.22、checkpoint350。新实验`critic_lr2e5_v11`仅将Critic初始LR2e-4→2e-5；Actor/WM2e-4、架构、Adam/TD(lambda)/BPTT、reference、reward和碰撞资产不变。实际运行配置逐项比较仅run_name和critic_lr不同。

源码身份`a46a7c8c00fbd54538f0fde7e072dfa83ef3694f108d8a8eca61b006211adad6`，本轮更新授权/provenance和运行依赖/安全停止接口；这些变更不改变学习公式，完整编译物理指纹已独立比较。旧基线不是同源码重跑，GPU物理轨迹存在非逐位确定性，因此一次种子结果不等于统计结论。

## 实测对照结果

下表比较相同500个向量控制步、134次Actor更新；两组均WM1840/Critic2680次真实Adam更新。loss为最后一个Critic minibatch的MSE，未缩放或改换定义。

| 指标 | 原Critic LR2e-4 | 新Critic LR2e-5 |
|---|---:|---:|
| Critic loss峰值 | 109046.01 | 14.8561 |
| 最后Critic loss | 12894.80 | 13.7791 |
| 最后value均值 | -765.6892 | 1.9836 |
| 最后TD target均值 | -764.7540 | 1.4126 |
| Actor裁剪前梯度 | 242.4974 | 1.2357 |
| 在线WM八步weighted component误差 | 0.20899 | 0.08107 |

实际350与614快照中的Adam学习率也已核对：Critic/Actor比保持0.1。初始350检查用Python精确float相等误判了表示舍入，改为1e-12相对精度核对并保留实际值；没有修改optimizer配置来让检查通过。

随后从500快照严格同配置续训至614，累计WM2300、Actor180、Critic3600次更新。最后loss26.7817、续训峰值34.4825，value均值0.2313，target均值-0.00292。相比原十万量级失稳显著改善，但后半段loss仍在增长，**不能把较小loss等同于长期稳定**。

![相同Actor更新次数的对照](comparison.png)

## 剩余学习问题

614快照冻结诊断不做optimizer更新：reward-only回报均值+0.45391，value自举贡献均值-0.04176，最终目标均值+0.41215。巨大负均值自举已经缓解，但尾部仍很宽：value范围约[-80.28,25.87]，自举贡献约[-62.26,25.56]；不能只看均值接近0就宣布价值校准正确。

真实Replay关节速度max15.16rad/s，想象H32末端max50.65rad/s；Box想象末端速度max13.04m/s。相比早先H32的697.82rad/s极端外推减少，但长程想象仍可能偏离物理数据。独立double逐轨迹TD(lambda)递推与当前实现吻合，最大绝对误差1.962e-5（rtol=atol=1e-5），有效7403条transition及终止mask核对通过。没有发现TD公式或Replay边界错误；降低Critic LR缓解了反馈失稳，仍未解决Joint WM/Actor长程学习质量。

## 物理播放与预测

两个checkpoint均从frame0开始，运行真实Actor，0optimizer更新、无reference-PD：

| 本次快照 | 累计Actor更新 | 实际播放 |
|---|---:|---|
| 350步 | 74 | 53控制步后robot_failure |
| 614步 | 180 | 39控制步后robot_failure |

这两次单episode评估均未完成任务，不支持策略表现已经改善；也不能据此单独推断多seed统计性能。当前训练才180次Actor更新，后续长期学习能否改善尚无证据。

最终播放新轨迹的32个窗口上，冻结WM的Robot八步归一化MSE0.21223，对照零residual先验1.91449；Box八步位置误差12.211mm，对照2.761mm。只支持该episode上的Robot预测拟合改善，Box预测仍较差，不是整体WM readiness或完整搬运成功。

## 保存、恢复、Replay与物理检查

完整快照：`logs/hoi_validation_20261114/critic_lr2e5_resume_v11/hoi_0000614.pt`，SHA256 `002329394cb866a0e367413512d3ef3dcd8fd431fd24bdaa2f2d3ce90c93f0e9`，268908997字节。

- SIGTERM正常停止，进程exit0、未超时；原Trainer.run完成当次控制与所有更新后保存614快照，没有改schedule，也没有把异常现场冒充checkpoint。
- 573个状态tensor、268654120字节恢复后逐位一致。相同状态/相同第一步动作的GPU续算仍非逐位确定：第一步qpos差5.14e-7，八步后8.40e-6；加载一致与物理重算一致分别报告。
- 最终CPU穷举14232个有效八步窗口、16167个保留transition；episode、terminal、bootstrap及Adam计数通过。保留区间103次robot_failure、114次clip_end，object_failure/timeout为0。
- scratch检查128000个world-substeps，solver最大12次；续训29184个world-substeps，最大11次，配置上限仍50，原overflow检查未触发。
- 原始reset重叠与历史FAIL保留，未抬升reference、调软碰撞或降低几何标准。

## 命令和资源

本次实际scratch命令（已经执行；不要复用已有运行目录）：

```bash
bash configs/hoi/critic_lr_validation.sh critic_lr2e5_v11
```

实际续训命令：

```bash
bash configs/hoi/critic_lr_validation.sh critic_lr2e5_resume_v11 \
  --resume logs/hoi_validation_20261114/critic_lr2e5_v11/hoi_0000500.pt
```

以上均由`validation_command.py`包裹，并使用累计上限4693.679236秒；完整argv、退出状态、时间和资源见[autoresearch.jsonl](autoresearch.jsonl)及[命令记录](autoresearch.sh)。同配置手动续训可显式选择614快照并使用新run name，仍必须保留max_hours0.22等全部参数。改成正式总时长/环境数/batch/horizon须开新scratch，不能迁移现有快照状态。

当前快照真实播放命令（新输出目录）：

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.play \
  --ckpt logs/hoi_validation_20261114/critic_lr2e5_resume_v11/hoi_0000614.pt \
  --output-dir logs/hoi_lr2e5_manual_play_v1 --max-steps 839 --headless
```

训练GPU峰值2464MiB，训练/续训进程RSS峰值约3.55GiB；每份完整快照约269MB，保存约0.20秒。交替阶段约0.44–0.45向量步/s，64环境约28条物理transition/s。320000步粗估8–9天、80份快照约21.5GB，建议至少25–30GB剩余磁盘；本轮结束约53GiB可用。以上为单卡4090D、eager短跑外推，不是长训保证。

## 预算与交付决定

追加预算实际计费1171.520160秒（19.53/20分钟），剩余28.479840秒。连同之前3493.679236秒，累计4665.199397秒（77.75分钟）。包括失败前置测试、导入/CPU工作和所有GPU诊断；没有重置或扣除原账本。剩余时间不足以开展另一次有意义的训练稳定性对照，未继续启动实验。

**工程链路：闭环、完整保存恢复、物理Actor播放和当前资产独立启动已验证。学习：本次Critic数值与在线WM拟合显著改善，但长期稳定、真实策略改善均未证明。完整搬运：未完成。full-train ready=false。**

按本次明确授权，正式默认Critic LR仍2e-4，没有提升配置默认值。`configs/hoi/refined_full.sh`仍是原待验收候选；已实测失稳，不应当作通过学习验收的长训建议。实验配置保存在`configs/hoi/critic_lr_validation.sh`。后续需要更长/多seed稳定性和新物理episode上的Box预测/策略验证；当前预算和证据不足以宣称完成这些工作。没有改reference、Box、Actor B、Critic B+、Joint WM或reward，没有正式长训、没有push。

最终文档更新后，额外在禁用CUDA的进程中复核README命令解析（1项通过）；静态检查与shell语法通过。逐项校验32份原始证据、5份完整checkpoint及源码/Master/reference哈希，见[final_integrity_check.json](final_integrity_check.json)。此CPU复核不追加GPU训练时间，不改变19项回归测试计数。
