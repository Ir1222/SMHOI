# 已批准的 Critic 学习率对照：来源文件缺失阻塞

用户已批准追加最多20分钟GPU时间，只将Critic初始LR2e-4改为2e-5；Actor/WM、架构、reward、reference、碰撞资产不变，不提升默认值、不正式长训、不push。唯一Master Plan §1.1和provenance已同步。

## 实际状态

**对照尚未启动，不能报告学习率实验结果。** 训练构造读取原资产manifest时，发现 `/home/han/pyx/humanoid-amp-ppo` 已不存在，严格来源校验需要的42个文件均缺失。固定refined NPZ仍在，SHA256仍为 `f6ba446c16e71ab3cffb09ec015ca9a224305f6ac82d01f3631d4d5990a5b5d7`；本次没有修改reference/manifest/碰撞资产，没有跳过或降低校验。

这暴露了当前部署对历史审计源目录的依赖：即使训练实际使用的refined和原生碰撞资产存在，原manifest仍会逐项校验历史转换源码/审计JSON。不能把本次失败误判成Critic或信号处理失败。

## 已尝试恢复

- 从 `/tmp/supermimic_hoi_audit_20261104/HDMI` 找到meta.json和motion.npz，两者SHA与原记录完全相同。
- 从 `/tmp/hoi_frozen_clock` 找到16个同哈希源码文件；另外5个同名文件版本不符，未采用。
- 共18份原始同哈希文件已复制到 `logs/hoi_validation_20261114/source_recovery_verified_v10/`，约1.79MB。没有重建原外部仓库，也没有把这些副本静默接入训练。
- 剩余24个文件尚无同哈希副本，包括历史manifest/审计记录和部分源码，完整清单见[source_recovery_v10.json](source_recovery_v10.json)。
- 检查历史远端 `Ir1222/humanoid-carrybox`：所需提交114f766405efd3d90cbf5470a4b1c2d3e1da8f27返回404；当前main树143项，无所需HOI路径，不能假定重新clone能补齐。

已向用户询问原目录是否移动或有备份。恢复位置确定后，应先逐项核对全部来源SHA，再继续已批准的实验，不需要重新请求学习率授权。

## 已完成工程修改及验证边界

为在严格配置契约下进行有界续训，新增完整边界停止：SIGINT/SIGTERM只设置请求标志；原Trainer.run完成当前控制步及WM/Actor/Critic更新后，由原save保存完整快照，再退出。原Robot默认stop hook为false，异常仍保留失败现场。没有修改学习公式、优化器、schedule或resume契约。

测试结果：首次10项中6通过、4因缺失源文件在构造前失败；独立CPU信号测试2项通过，验证延迟中断和异常后恢复原signal handlers。**实际GPU信号→完整checkpoint→重载测试尚未通过，待来源恢复后重跑。** 原始失败日志保留，不能将整个测试组计作PASS。ruff/语法检查完成。

批准配置入口为 `configs/hoi/critic_lr_validation.sh`，仍需通过有界验证wrapper启动。新的累计计费参数不会清空旧账本。最初3493.679236秒保留，本轮目前额外计费13.278584秒（包括CPU测试进程）；新增预算剩余1186.721416秒，约19.78分钟。对照optimizer更新为0。

旧源码与旧Master Plan完整归档为 `logs/hoi_validation_20261114/source_before_critic_lr_v10.tar.gz`。本轮授权/provenance与停止接口改变了源码身份，历史快照应使用其对应归档；不能绕过严格身份加载。当前缺失来源同样会阻塞旧源码构造。

**full-train ready=false。** 先恢复必要来源，再完成信号保存测试、单变量scratch、同配置续训和物理播放。磁盘清理不替代来源完整性校验。
