# Train / Play / Reference 最小运行代码审计

日期：2026-11-18。范围：本仓库当前默认 anchor 从零训练、策略播放、refined reference 查看。
这是代码依赖梳理，不是性能或训练效果验证。本次没有运行 tests、GPU 训练、物理 rollout 或浏览器服务，
没有删除、迁移或修改运行源码。只新增本文；上一轮的默认参数修改保留。

## 结论

当前默认训练已经不依赖旧 checkpoint，但运行程序仍混有研究功能。
最小版本应保留训练算法、物理环境、Actor 推理和 reference 查看，
把实验开关、接触/几何诊断、研究计划溯源和历史兼容层从这些入口拆开。
仅删除 tests、JSON 或 scripts 不能完成这个清理；部分文件仍被无条件 import 或调用。

项目内有 95 个 `src/supermimic/**/*.py`、其中 HOI 54 个；`scripts/hoi` 有 132 个 Python 脚本。
下文对所有这些代码逐文件列出用途与默认路径关系，不把 JSON 配置快照算作代码。

## 三个实际入口

```text
默认训练
configs/hoi/refined_anchor.sh
  → configs/hoi/refined_full.sh（最后一个 anchor 开关覆盖前面的关闭开关）
  → supermimic.hoi.train
  → HOITrainer(training.py) → 共享 Trainer.run(training/loop.py)

当前窗口播放
configs/hoi/play_policy.sh
  → scripts/hoi/play_checkpoint.py（根据 checkpoint 的源码哈希选代码）
  → scripts/hoi/run_source_snapshot.py
  → 所选源码的 supermimic.hoi.play
  → HOITrainer（目前仍构建完整训练组件，只是不执行 optimizer update）

浏览器查看 reference
scripts/hoi/replay_reference.py --display-only --browser --profile refined-single-body
  → ReferenceClip(reference.py)
  → ReferenceScene(reference_viewer.py)
  → reference_browser.py → viewer/index.html + viewer/player.mjs
```

`smHOI-track` 与 `smHOI-play` 是 pyproject.toml 中注册的 Python 入口。
`scripts/hoi/play_policy.py` 只是转发到 `hoi.play.main`，不是窗口脚本实际调用的程序，clean 版本可不保留这个重复封装。
Reference 原生 GUI 不需要 browser 模块和两个前端文件；若保留当前浏览器查看方式，则这三个文件都需保留。

## 最小版本应保留的功能代码

以下是保留功能的明确范围，不是声称当前可直接删到这个集合。
混合模块应先抽出其中的运行函数，再移走剩余研究代码。

| 功能 | 当前代码，路径均相对 `src/supermimic/` |
|---|---|
| 配置、训练入口、主循环 | `config.py`；`hoi/train.py`、`training_config.py`、`training.py`、`startup.py`；`training/loop.py`、`schedule.py`、`distributed.py` |
| 场景与动作 | `hoi/scene.py`、`asset_manifest.py`、`training_scene.py`；`envs/actions.py`、`sim_context.py`；`envs/tracking_env_cfg.py` 的 Robot 常量 |
| 状态、reset、在线采集 | `hoi/state.py`、`training_env.py`、`recorder.py`、`replay.py`；`data/replay_buffer.py` |
| Reference 和 reset sampler | `hoi/reference.py` 的加载/索引；`reward_reference.py`；`envs/mdp/motion_library.py`、`commands.py` 的采样与回报统计 |
| Actor/Critic 与 anchor 特征 | `hoi/policy.py`、`policy_features.py`；`policy/nets.py` 中复用的网络和归一化函数 |
| Joint WM | `hoi/world_model.py`、`state_spec.py`、`support_context.py`、`wm_trainer.py`；`world_model/dynamics.py`、`world_model.py`、`state_spec.py`、`heads.py`、`wm_trainer.py` |
| 想象和优化 | `hoi/imagination.py`；`imagination/rollout.py`、`objective.py`、`policy_trainer.py`、`compiled.py` 的共享定义 |
| 奖励与运动学 | `hoi/tracking_reward.py`、`rewards.py`；`envs/mdp/rewards.py`；`kinematics/g1_fk.py`、`rotations.py`；`data/motion_convert.py` 的 G1 加载函数 |
| 保存与基础运行检查 | `hoi/training_checkpoint.py`；`training_safety.py` 中的数值/状态检查；`solver_precision.py` 中的现有物理兼容处理 |
| 物理策略播放 | `hoi/play.py`；Actor、特征、状态、场景、reference、历史观测和 checkpoint 加载的共享代码 |
| Reference 查看 | `hoi/reference_viewer.py`、`reference_browser.py`、`viewer/index.html`、`viewer/player.mjs`；`scripts/hoi/replay_reference.py` |

对应 Python 包的 `__init__.py` 与依赖环境也应保留。`pyproject.toml`/`uv.lock` 是安装与版本复现入口，
不是多余的实验配置。

几个容易误删的文件：

- `solver_precision.py` 虽然旧注释写了 opt-in/diagnostic，当前 `train.execute` 和 `play.execute`
  都通过 `SolverGuard` 调用它。它会替换 MuJoCo Warp line-search 的一个停止条件，
  不是仅写日志的检查。清理时不能不加说明地去掉这个行为。
- `contact.py` 包含当前每个物理子步调用的传感器与容量检查。实际力标签不进入 Actor 输入或默认 WM loss/reward，
  但 recorder、Replay、checkpoint 的布局使用它。精简为无力诊断版本需连同这些调用和字段一起改。
  删除测力代码不等于删除物理接触或碰撞。
- `imagination/compiled.py` 在 compile=null 时仍被 `rollout.py` 导入；不能因为关闭编译就直接删文件。
- `data/motion_convert.py` 中 CSV 转换部分不用于训练，但 `load_g1_model()` 被训练实际调用，需先拆出小型 Robot loader。
- `envs/tracking_env_cfg.py` 的 Robot-only 建环境逻辑没有被 HOI 运行，但常量和资产校验仍依赖它。
  `data/recorder.py`、`envs/state_io.py`、`envs/mdp/observations.py`、`terminations.py`
  是由这条共享导入链带入的旧 Robot 实现，HOI 使用自己的 recorder/state/termination。

## 默认关闭的研究功能

| 文件，均在 `src/supermimic/hoi/` | 用途 | 当前默认状态和清理前置条件 |
|---|---|---|
| `stability_config.py`、`stability.py` | 稳定性实验、survival weighting、Huber、事务更新、实验停止条件 | enabled=false；config 文件仍被 import，字段在多个核心文件被读取 |
| `target_critic.py` | EMA target Critic | tau=null；安装函数和 Actor/Critic 包装器仍被无条件调用，内部提前返回 |
| `critic_time.py` | Critic 剩余时间特征及权重/优化器迁移 | 相关开关关闭；冷启动不调用迁移 |
| `value_bounds.py` | 有限时域 bootstrap/TD target 上界 | 默认关闭；条件导入 |
| `coverage.py` | 起始帧、阶段覆盖与归一化难度采样 | 三种比例均 0；配置类仍被 import |
| `wm_failure_sampling.py` | WM 失败窗口富集 | ratio=0；配置 validate 仍会导入并检查参数 |
| `physical_critic.py` | 真实轨迹 MC 辅助监督 | weight=0；配置类仍被 import；不会启动 evaluate_suite |
| `frozen_starts.py` | 冻结策略生成想象起点 | ratio=0；配置类仍被 import；不会启动 evaluate_suite |
| `behavior_anchor.py` | 冻结 teacher 的动作约束 | weight=0；配置和安装函数仍被调用；不加载 teacher |
| `event_capture.py` | 捕获异常前的完整边界供研究回放 | capture_events=false；train.py 仍导入异常类 |
| `experiment_fork.py` | 保留训练状态的实验分叉 | fork_from=null；默认不调用 |
| `anchor_initialization.py` | 旧 HOI→anchor 或相同布局权重迁移 | 两种 initialize 均 null；默认不调用 |

`behavior_anchor.py` 的 teacher 约束与默认启用的 **anchor 位姿反馈不是同一功能**。
去掉 teacher 实验，不应去掉 `policy.py` / `policy_features.py` 的 9 维 anchor 输入。
这 13 个实验模块都可以从目标 clean 算法包拆走，但需要同步清理 import、配置字段和调用点，不能直接全部 rm。

## 仍在默认路径执行的诊断与研究耦合

| 位置 | 实际行为 | clean 版本处理 |
|---|---|---|
| `training.py:218` + `reset_diagnostics.py` | 启动时静态检查 reference reset；return 模式检查 0..838 帧 | 独立为诊断命令，运行训练时不强制执行 |
| `training.py:330` + `training_metrics.py` | 周期性几何、全局误差、WM learned/prior 预测报告 | 保留必要训练标量；其余作为可选 reporter；先抽出 `append_json` 等共享函数 |
| `train.py:57` + `training_diagnostics.py`、`contact_validation.py` | 结束时分析 Replay 中真实力与参考 contact 的一致性 | 独立诊断导出，不作为 train 正常结束的必需流程 |
| `imagination.py:426` | 每个 Critic batch 记录 value/target 尾部 | 可选诊断；保留原 TD/Actor 算法 |
| `provenance.py` | 强制读取并校验研究计划 Markdown | 移出运行时依赖，保留真正的资产/模型 schema 与版本信息 |
| `training_safety.py` | 数值检查、动作映射检查、计数，以及大量 solver 证据记录 | 基础有效性检查与详细证据采集分离；保留 solver 兼容行为 |
| `reference_viewer.py`→`training_scene.validate_reference_binding` | 只为 reference SHA 常量导入整套 training_config，带入实验配置与网络模块 | reference 常量/资产 profile 单独放轻量模块 |
| `play.py`→`HOITrainer` | 构建 WM、Actor、Critic、优化器、Replay、训练 writer/诊断，虽然不更新参数 | 单独构建推理环境；Actor 控制本身不需要 WM/Critic/Adam |

因此当前播放“没有训练”是正确的，但它的初始化依赖并不轻。
从 play 移除 WM/Critic 时还需剥离 recorder 的价值诊断、奖励日志及 WM feature helper；
不是只删两行 load_state_dict。

## 数据文件：需要的资产与研究附属物

即使不保留实验 JSON，也需要真实的动作与物理参数。当前源码直接读取：

| 文件 | 当前用途 | 目标 clean 版本 |
|---|---|---|
| `outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz` | 三条路径的动作数据 | 必须保留，可搬到正式 data/reference 目录并改绑定 |
| 同目录 `reference_manifest.json` | ReferenceClip 的 schema、hash、字段核验 | 当前必需；可精简元数据，不能直接删 |
| `data/assets/hdmi_bread_box/asset_manifest_m6_5.json` | Box、支撑台、接触目标、EEF offset、Robot 物理定义 | 必须保留相同物理信息；可去研究记录，需有明确迁移 |
| `outputs/hoi/contact_supervision/p6_closure/candidates/single_body.json` | 覆盖 Box 的 geoms 与 inertia，组成实际 refined-single-body 场景 | 必须保留物理信息，适合合入正式场景资产 |
| `outputs/hoi/contact_supervision/contact_validation/calibration.json` | 接触诊断阈值及 profile/identity 的哈希核验 | 纯训练/播放物理功能可解耦；当前入口仍强制读取 |
| `docs/hoi/force_contact/SMHOI_FORCE_AWARE_IMPLEMENTATION_PLAN.md` | research_authority 强制哈希检查 | 算法不需要；当前代码仍需要，先解耦再移出运行包 |
| 安装的 mjlab G1 XML、mesh、g1_constants.py | 原生机器人与执行器 | 必须保留；第三方资产不在上述项目 Python 文件数中 |

CPU reference 场景构建时实测读取了上表前六项；未创建 renderer、未推进物理。
源 NPZ 转换输入、USD 审计来源不是当前 reference loader 的运行依赖。

`configs/hoi/refined_anchor_scratch.json` 和 `docs/hoi/best_known_20261116/*`
是配置归档，新默认训练不读取它们。旧实验 spec、评价结果、图表、TensorBoard 历史和 research ledger
也不是默认从零训练的输入。运行新生成的 config/checkpoint/log 与“启动所需输入”应分开。
第三方主要为 torch、mjlab、mujoco、mujoco-warp、warp-lang、numpy、scipy、tyro、tensorboard；
浏览器 reference viewer 另使用 Pillow；GUI 播放使用 glfw 和本机 GL 运行库。

## 历史播放兼容与源码哈希

`training_scene.physical_identity()` 对 **全部 `src/supermimic/**/*.py`** 计算源码哈希，
并非只对当前调用到的模块计算。因此即使删除一个未运行的实验文件，也会改变旧 checkpoint 的源码身份。
这不是这些文件在算法上必需，而是现有兼容协议把它们绑在一起。

本次只执行 `play_checkpoint.py --resolve-only`，没有播放：

- `logs/hoi_refined_anchor_v1/hoi_0010150.pt` 成功匹配
  `outputs/hoi/stability_20261116/baseline_source`，哈希 `603cc835…`。
  要继续用当前规则播放该历史模型，必须保留对应完整源码归档。
- `logs/hoi_refined_full_v3_continue/hoi_0018350.pt` 要求 `7a135813…`，
  当前 resolver 搜索的位置没有匹配快照，报 `No verified source snapshot matches checkpoint code`。
  这不说明权重损坏，也没有证明所有磁盘/Git 历史里都不存在旧源码；只说明当前播放入口无法解析它。

新 clean 代码应形成新版本。旧模型可以继续用独立归档播放器，
或者通过明确的权重/schema 迁移获得新版本推理文件；不应直接跳过 identity 校验来伪装旧版复现。
`scripts/hoi/run_source_snapshot.py` 虽然常被研究脚本调用，当前窗口播放也在使用，不能归为纯 autoresearch 文件。

## 检查方式与下表含义

逐文件读取了 import 与关键分支；用 CPU 进程导入 train/play；构建了一次不渲染的 CPU reference 场景。
没有运行任何测试文件、GPU 环境或 optimizer。

- **I**：本次进程中实际导入。train 列还执行了默认配置 validate；play 列仅导入模块；reference 列包括静态场景构建。
- **L**：在默认运行函数内存在明确的延迟 import，由源码核对；本次没有为了追踪它启动 GPU。
- **—**：上述默认路径不调用；可能仍用于显式实验、旧格式转换或其他入口。

实测导入计数：train 74、play 70、reference 57（含包初始化文件）。
补上已核对的默认延迟 import 后分别为 77、75、57，并集 80。
这些是当前源码的项目模块依赖清单，不是 clean 版本的理论最少文件数，也不是全程 GPU trace。
旧模型经 snapshot 播放执行的是历史源码，不应把下表当前代码的导入集合直接当作历史运行记录。

下面的逐文件表由本次文件枚举与分类生成。

## 项目源码逐文件清单

路径相对仓库；T=train，P=play，R=reference。分类为清理目标，I/L 为当前事实。

| 文件 | T | P | R | 分类 |
|---|:---:|:---:|:---:|---|
| [__init__.py](../../src/supermimic/__init__.py) | I | I | I | 运行包初始化；envs/__init__ 当前会导入旧 Robot 环境 |
| [config.py](../../src/supermimic/config.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [data/__init__.py](../../src/supermimic/data/__init__.py) | I | I | I | 运行包初始化；envs/__init__ 当前会导入旧 Robot 环境 |
| [data/motion_convert.py](../../src/supermimic/data/motion_convert.py) | I | I | — | 混合模块：保留 G1 loader；CSV 转换可抽离 |
| [data/recorder.py](../../src/supermimic/data/recorder.py) | I | I | I | 旧 Robot 实现：仅共享 import 带入，先拆共享依赖 |
| [data/replay_buffer.py](../../src/supermimic/data/replay_buffer.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [envs/__init__.py](../../src/supermimic/envs/__init__.py) | I | I | I | 运行包初始化；envs/__init__ 当前会导入旧 Robot 环境 |
| [envs/actions.py](../../src/supermimic/envs/actions.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [envs/mdp/__init__.py](../../src/supermimic/envs/mdp/__init__.py) | I | I | I | 运行包初始化；envs/__init__ 当前会导入旧 Robot 环境 |
| [envs/mdp/commands.py](../../src/supermimic/envs/mdp/commands.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [envs/mdp/motion_library.py](../../src/supermimic/envs/mdp/motion_library.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [envs/mdp/observations.py](../../src/supermimic/envs/mdp/observations.py) | I | I | I | 旧 Robot 实现：仅共享 import 带入，先拆共享依赖 |
| [envs/mdp/rewards.py](../../src/supermimic/envs/mdp/rewards.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [envs/mdp/terminations.py](../../src/supermimic/envs/mdp/terminations.py) | I | I | I | 旧 Robot 实现：仅共享 import 带入，先拆共享依赖 |
| [envs/sim_context.py](../../src/supermimic/envs/sim_context.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [envs/state_io.py](../../src/supermimic/envs/state_io.py) | I | I | I | 旧 Robot 实现：仅共享 import 带入，先拆共享依赖 |
| [envs/tracking_env_cfg.py](../../src/supermimic/envs/tracking_env_cfg.py) | I | I | I | 混合模块：保留 Robot 常量/资产绑定；旧建环境逻辑可抽离 |
| [eval/__init__.py](../../src/supermimic/eval/__init__.py) | — | — | — | Robot-only 训练/评估入口：本次三条路径不用 |
| [eval/benchmark.py](../../src/supermimic/eval/benchmark.py) | — | — | — | Robot-only 训练/评估入口：本次三条路径不用 |
| [hoi/__init__.py](../../src/supermimic/hoi/__init__.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/anchor_initialization.py](../../src/supermimic/hoi/anchor_initialization.py) | — | — | — | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/asset_manifest.py](../../src/supermimic/hoi/asset_manifest.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/behavior_anchor.py](../../src/supermimic/hoi/behavior_anchor.py) | I | I | I | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/checkpoint.py](../../src/supermimic/hoi/checkpoint.py) | — | — | — | 旧迁移/离线 force/验收：不走默认路径 |
| [hoi/contact.py](../../src/supermimic/hoi/contact.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/contact_validation.py](../../src/supermimic/hoi/contact_validation.py) | I | L | — | 研究溯源/诊断：当前耦合，先抽离 |
| [hoi/coverage.py](../../src/supermimic/hoi/coverage.py) | I | I | I | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/critic_time.py](../../src/supermimic/hoi/critic_time.py) | — | — | — | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/dataset.py](../../src/supermimic/hoi/dataset.py) | — | — | — | 旧迁移/离线 force/验收：不走默认路径 |
| [hoi/event_capture.py](../../src/supermimic/hoi/event_capture.py) | I | — | — | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/experiment_fork.py](../../src/supermimic/hoi/experiment_fork.py) | — | — | — | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/force.py](../../src/supermimic/hoi/force.py) | — | — | — | 旧迁移/离线 force/验收：不走默认路径 |
| [hoi/frozen_starts.py](../../src/supermimic/hoi/frozen_starts.py) | I | I | I | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/imagination.py](../../src/supermimic/hoi/imagination.py) | I | I | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/legacy_validation.py](../../src/supermimic/hoi/legacy_validation.py) | — | — | — | 旧迁移/离线 force/验收：不走默认路径 |
| [hoi/physical_critic.py](../../src/supermimic/hoi/physical_critic.py) | I | I | I | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/play.py](../../src/supermimic/hoi/play.py) | — | I | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/policy.py](../../src/supermimic/hoi/policy.py) | I | I | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/policy_checkpoint.py](../../src/supermimic/hoi/policy_checkpoint.py) | — | — | — | 旧迁移/离线 force/验收：不走默认路径 |
| [hoi/policy_features.py](../../src/supermimic/hoi/policy_features.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/provenance.py](../../src/supermimic/hoi/provenance.py) | I | I | I | 研究溯源/诊断：当前耦合，先抽离 |
| [hoi/recorder.py](../../src/supermimic/hoi/recorder.py) | I | I | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/reference.py](../../src/supermimic/hoi/reference.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/reference_browser.py](../../src/supermimic/hoi/reference_browser.py) | — | — | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/reference_viewer.py](../../src/supermimic/hoi/reference_viewer.py) | — | — | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/replay.py](../../src/supermimic/hoi/replay.py) | I | I | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/reset_diagnostics.py](../../src/supermimic/hoi/reset_diagnostics.py) | L | L | — | 研究溯源/诊断：当前耦合，先抽离 |
| [hoi/reward_reference.py](../../src/supermimic/hoi/reward_reference.py) | I | I | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/rewards.py](../../src/supermimic/hoi/rewards.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/scene.py](../../src/supermimic/hoi/scene.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/solver_precision.py](../../src/supermimic/hoi/solver_precision.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/stability.py](../../src/supermimic/hoi/stability.py) | — | — | — | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/stability_config.py](../../src/supermimic/hoi/stability_config.py) | I | I | I | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/startup.py](../../src/supermimic/hoi/startup.py) | I | I | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/state.py](../../src/supermimic/hoi/state.py) | I | I | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/state_spec.py](../../src/supermimic/hoi/state_spec.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/support_context.py](../../src/supermimic/hoi/support_context.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/target_critic.py](../../src/supermimic/hoi/target_critic.py) | L | L | — | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/tracking_reward.py](../../src/supermimic/hoi/tracking_reward.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/train.py](../../src/supermimic/hoi/train.py) | I | — | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/training.py](../../src/supermimic/hoi/training.py) | I | I | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/training_checkpoint.py](../../src/supermimic/hoi/training_checkpoint.py) | I | I | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/training_config.py](../../src/supermimic/hoi/training_config.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/training_diagnostics.py](../../src/supermimic/hoi/training_diagnostics.py) | I | — | — | 研究溯源/诊断：当前耦合，先抽离 |
| [hoi/training_env.py](../../src/supermimic/hoi/training_env.py) | I | I | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/training_metrics.py](../../src/supermimic/hoi/training_metrics.py) | L | L | — | 研究溯源/诊断：当前耦合，先抽离 |
| [hoi/training_safety.py](../../src/supermimic/hoi/training_safety.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/training_scene.py](../../src/supermimic/hoi/training_scene.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/validation.py](../../src/supermimic/hoi/validation.py) | — | — | — | 旧迁移/离线 force/验收：不走默认路径 |
| [hoi/value_bounds.py](../../src/supermimic/hoi/value_bounds.py) | — | — | — | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/wm_failure_sampling.py](../../src/supermimic/hoi/wm_failure_sampling.py) | I | L | — | 实验扩展：目标 clean 包剥离，先清理调用 |
| [hoi/wm_trainer.py](../../src/supermimic/hoi/wm_trainer.py) | I | I | — | 核心/查看器：保留运行功能，部分模块需拆分 |
| [hoi/world_model.py](../../src/supermimic/hoi/world_model.py) | I | I | I | 核心/查看器：保留运行功能，部分模块需拆分 |
| [imagination/__init__.py](../../src/supermimic/imagination/__init__.py) | I | I | I | 运行包初始化；envs/__init__ 当前会导入旧 Robot 环境 |
| [imagination/compiled.py](../../src/supermimic/imagination/compiled.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [imagination/objective.py](../../src/supermimic/imagination/objective.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [imagination/policy_trainer.py](../../src/supermimic/imagination/policy_trainer.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [imagination/rollout.py](../../src/supermimic/imagination/rollout.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [kinematics/__init__.py](../../src/supermimic/kinematics/__init__.py) | I | I | I | 运行包初始化；envs/__init__ 当前会导入旧 Robot 环境 |
| [kinematics/g1_fk.py](../../src/supermimic/kinematics/g1_fk.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [kinematics/rotations.py](../../src/supermimic/kinematics/rotations.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [policy/__init__.py](../../src/supermimic/policy/__init__.py) | I | I | I | 运行包初始化；envs/__init__ 当前会导入旧 Robot 环境 |
| [policy/nets.py](../../src/supermimic/policy/nets.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [scripts/__init__.py](../../src/supermimic/scripts/__init__.py) | — | — | — | Robot-only 训练/评估入口：本次三条路径不用 |
| [scripts/train.py](../../src/supermimic/scripts/train.py) | — | — | — | Robot-only 训练/评估入口：本次三条路径不用 |
| [training/__init__.py](../../src/supermimic/training/__init__.py) | I | I | I | 运行包初始化；envs/__init__ 当前会导入旧 Robot 环境 |
| [training/distributed.py](../../src/supermimic/training/distributed.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [training/loop.py](../../src/supermimic/training/loop.py) | I | I | — | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [training/schedule.py](../../src/supermimic/training/schedule.py) | I | I | — | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [world_model/__init__.py](../../src/supermimic/world_model/__init__.py) | I | I | I | 运行包初始化；envs/__init__ 当前会导入旧 Robot 环境 |
| [world_model/dynamics.py](../../src/supermimic/world_model/dynamics.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [world_model/heads.py](../../src/supermimic/world_model/heads.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [world_model/state_spec.py](../../src/supermimic/world_model/state_spec.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [world_model/wm_trainer.py](../../src/supermimic/world_model/wm_trainer.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |
| [world_model/world_model.py](../../src/supermimic/world_model/world_model.py) | I | I | I | 共享训练/环境/模型/运动学代码：保留所用实现 |

非 Python 运行文件：`src/supermimic/hoi/viewer/index.html`、`viewer/player.mjs`，仅浏览器 reference 查看需要。

## scripts/hoi 逐文件用途

下面每个脚本都已枚举。除明确的入口/兼容脚本外，均不是默认 train/play/reference 的必要入口；某些实验模块会在显式启用后调用评价工具。

| 脚本，路径相对 scripts/hoi/ | 用途与处理 |
|---|---|
| [analyze_captured_event.py](../../scripts/hoi/analyze_captured_event.py) | 诊断、校准、对照或验证；移出运行包 |
| [analyze_contact_proximity.py](../../scripts/hoi/analyze_contact_proximity.py) | 诊断、校准、对照或验证；移出运行包 |
| [analyze_observed_return_phases.py](../../scripts/hoi/analyze_observed_return_phases.py) | 诊断、校准、对照或验证；移出运行包 |
| [analyze_orientation_response.py](../../scripts/hoi/analyze_orientation_response.py) | 诊断、校准、对照或验证；移出运行包 |
| [analyze_recorded_contact_gaps.py](../../scripts/hoi/analyze_recorded_contact_gaps.py) | 诊断、校准、对照或验证；移出运行包 |
| [analyze_return_tracking_tradeoff.py](../../scripts/hoi/analyze_return_tracking_tradeoff.py) | 诊断、校准、对照或验证；移出运行包 |
| [analyze_saved_reward_terms.py](../../scripts/hoi/analyze_saved_reward_terms.py) | 诊断、校准、对照或验证；移出运行包 |
| [analyze_saved_task_divergence.py](../../scripts/hoi/analyze_saved_task_divergence.py) | 诊断、校准、对照或验证；移出运行包 |
| [analyze_tracking_components.py](../../scripts/hoi/analyze_tracking_components.py) | 诊断、校准、对照或验证；移出运行包 |
| [analyze_training_contact_population.py](../../scripts/hoi/analyze_training_contact_population.py) | 诊断、校准、对照或验证；移出运行包 |
| [analyze_value_calibration.py](../../scripts/hoi/analyze_value_calibration.py) | 诊断、校准、对照或验证；移出运行包 |
| [analyze_value_horizon_scaling.py](../../scripts/hoi/analyze_value_horizon_scaling.py) | 诊断、校准、对照或验证；移出运行包 |
| [archive_experiment_checkpoint.py](../../scripts/hoi/archive_experiment_checkpoint.py) | 实验源码/权重归档和输入基线；开发研究工具 |
| [assess_tracking_nonregression.py](../../scripts/hoi/assess_tracking_nonregression.py) | 固定评价、打分、临时干预或离线渲染；不属于日常 play 必需代码 |
| [asset_common.py](../../scripts/hoi/asset_common.py) | 数据/静态资产准备或源资产检查；已加工数据运行时不用 |
| [audit_behavior_teacher.py](../../scripts/hoi/audit_behavior_teacher.py) | 诊断、校准、对照或验证；移出运行包 |
| [audit_contact.py](../../scripts/hoi/audit_contact.py) | 诊断、校准、对照或验证；移出运行包 |
| [audit_finite_value_bound.py](../../scripts/hoi/audit_finite_value_bound.py) | 诊断、校准、对照或验证；移出运行包 |
| [audit_internal.py](../../scripts/hoi/audit_internal.py) | 诊断、校准、对照或验证；移出运行包 |
| [audit_npz.py](../../scripts/hoi/audit_npz.py) | 诊断、校准、对照或验证；移出运行包 |
| [audit_observation_checkpoint.py](../../scripts/hoi/audit_observation_checkpoint.py) | 诊断、校准、对照或验证；移出运行包 |
| [audit_p7_preflight.py](../../scripts/hoi/audit_p7_preflight.py) | 诊断、校准、对照或验证；移出运行包 |
| [audit_p7_resets.py](../../scripts/hoi/audit_p7_resets.py) | 诊断、校准、对照或验证；移出运行包 |
| [audit_proximity_reward.py](../../scripts/hoi/audit_proximity_reward.py) | 诊断、校准、对照或验证；移出运行包 |
| [audit_robot.py](../../scripts/hoi/audit_robot.py) | 诊断、校准、对照或验证；移出运行包 |
| [audit_support.py](../../scripts/hoi/audit_support.py) | 诊断、校准、对照或验证；移出运行包 |
| [audit_training_checkpoint.py](../../scripts/hoi/audit_training_checkpoint.py) | 诊断、校准、对照或验证；移出运行包 |
| [audit_wm_failure_coverage.py](../../scripts/hoi/audit_wm_failure_coverage.py) | 诊断、校准、对照或验证；移出运行包 |
| [baseline.py](../../scripts/hoi/baseline.py) | 实验源码/权重归档和输入基线；开发研究工具 |
| [build_manifest.py](../../scripts/hoi/build_manifest.py) | 数据/静态资产准备或源资产检查；已加工数据运行时不用 |
| [calibrate_behavior_anchor.py](../../scripts/hoi/calibrate_behavior_anchor.py) | 诊断、校准、对照或验证；移出运行包 |
| [calibrate_contacts.py](../../scripts/hoi/calibrate_contacts.py) | 诊断、校准、对照或验证；移出运行包 |
| [check_continuation_boundary.py](../../scripts/hoi/check_continuation_boundary.py) | 诊断、校准、对照或验证；移出运行包 |
| [check_event_boundary.py](../../scripts/hoi/check_event_boundary.py) | 诊断、校准、对照或验证；移出运行包 |
| [collect_p3_diagnostic.py](../../scripts/hoi/collect_p3_diagnostic.py) | 已退役的 P3 实验入口；不用于默认训练 |
| [compare_box_ballistic.py](../../scripts/hoi/compare_box_ballistic.py) | 诊断、校准、对照或验证；移出运行包 |
| [compare_continuation_audit.py](../../scripts/hoi/compare_continuation_audit.py) | 诊断、校准、对照或验证；移出运行包 |
| [compare_robot_only_geometry.py](../../scripts/hoi/compare_robot_only_geometry.py) | 诊断、校准、对照或验证；移出运行包 |
| [compare_training_checkpoints.py](../../scripts/hoi/compare_training_checkpoints.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_actor_gradient_sources.py](../../scripts/hoi/diagnose_actor_gradient_sources.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_critic_checkpoint.py](../../scripts/hoi/diagnose_critic_checkpoint.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_force_replay.py](../../scripts/hoi/diagnose_force_replay.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_placement.py](../../scripts/hoi/diagnose_placement.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_reset_dynamics.py](../../scripts/hoi/diagnose_reset_dynamics.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_reward_balance.py](../../scripts/hoi/diagnose_reward_balance.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_robot_actor_in_hoi.py](../../scripts/hoi/diagnose_robot_actor_in_hoi.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_robot_only_play.py](../../scripts/hoi/diagnose_robot_only_play.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_sampling_variance.py](../../scripts/hoi/diagnose_sampling_variance.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_support_context.py](../../scripts/hoi/diagnose_support_context.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_tracking_convergence.py](../../scripts/hoi/diagnose_tracking_convergence.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_tracking_signal.py](../../scripts/hoi/diagnose_tracking_signal.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_value_feedback.py](../../scripts/hoi/diagnose_value_feedback.py) | 诊断、校准、对照或验证；移出运行包 |
| [diagnose_wm_reproduction.py](../../scripts/hoi/diagnose_wm_reproduction.py) | 诊断、校准、对照或验证；移出运行包 |
| [evaluate_suite.py](../../scripts/hoi/evaluate_suite.py) | 固定评价、打分、临时干预或离线渲染；不属于日常 play 必需代码 |
| [evaluation_initial_states.py](../../scripts/hoi/evaluation_initial_states.py) | 固定评价、打分、临时干预或离线渲染；不属于日常 play 必需代码 |
| [evaluation_noise_probe.py](../../scripts/hoi/evaluation_noise_probe.py) | 固定评价、打分、临时干预或离线渲染；不属于日常 play 必需代码 |
| [evaluation_weight_probe.py](../../scripts/hoi/evaluation_weight_probe.py) | 固定评价、打分、临时干预或离线渲染；不属于日常 play 必需代码 |
| [extract_native_probe_context.py](../../scripts/hoi/extract_native_probe_context.py) | 记录提取或条件干预研究；移出运行包 |
| [fit_p3_diagnostic.py](../../scripts/hoi/fit_p3_diagnostic.py) | 已退役的 P3 实验入口；不用于默认训练 |
| [fixed_action_response.py](../../scripts/hoi/fixed_action_response.py) | 记录提取或条件干预研究；移出运行包 |
| [fork_screen.py](../../scripts/hoi/fork_screen.py) | 实验候选训练、分段、筛选或队列调度；移出运行包 |
| [freeze_source.py](../../scripts/hoi/freeze_source.py) | 实验源码/权重归档和输入基线；开发研究工具 |
| [inspect_sampling.py](../../scripts/hoi/inspect_sampling.py) | 诊断、校准、对照或验证；移出运行包 |
| [intervene_captured_critic.py](../../scripts/hoi/intervene_captured_critic.py) | 记录提取或条件干预研究；移出运行包 |
| [measure_proximity_scale.py](../../scripts/hoi/measure_proximity_scale.py) | 诊断、校准、对照或验证；移出运行包 |
| [measure_robot_tracking.py](../../scripts/hoi/measure_robot_tracking.py) | 诊断、校准、对照或验证；移出运行包 |
| [p3_common.py](../../scripts/hoi/p3_common.py) | 有界验证/历史审计的入口或共用工具；移出运行包 |
| [p7_readiness.py](../../scripts/hoi/p7_readiness.py) | 有界验证/历史审计的入口或共用工具；移出运行包 |
| [play_checkpoint.py](../../scripts/hoi/play_checkpoint.py) | 当前窗口 play 的源码选择入口；clean 原生播放器可另行替代 |
| [play_policy.py](../../scripts/hoi/play_policy.py) | 重复的 play.main 薄封装，可不保留 |
| [plot_autoresearch.py](../../scripts/hoi/plot_autoresearch.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [plot_contact_return_regression.py](../../scripts/hoi/plot_contact_return_regression.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [plot_critic_lr_comparison.py](../../scripts/hoi/plot_critic_lr_comparison.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [plot_physical_value_tradeoff.py](../../scripts/hoi/plot_physical_value_tradeoff.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [plot_sampled_coverage.py](../../scripts/hoi/plot_sampled_coverage.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [plot_stability_screen.py](../../scripts/hoi/plot_stability_screen.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [plot_training_comparison.py](../../scripts/hoi/plot_training_comparison.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [plot_wm_failure_coverage.py](../../scripts/hoi/plot_wm_failure_coverage.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [plot_wm_failure_windows.py](../../scripts/hoi/plot_wm_failure_windows.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [probe_actor_fixed_continuation.py](../../scripts/hoi/probe_actor_fixed_continuation.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_actor_remaining_return.py](../../scripts/hoi/probe_actor_remaining_return.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_actor_same_start.py](../../scripts/hoi/probe_actor_same_start.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_actor_update_response.py](../../scripts/hoi/probe_actor_update_response.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_bounded_actor_proposal.py](../../scripts/hoi/probe_bounded_actor_proposal.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_contact_reward_directions.py](../../scripts/hoi/probe_contact_reward_directions.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_critic_time_alias.py](../../scripts/hoi/probe_critic_time_alias.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_native_action_response.py](../../scripts/hoi/probe_native_action_response.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_phase_actor_gradients.py](../../scripts/hoi/probe_phase_actor_gradients.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_physical_cache_fit.py](../../scripts/hoi/probe_physical_cache_fit.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_recorded_value_networks.py](../../scripts/hoi/probe_recorded_value_networks.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_stability_models.py](../../scripts/hoi/probe_stability_models.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_teacher_actions.py](../../scripts/hoi/probe_teacher_actions.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_wm_failure_windows.py](../../scripts/hoi/probe_wm_failure_windows.py) | 诊断、校准、对照或验证；移出运行包 |
| [probe_wm_replay_failure_fit.py](../../scripts/hoi/probe_wm_replay_failure_fit.py) | 诊断、校准、对照或验证；移出运行包 |
| [process_reference.py](../../scripts/hoi/process_reference.py) | 数据/静态资产准备或源资产检查；已加工数据运行时不用 |
| [read_usd.py](../../scripts/hoi/read_usd.py) | 数据/静态资产准备或源资产检查；已加工数据运行时不用 |
| [reconcile/common.py](../../scripts/hoi/reconcile/common.py) | 历史资产/几何/动力学审计与复核；移出运行包 |
| [reconcile/decision.py](../../scripts/hoi/reconcile/decision.py) | 历史资产/几何/动力学审计与复核；移出运行包 |
| [reconcile/dynamics.py](../../scripts/hoi/reconcile/dynamics.py) | 历史资产/几何/动力学审计与复核；移出运行包 |
| [reconcile/geometry.py](../../scripts/hoi/reconcile/geometry.py) | 历史资产/几何/动力学审计与复核；移出运行包 |
| [reconcile/plots.py](../../scripts/hoi/reconcile/plots.py) | 历史资产/几何/动力学审计与复核；移出运行包 |
| [reconcile/sensitivity.py](../../scripts/hoi/reconcile/sensitivity.py) | 历史资产/几何/动力学审计与复核；移出运行包 |
| [render_saved_rollout.py](../../scripts/hoi/render_saved_rollout.py) | 固定评价、打分、临时干预或离线渲染；不属于日常 play 必需代码 |
| [replay_reference.py](../../scripts/hoi/replay_reference.py) | reference 查看入口，保留 |
| [resume_segment.py](../../scripts/hoi/resume_segment.py) | 实验候选训练、分段、筛选或队列调度；移出运行包 |
| [run_after_event_capture.py](../../scripts/hoi/run_after_event_capture.py) | 实验候选训练、分段、筛选或队列调度；移出运行包 |
| [run_audit.py](../../scripts/hoi/run_audit.py) | 有界验证/历史审计的入口或共用工具；移出运行包 |
| [run_finite_bound_screen.py](../../scripts/hoi/run_finite_bound_screen.py) | 实验候选训练、分段、筛选或队列调度；移出运行包 |
| [run_source_snapshot.py](../../scripts/hoi/run_source_snapshot.py) | 当前 play 必经兼容入口，同时供实验复用；不能直接删 |
| [score_saved_evaluation.py](../../scripts/hoi/score_saved_evaluation.py) | 固定评价、打分、临时干预或离线渲染；不属于日常 play 必需代码 |
| [stability_screen.py](../../scripts/hoi/stability_screen.py) | 实验候选训练、分段、筛选或队列调度；移出运行包 |
| [summarize_actor_update_response.py](../../scripts/hoi/summarize_actor_update_response.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [summarize_autoresearch.py](../../scripts/hoi/summarize_autoresearch.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [summarize_critic_lr_comparison.py](../../scripts/hoi/summarize_critic_lr_comparison.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [summarize_repo_comparison.py](../../scripts/hoi/summarize_repo_comparison.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [summarize_stability_screen.py](../../scripts/hoi/summarize_stability_screen.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [supervise_candidate.py](../../scripts/hoi/supervise_candidate.py) | 实验候选训练、分段、筛选或队列调度；移出运行包 |
| [teacher_policy_probe.py](../../scripts/hoi/teacher_policy_probe.py) | 固定评价、打分、临时干预或离线渲染；不属于日常 play 必需代码 |
| [tracking_metrics.py](../../scripts/hoi/tracking_metrics.py) | 固定评价、打分、临时干预或离线渲染；不属于日常 play 必需代码 |
| [train_stability_candidate.py](../../scripts/hoi/train_stability_candidate.py) | 实验候选训练、分段、筛选或队列调度；移出运行包 |
| [validate_action_response.py](../../scripts/hoi/validate_action_response.py) | 诊断、校准、对照或验证；移出运行包 |
| [validate_anchor.py](../../scripts/hoi/validate_anchor.py) | 诊断、校准、对照或验证；移出运行包 |
| [validate_p5.py](../../scripts/hoi/validate_p5.py) | 诊断、校准、对照或验证；移出运行包 |
| [validate_reset_source.py](../../scripts/hoi/validate_reset_source.py) | 诊断、校准、对照或验证；移出运行包 |
| [validate_resume_state.py](../../scripts/hoi/validate_resume_state.py) | 诊断、校准、对照或验证；移出运行包 |
| [validate_wm_compile.py](../../scripts/hoi/validate_wm_compile.py) | 诊断、校准、对照或验证；移出运行包 |
| [validate_wm_migration.py](../../scripts/hoi/validate_wm_migration.py) | 诊断、校准、对照或验证；移出运行包 |
| [validation_command.py](../../scripts/hoi/validation_command.py) | 有界验证/历史审计的入口或共用工具；移出运行包 |
| [verify_p3_evidence.py](../../scripts/hoi/verify_p3_evidence.py) | 诊断、校准、对照或验证；移出运行包 |
| [visualize_audit.py](../../scripts/hoi/visualize_audit.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [visualize_support.py](../../scripts/hoi/visualize_support.py) | 实验结果汇总、绘图或可视化；移出运行包 |
| [watch_event_capture.py](../../scripts/hoi/watch_event_capture.py) | 实验候选训练、分段、筛选或队列调度；移出运行包 |

## 其他脚本、测试和配置

| 文件/目录 | 与 clean HOI 的关系 |
|---|---|
| `configs/hoi/refined_anchor.sh` | 当前默认训练入口；保留或合并成单一 train.sh |
| `configs/hoi/refined_full.sh` | 当前 anchor 脚本实际委托它；合并入口前不能删 |
| `configs/hoi/play_policy.sh` | 当前窗口播放的 GL 环境和入口封装 |
| `configs/hoi/critic_lr_validation.sh` | 历史学习率实验，不是默认训练依赖 |
| `configs/hoi/refined_anchor_scratch.json` | 上一轮归档快照；运行入口不读取 |
| `tests/` | 89 个 Python 文件（含 fixture）及浏览器测试脚本；均不属于运行包，本次未执行 |
| [scripts/bench_imagination.py](../../scripts/bench_imagination.py) | Robot 播放/benchmark/性能诊断或评估工具；非本次 HOI 入口 |
| [scripts/bench_sim_speed.py](../../scripts/bench_sim_speed.py) | Robot 播放/benchmark/性能诊断或评估工具；非本次 HOI 入口 |
| [scripts/data/build_library.py](../../scripts/data/build_library.py) | Robot 数据准备；不用于已有 refined HOI reference 的运行 |
| [scripts/data/csv_to_npz_batch.py](../../scripts/data/csv_to_npz_batch.py) | Robot 数据准备；不用于已有 refined HOI reference 的运行 |
| [scripts/data/filter_bones_seed.py](../../scripts/data/filter_bones_seed.py) | Robot 数据准备；不用于已有 refined HOI reference 的运行 |
| [scripts/diag_drift.py](../../scripts/diag_drift.py) | Robot 播放/benchmark/性能诊断或评估工具；非本次 HOI 入口 |
| [scripts/eval_benchmark.py](../../scripts/eval_benchmark.py) | Robot 播放/benchmark/性能诊断或评估工具；非本次 HOI 入口 |
| [scripts/eval_push.py](../../scripts/eval_push.py) | Robot 播放/benchmark/性能诊断或评估工具；非本次 HOI 入口 |
| [scripts/media/record_rollout.py](../../scripts/media/record_rollout.py) | 额外录制/导出工具；三条核心路径不依赖 |
| [scripts/media/render_rollout.py](../../scripts/media/render_rollout.py) | 额外录制/导出工具；三条核心路径不依赖 |
| [scripts/merge_benchmark_shards.py](../../scripts/merge_benchmark_shards.py) | Robot 播放/benchmark/性能诊断或评估工具；非本次 HOI 入口 |
| [scripts/play.py](../../scripts/play.py) | Robot 播放/benchmark/性能诊断或评估工具；非本次 HOI 入口 |
| [scripts/pull_and_eval.sh](../../scripts/pull_and_eval.sh) | Robot 播放/benchmark/性能诊断或评估工具；非本次 HOI 入口 |
| [scripts/tb_tail.py](../../scripts/tb_tail.py) | 可选 TensorBoard 日志查看工具 |

## docs/outputs 中的实验代码

研究代码不只在 scripts。以下是额外枚举到的 4 个 docs 脚本与 81 个 outputs 代码文件（排除了 `source_*`、`baseline_source` 和 `upstream` 源码归档中的副本）。它们不是默认从零训练的驱动。

### docs

- [docs/hoi/force_contact/p7/autoresearch_20261114/autoresearch.sh](../../docs/hoi/force_contact/p7/autoresearch_20261114/autoresearch.sh)
- [docs/hoi/force_contact/p7/validation_20261114/autoresearch.sh](../../docs/hoi/force_contact/p7/validation_20261114/autoresearch.sh)
- [docs/hoi/force_contact/p7/validation_20261114/critic_lr_comparison/autoresearch.sh](../../docs/hoi/force_contact/p7/validation_20261114/critic_lr_comparison/autoresearch.sh)
- [docs/hoi/force_contact/p7/validation_20261114/repo_comparison/commands.sh](../../docs/hoi/force_contact/p7/validation_20261114/repo_comparison/commands.sh)

### outputs

- [outputs/hoi/anchor_comparison_20261115/analyze.py](../../outputs/hoi/anchor_comparison_20261115/analyze.py)
- [outputs/hoi/contact_supervision/contact_validation/scripts/analyze_p6.py](../../outputs/hoi/contact_supervision/contact_validation/scripts/analyze_p6.py)
- [outputs/hoi/contact_supervision/contact_validation/scripts/box_dynamics.py](../../outputs/hoi/contact_supervision/contact_validation/scripts/box_dynamics.py)
- [outputs/hoi/contact_supervision/contact_validation/scripts/common.py](../../outputs/hoi/contact_supervision/contact_validation/scripts/common.py)
- [outputs/hoi/contact_supervision/contact_validation/scripts/export_commands.py](../../outputs/hoi/contact_supervision/contact_validation/scripts/export_commands.py)
- [outputs/hoi/contact_supervision/contact_validation/scripts/ik_fixture_probe.py](../../outputs/hoi/contact_supervision/contact_validation/scripts/ik_fixture_probe.py)
- [outputs/hoi/contact_supervision/contact_validation/scripts/physical_analysis.py](../../outputs/hoi/contact_supervision/contact_validation/scripts/physical_analysis.py)
- [outputs/hoi/contact_supervision/contact_validation/scripts/run_p6.py](../../outputs/hoi/contact_supervision/contact_validation/scripts/run_p6.py)
- [outputs/hoi/contact_supervision/contact_validation/scripts/verify_evidence.py](../../outputs/hoi/contact_supervision/contact_validation/scripts/verify_evidence.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/analyze_closure.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/analyze_closure.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/audit_details.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/audit_details.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/candidate_models.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/candidate_models.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/closure_common.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/closure_common.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/contact_gpu.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/contact_gpu.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/contact_parameters.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/contact_parameters.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/export_candidate.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/export_candidate.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/export_closure_commands.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/export_closure_commands.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/failure_replay.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/failure_replay.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/fetch_toaster_assets.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/fetch_toaster_assets.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/final_audit.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/final_audit.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/geometry.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/geometry.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/git_review.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/git_review.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/independent_controller.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/independent_controller.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/integrated.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/integrated.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/overflow_audit.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/overflow_audit.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/physical_compare.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/physical_compare.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/replay_geometry.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/replay_geometry.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/solver_diagnosis.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/solver_diagnosis.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/toaster_pairs.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/toaster_pairs.py)
- [outputs/hoi/contact_supervision/p6_closure/scripts/trajectory_ik.py](../../outputs/hoi/contact_supervision/p6_closure/scripts/trajectory_ik.py)
- [outputs/hoi/contact_supervision/p6_closure/solver_guard_01/solver_precision_guard.py](../../outputs/hoi/contact_supervision/p6_closure/solver_guard_01/solver_precision_guard.py)
- [outputs/hoi/contact_supervision/p6_closure/solver_trace_01/solver_instrumented.py](../../outputs/hoi/contact_supervision/p6_closure/solver_trace_01/solver_instrumented.py)
- [outputs/hoi/contact_supervision/p7_0_4/collect_evidence.py](../../outputs/hoi/contact_supervision/p7_0_4/collect_evidence.py)
- [outputs/hoi/contact_supervision/p7_preflight/finalize_integrity.py](../../outputs/hoi/contact_supervision/p7_preflight/finalize_integrity.py)
- [outputs/hoi/contact_supervision/p7_preflight/prepare_review.py](../../outputs/hoi/contact_supervision/p7_preflight/prepare_review.py)
- [outputs/hoi/contact_supervision/p7_readiness/analyze.py](../../outputs/hoi/contact_supervision/p7_readiness/analyze.py)
- [outputs/hoi/contact_supervision/p7_readiness/compiled_step.py](../../outputs/hoi/contact_supervision/p7_readiness/compiled_step.py)
- [outputs/hoi/contact_supervision/p7_readiness/final_verify.py](../../outputs/hoi/contact_supervision/p7_readiness/final_verify.py)
- [outputs/hoi/contact_supervision/p7_readiness/physical_01/source.py](../../outputs/hoi/contact_supervision/p7_readiness/physical_01/source.py)
- [outputs/hoi/contact_supervision/p7_readiness/physical_02/source.py](../../outputs/hoi/contact_supervision/p7_readiness/physical_02/source.py)
- [outputs/hoi/contact_supervision/p7_readiness/physical_03/source.py](../../outputs/hoi/contact_supervision/p7_readiness/physical_03/source.py)
- [outputs/hoi/contact_supervision/p7_readiness/physical_final/source.py](../../outputs/hoi/contact_supervision/p7_readiness/physical_final/source.py)
- [outputs/hoi/contact_supervision/p7_readiness/static_audit.py](../../outputs/hoi/contact_supervision/p7_readiness/static_audit.py)
- [outputs/hoi/diagnosis_20261115/analyze_evidence.py](../../outputs/hoi/diagnosis_20261115/analyze_evidence.py)
- [outputs/hoi/diagnosis_20261115/audit_context.py](../../outputs/hoi/diagnosis_20261115/audit_context.py)
- [outputs/hoi/late_collapse_20261116/analyze_logs.py](../../outputs/hoi/late_collapse_20261116/analyze_logs.py)
- [outputs/hoi/late_collapse_20261116/checkpoint_stats.py](../../outputs/hoi/late_collapse_20261116/checkpoint_stats.py)
- [outputs/hoi/late_collapse_20261116/frozen_compare.py](../../outputs/hoi/late_collapse_20261116/frozen_compare.py)
- [outputs/hoi/late_collapse_20261116/repeat_ranking.py](../../outputs/hoi/late_collapse_20261116/repeat_ranking.py)
- [outputs/hoi/late_collapse_20261116/summarize_evaluations.py](../../outputs/hoi/late_collapse_20261116/summarize_evaluations.py)
- [outputs/hoi/stability_20261116/audit_support_size_saved_poses.py](../../outputs/hoi/stability_20261116/audit_support_size_saved_poses.py)
- [outputs/hoi/stability_20261116/autoresearch.sh](../../outputs/hoi/stability_20261116/autoresearch.sh)
- [outputs/hoi/stability_20261116/complete_s3_screen.py](../../outputs/hoi/stability_20261116/complete_s3_screen.py)
- [outputs/hoi/stability_20261116/finish_candidate_screen.py](../../outputs/hoi/stability_20261116/finish_candidate_screen.py)
- [outputs/hoi/stability_20261116/finish_physical_mc_screen.py](../../outputs/hoi/stability_20261116/finish_physical_mc_screen.py)
- [outputs/hoi/stability_20261116/finish_target_value_checks.py](../../outputs/hoi/stability_20261116/finish_target_value_checks.py)
- [outputs/hoi/stability_20261116/finish_v3_time_screen.py](../../outputs/hoi/stability_20261116/finish_v3_time_screen.py)
- [outputs/hoi/stability_20261116/finish_w1_reliability.py](../../outputs/hoi/stability_20261116/finish_w1_reliability.py)
- [outputs/hoi/stability_20261116/queue_c1_screen.py](../../outputs/hoi/stability_20261116/queue_c1_screen.py)
- [outputs/hoi/stability_20261116/queue_continuation_audit.py](../../outputs/hoi/stability_20261116/queue_continuation_audit.py)
- [outputs/hoi/stability_20261116/queue_physical_critic_screen.py](../../outputs/hoi/stability_20261116/queue_physical_critic_screen.py)
- [outputs/hoi/stability_20261116/recover_c1_reporting.py](../../outputs/hoi/stability_20261116/recover_c1_reporting.py)
- [outputs/hoi/stability_20261116/repeat_c1f.py](../../outputs/hoi/stability_20261116/repeat_c1f.py)
- [outputs/hoi/stability_20261116/repeat_c2f.py](../../outputs/hoi/stability_20261116/repeat_c2f.py)
- [outputs/hoi/stability_20261116/repeat_s2_screen.py](../../outputs/hoi/stability_20261116/repeat_s2_screen.py)
- [outputs/hoi/stability_20261116/repeat_s2f_early.py](../../outputs/hoi/stability_20261116/repeat_s2f_early.py)
- [outputs/hoi/stability_20261116/run_actor_step_evaluations.py](../../outputs/hoi/stability_20261116/run_actor_step_evaluations.py)
- [outputs/hoi/stability_20261116/run_fixed_wm_window_comparison.py](../../outputs/hoi/stability_20261116/run_fixed_wm_window_comparison.py)
- [outputs/hoi/stability_20261116/run_noise_diagnostic.py](../../outputs/hoi/stability_20261116/run_noise_diagnostic.py)
- [outputs/hoi/stability_20261116/summarize_noise_diagnostic.py](../../outputs/hoi/stability_20261116/summarize_noise_diagnostic.py)
- [outputs/hoi/stability_20261116/supplement_mc_precision_screen.py](../../outputs/hoi/stability_20261116/supplement_mc_precision_screen.py)
- [outputs/hoi/stability_20261117/discount_screen/assess_results.py](../../outputs/hoi/stability_20261117/discount_screen/assess_results.py)
- [outputs/hoi/stability_20261117/discount_screen/audit_observed_returns.py](../../outputs/hoi/stability_20261117/discount_screen/audit_observed_returns.py)
- [outputs/hoi/stability_20261117/finite_bound_screen/assess_results.py](../../outputs/hoi/stability_20261117/finite_bound_screen/assess_results.py)
- [outputs/hoi/stability_20261117/r2e/postprocess/analyze_captured_event.py](../../outputs/hoi/stability_20261117/r2e/postprocess/analyze_captured_event.py)
- [outputs/hoi/stability_20261117/r2e/postprocess/intervene_captured_critic.py](../../outputs/hoi/stability_20261117/r2e/postprocess/intervene_captured_critic.py)
- [outputs/hoi/stability_20261117/research/official_source_readonly/learners/learner_utils.py](../../outputs/hoi/stability_20261117/research/official_source_readonly/learners/learner_utils.py)
- [outputs/hoi/stability_20261117/research/official_source_readonly/learners/policy_learner.py](../../outputs/hoi/stability_20261117/research/official_source_readonly/learners/policy_learner.py)
- [outputs/hoi/stability_20261117/research/official_source_readonly/models.py](../../outputs/hoi/stability_20261117/research/official_source_readonly/models.py)
- [outputs/hoi/stability_20261117/research/official_source_readonly/runners/run_config.py](../../outputs/hoi/stability_20261117/research/official_source_readonly/runners/run_config.py)
- [outputs/hoi/stability_20261117/research/official_source_readonly/runners/supermimic_runner.py](../../outputs/hoi/stability_20261117/research/official_source_readonly/runners/supermimic_runner.py)

`outputs/hoi/stability_*/source_*`、`baseline_source` 属于版本快照；`upstream` 与 `research/official_source_readonly` 属于来源审计副本。默认从零训练不从这些目录导入，历史 play 则可能由 resolver 明确选中匹配快照。尤其不能把 baseline_source 连同普通实验输出一并删除。

## 清理边界与推荐顺序

1. 确立一个正式 `train`、一个纯 Actor `play`、一个 `view_reference` 入口；保留当前 anchor 算法和物理行为。
2. 将 reference/资产 profile 常量移到轻量模块，避免 viewer 导入 training_config；抽出 G1 loader 和 Robot 常量。
3. 把 13 个实验模块及其配置/分支移到 experiments，完整保留历史研究源码；默认算法不引入 teacher、MC、target、time 或 value-bound。
4. 把几何、接触、WM 预测、异常事件的证据采集移到 diagnostics，保留普通训练标量、checkpoint 与基础数值检查。
5. 将实际物理参数和 reference 放入明确的数据目录，去掉对研究计划、诊断 calibration 和整个实验目录的隐式要求。
6. 单独处理旧 checkpoint 的版本兼容。尤其 anchor_v1 仍需 baseline_source，full_v3 的 resolver 问题需恢复匹配源码或明确迁移。

目标布局可以是 `src/`（运行）、`data/`（动作/物理资产）、`configs/hoi/`（三个简洁入口）、
`experiments/`（候选与队列）、`tools/diagnostics/`（审计/评价）、`legacy_sources/`（旧模型兼容）。
这是后续重构建议，本次没有创建这套新目录，也没有执行移动或删除。

