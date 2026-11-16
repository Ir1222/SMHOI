# 当前最优 HOI 训练配置

确认日期：2026-11-16。用户根据实际播放表现，将 **`hoi_refined_anchor_v2_6h_continuous` 的参数、网络配置与初始化方案列为当前最优解**，作为后续实验的对照基线。

本版本为：**旧 HOI 18350 权重迁移 + 当前帧 anchor 位姿反馈 + 4096 环境 + 最多 6 小时在线交替训练**。重点保留 `hoi_0005000.pt` 和 `hoi_0010000.pt`；本次确认针对训练配置，尚未在这两个 checkpoint 中指定唯一最佳模型。最终保存点 19600 不自动代表最佳效果。

## 文件位置与配置快照

本 README 位于仓库根目录下 `docs/hoi/best_known_20261116/README.md`。所有命令均在 `/home/han/pyx/SMHOI` 下执行。

| 文件 | 内容 |
|---|---|
| [config.json](config.json) | 本次保存的完整训练配置，逐字节复制 |
| [identity.json](identity.json) | 本次源码、参考动作、物理资产、依赖版本及特征布局身份，逐字节复制 |
| [initialization.json](initialization.json) | 权重来源、迁移规则及重新初始化的状态，逐字节复制 |
| [provenance.json](provenance.json) | 归档文件指纹、源码逐文件指纹、脚本原文、checkpoint 指纹来源和播放摘要 |
| [原始运行目录](../../../logs/hoi_refined_anchor_v2_6h_continuous/) | 完整 checkpoint、训练日志与 TensorBoard 数据 |

配置快照可以独立查阅；训练仍需原始参考、物理资产和初始化 checkpoint。大型 `.pt` 文件保留在原运行目录，没有在文档目录重复存储。

## 复现训练命令

与原运行配置等价的命令如下。原运行目录已存在，下面使用新的运行名；除运行名外，参数与归档配置一致。

```bash
cd /home/han/pyx/SMHOI

bash configs/hoi/refined_anchor.sh hoi_refined_anchor_v2_6h_reproduce \
  --initialize-from logs/hoi_refined_full_v3_continue/hoi_0018350.pt \
  --schedule.max-hours 6
```

脚本使用项目 `.venv/bin/python`，清除 `PYTHONPATH`，设置 `OMP_NUM_THREADS=1`、`MUJOCO_GL=egl`。终端显示 `(base)` 不改变该解释器选择。

展开脚本后的等价命令：

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl \
  .venv/bin/python -m supermimic.hoi.train \
  --run-name hoi_refined_anchor_v2_6h_reproduce \
  --log-root logs --seed 0 --device cuda:0 \
  --profile refined-single-body --execution alternating \
  --solver-iterations 50 \
  --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz \
  --initialize-from logs/hoi_refined_full_v3_continue/hoi_0018350.pt \
  --env.num-envs 4096 --env.sampling-mode return --env.replay-capacity 256 \
  --env.anchor-obs \
  --schedule.total-iterations 320000 --schedule.max-hours 6 \
  --schedule.updates-per-env-step 0.4 --schedule.warmup-iterations 40 \
  --startup.wm-only-updates 200 --startup.min-windows 32 \
  --startup.min-policy-starts 32 --startup.max-collect-iterations 2000 \
  --wm-trainer.batch-size 2048 --wm-trainer.batches-per-update 10 \
  --wm-trainer.lr 2e-4 \
  --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 \
  --policy-trainer.lr 2e-4 --policy-trainer.critic-lr 2e-4 \
  --schedule.log-interval 50 --schedule.checkpoint-interval 5000
```

未显式列出的参数以本目录 `config.json` 及下方完整 JSON 为准。两种命令均在归档时通过配置解析核对；这只验证配置一致，不保证不同训练运行逐步数值相同。脚本入口：[refined_anchor.sh](../../../configs/hoi/refined_anchor.sh)、[refined_full.sh](../../../configs/hoi/refined_full.sh)。

## 相对普通训练的变化

以 `bash configs/hoi/refined_full.sh RUN_NAME` 为普通命令：

| 项目 | 普通脚本 | 当前最优配置 |
|---|---|---|
| Anchor | false | true；真实环境和想象训练同步启用 |
| 初始化 | 随机初始化 | 从旧 HOI 18350 迁移 WM、Actor、Critic 权重 |
| 单次时间预算 | 3 小时 | 6 小时 |

以裸命令 `python -m supermimic.hoi.train` 的默认配置为参照，脚本还将并行环境从 64 调到 4096、WM batch 从 256 调到 2048、Actor batch 从 256 调到 4096、想象 horizon 从 32 调到 16、WM-only 更新从 50 调到 200、保存间隔从 4000 调到 5000，并加入时间上限。

与 `hoi_refined_anchor_v1` 逐字段比较，**仅运行名及 `schedule.max_hours: 3 → 6` 不同**；初始化 checkpoint 和记录的训练源码哈希相同。这里的运行名 `v2` 不表示新增了算法或数值稳定性修复。

Anchor 是当前参考 torso 相对实际 torso 的位置 3 维与旋转 6 维，直接输入动作 decoder，并进入 Critic。它提供位置和朝向偏差反馈，绕过旧 motion encoder 的饱和瓶颈。没有另加 yaw 标量、yaw 奖励或 Critic 剩余时间输入。实现契约见 [ANCHOR_IMPLEMENTATION_SPEC.md](../force_contact/p7/ANCHOR_IMPLEMENTATION_SPEC.md)。

## 初始化与实际网络结构

来源：`logs/hoi_refined_full_v3_continue/hoi_0018350.pt`。该来源已有 7124 次 Actor 更新。本次 `resume=null`，属于权重迁移后重新训练：继承 WM、Actor、Critic 权重；新增 anchor 权重列初始化为零；优化器、Replay、采样器、RNG、计数器、学习率日程和启动阶段重新建立。

| 模块 | 实际结构或尺寸 |
|---|---|
| Actor observation | 1080 = Robot history 930 + Object history 150 |
| Actor goal | 839 = Robot future 680 + Anchor 9 + Object future 150 |
| Robot motion encoder | 680 → 2048 → 1024 → 512 → 256 → 32 |
| Object history encoder | 150 → 128 → 64 |
| Object goal encoder | 150 → 128 → 64 → 32 |
| Actor decoder | 1067 → 2048 → 1024 → 512 → 256 → 29 |
| Critic | 1024 → 256 → 128 → 1 |
| Joint WM | 总输入 166，隐藏层 2048 × 3，残差输出 82 |
| WM termination head | 隐藏层 64、64 |
| Actor/Critic 激活 | 隐藏层 SiLU；goal latent 使用 tanh；动作和值输出为线性 |

JSON 中 `policy.goal_dim=680` 对应 Robot motion encoder，不是整个 HOI goal 的维数。`data.npz_dir=data/npz/lafan1` 是继承字段，本次 HOI 实际使用显式绑定的 refined reference。

## 训练参数与隐式默认值

| 项目 | 值 |
|---|---|
| Seed / GPU / 执行方式 | 0 / cuda:0 / 单进程在线 alternating |
| 环境 / episode 上限 | 4096 / 16.8 秒 |
| History / future | 10 / 10 |
| 物理动作噪声 | std 0.1 |
| 观测噪声 / reset 噪声 / domain randomization | 全部关闭 |
| Replay | 每环境 256 行 |
| WM | window 8；batch 2048；每 update 10 batches；初始 LR 2e-4 |
| Actor | batch 4096；horizon 16（0.32 秒）；初始 LR 2e-4 |
| Critic | 初始 LR 2e-4；5 epochs × 4 minibatches；γ 0.99；λ 0.95 |
| 优化器 | 三套 Adam；Actor betas=(0.9,0.95)，WM/Critic=(0.9,0.999) |
| 梯度裁剪 | WM norm 1；Actor norm 1、value 0.1；Critic norm 1 |
| Weight decay | 0 |
| 在线启动 | warmup 40；200 次 WM-only update；有效窗口/策略起点门槛各 32 |
| 更新比例 | 每向量环境步累计 0.4 次 update；每 WM update 对应 1 次策略 update（启动后） |
| 编译 | WM 与想象路径 compile=null；物理仿真仍使用 Warp GPU graph |
| 日志 / checkpoint | 每 50 / 5000 iterations；正常结束保存最终 checkpoint |
| 停止预算 | 最多 6 小时或 320000 iterations，按训练循环检查点停止 |

三套学习率同步按余弦日程衰减：`lr_final_ratio=0.03`、`lr_decay_fraction=0.78125`，在前 250000 iterations 衰减至 `6e-6`。6 小时仅为停止预算，不会压缩学习率日程。第 5000、10000、19600 步学习率约为 `1.99809e-4`、`1.99235e-4`、`1.97073e-4`。

Return sampler：50% uniform、40% hard、10% memory，`softmax_temp=25`、`ema_alpha=0.05`、`memory_alpha=0.01`、`bin_frames=50`、`gamma=0.99`；有效 `G_max=18` 由奖励上界推导，`library_fp16=false`。

**训练从不同参考帧重置。** `reset_frames=[0]` 仅在 `sampling_mode=start` 时使用；本次为 `return`。播放则切换成单环境、frame 0 起步、动作噪声 0。

### 奖励

Box 的 position / orientation / linear velocity / angular velocity 四项采用 `dt × weight × exp(-平方误差 / sigma²)`，sigmas 为 `[0.2,0.4,1,2]`，weights 为 `[1,1,0.5,0.5]`。Proximity 参数为 `sigma_pos=0.05`、`beta_c=1`、`dt=0.02`、`proximity_ablation=null`。

| Robot 奖励项 | std | 权重，乘 dt 前 |
|---|---:|---:|
| 全局根部位置 | 0.3 | 0.5 |
| 全局根部旋转 | 0.4 | 0.5 |
| 身体位置 | 0.3 | 1 |
| 身体旋转 | 0.4 | 1 |
| 身体线速度 | 1 | 1 |
| 身体角速度 | 3.14 | 1 |
| 动作变化平方 | — | -0.1 |
| 关节越界 | — | -2 |

奖励沿用原定义；实际接触力和标签用于诊断，没有新增 force reward、独立成功奖励或放置成功判据。`box_min_height=null`，因此 `clip_end` 本身不代表成功搬运放置。

### 物理与软件环境

| 项目 | 值 |
|---|---|
| Profile / Robot | refined-single-body / 原生 Unitree G1，29 维关节动作 |
| 物理 dt / decimation / 控制 dt | 0.005 秒 / 4 / 0.02 秒 |
| Solver / line search iterations | 50 / 20 |
| 环境间距 | 4 m |
| nconmax / njmax / sensor maxmatch | 256 / 1024 / 64 |
| Box 质量 / 几何全尺寸 | 2 kg / 0.18 × 0.34 × 0.27 m |
| Box 摩擦 | [1,0.005,0.0001] |
| 支撑台几何全尺寸 | 0.20 × 0.20 × 0.04 m |
| torch / numpy | 2.14.1+cu130 / 2.5.4 |
| mjlab | 1.6.0 |
| mujoco / mujoco-warp / warp-lang | 3.16.0 / 3.16.0 / 1.18.0 |

物理资产与接触目标见 [asset_manifest_m6_5.json](../../../data/assets/hdmi_bread_box/asset_manifest_m6_5.json)，箱体 geoms/inertia 由 [single_body.json](../../../outputs/hoi/contact_supervision/p6_closure/candidates/single_body.json) 覆盖；运行时全部身份和 solver 配置在本目录 `identity.json`。

## Checkpoint 与播放

| Checkpoint | 本轮累计 Actor 更新 | 定位 |
|---|---:|---|
| `hoi_0005000.pt` | 1784 | 当前最优配置的重点保留模型 |
| `hoi_0010000.pt` | 3784 | 当前最优配置的重点保留模型 |
| `hoi_0015000.pt` | 5784 | 后期比较模型 |
| `hoi_0019600.pt` | 7624 | 最终保存模型，非自动最佳 |

本次训练最终 iteration=19600；累计 WM optimizer steps=78240、Actor=7624、Critic=152480。checkpoint 名称中的数字是向量环境步，不是 Actor optimizer 更新数。

```bash
bash configs/hoi/play_policy.sh \
  logs/hoi_refined_anchor_v2_6h_continuous/hoi_0005000.pt

bash configs/hoi/play_policy.sh \
  logs/hoi_refined_anchor_v2_6h_continuous/hoi_0010000.pt
```

已有播放记录中，5000 的两次完整播放末尾 Box 误差为 10.90/10.63 cm，高度约 0.655 m；10000 的三次完整播放末尾误差为 6.29/4.77/9.96 cm，高度约 0.655 m。此前审计还记录了一条 10000 的 832 步中断播放出现掉落，当前最优配置不表示每次播放均成功。15000、19600 的已有完整播放末尾误差分别约 0.713 m、2.846 m，后期训练存在退化。

播放摘要与原始记录路径保存在 `provenance.json`。5000 和 10000 的表现不应归因于已训练满 6 小时：它们是该运行早期保存的模型。

## 版本身份与后续比较

归档时当前 `src/supermimic/**/*.py` 的聚合哈希与训练保存身份一致：

```text
603cc835d265ff7b9db0942c7e8460bcd5d77357640117398b8515d94b4eb0c6
```

初始化 checkpoint SHA256：

```text
3f9e57a50ced3d772b2d5d24ec70dd2ec11dd7c2a7520aee8ada3e67cb71f17c
```

Reference SHA256：

```text
f6ba446c16e71ab3cffb09ec015ca9a224305f6ac82d01f3631d4d5990a5b5d7
```

归档当时存在未提交的 anchor 修改。实施稳定性计划时，已经将这份原始源码保存为 Git commit **`1e92dee`**，并逐文件读取该提交验证聚合哈希与上述训练身份一致。可运行的完整源码副本另存于 `outputs/hoi/stability_20261116/baseline_source/`。原播放入口会按 checkpoint 哈希选择并校验这份源码；不会用正在修改的新源码强行载入旧模型。

需要严格使用归档算法源码复现时，将上方展开命令中的 `.venv/bin/python -m supermimic.hoi.train` 换成以下入口，其余参数保持相同：

```bash
.venv/bin/python scripts/hoi/run_source_snapshot.py \
  --source outputs/hoi/stability_20261116/baseline_source \
  --module supermimic.hoi.train
```

后续实验使用新的运行名，并与本配置及 5000/10000 的完整起点播放比较；更换当前最优配置时新增有日期的记录，保留这份基线。

## 完整原始配置

以下 JSON 直接取自本次训练保存的 `config.json`，包括所有默认值与归一化数组；与本目录配置副本完全一致。

```json
{
  "run_name": "hoi_refined_anchor_v2_6h_continuous",
  "log_root": "logs",
  "seed": 0,
  "device": "cuda:0",
  "data": {
    "npz_dir": "data/npz/lafan1",
    "clips": null,
    "limit": null,
    "manifest": null,
    "library": null
  },
  "env": {
    "num_envs": 4096,
    "episode_length_s": 16.8,
    "action_noise_std": 0.1,
    "obs_noise": false,
    "reset_noise": false,
    "domain_randomization": false,
    "sampling_mode": "return",
    "replay_capacity": 256,
    "future_frames": 10,
    "compact_library": false,
    "anchor_obs": true
  },
  "world_model": {
    "hidden": [
      2048,
      2048,
      2048
    ],
    "term_hidden": [
      64,
      64
    ],
    "state_spec": {
      "dt": 0.02,
      "err_scale": [
        0.05,
        0.1,
        0.5,
        1.0,
        0.1,
        2.0
      ],
      "out_scale": [
        0.3,
        0.5,
        2.0,
        0.01,
        0.02,
        0.02
      ],
      "in_scale": [
        1.0,
        1.0,
        1.0,
        2.0,
        1.0,
        5.0
      ],
      "explicit_integration": true,
      "xi_offset": [
        0.75,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      "xi_scale": [
        0.45,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.05,
        0.05,
        0.05
      ]
    },
    "term_loss_weight": 1.0,
    "height_threshold": 0.25,
    "tilt_threshold": 0.8,
    "object_spec": {
      "in_scale": [
        1.0,
        1.0,
        1.0,
        2.0
      ],
      "out_scale": [
        0.3,
        0.5,
        0.01,
        0.02
      ],
      "err_scale": [
        0.05,
        0.1,
        0.5,
        1.0
      ]
    },
    "weights": {
      "robot": 1.0,
      "object": 1.0
    },
    "support_context": true
  },
  "wm_trainer": {
    "window": 8,
    "batches_per_update": 10,
    "batch_size": 2048,
    "lr": 0.0002,
    "grad_clip": 1.0,
    "weight_decay": 0.0,
    "compile": null
  },
  "policy": {
    "encoder_hidden": [
      2048,
      1024,
      512,
      256
    ],
    "decoder_hidden": [
      2048,
      1024,
      512,
      256
    ],
    "latent_dim": 32,
    "history": 10,
    "obs_term_scale": [
      1.0,
      5.0,
      2.0,
      1.0,
      1.0
    ],
    "goal_term_scale": [
      1.0,
      5.0,
      1.0,
      2.0,
      1.0,
      1.0
    ],
    "decoder_last_gain": 0.01,
    "goal_dim": 680
  },
  "critic": {
    "hidden": [
      256,
      128
    ]
  },
  "policy_trainer": {
    "horizon": 16,
    "batch_size": 4096,
    "history": 10,
    "future_frames": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "lr": 0.0002,
    "betas": [
      0.9,
      0.95
    ],
    "grad_clip_norm": 1.0,
    "grad_clip_value": 0.1,
    "critic_lr": 0.0002,
    "critic_grad_clip": 1.0,
    "critic_epochs": 5,
    "critic_minibatches": 4,
    "use_critic": true,
    "obs_noise": false,
    "compile": null,
    "anchor_obs": true
  },
  "schedule": {
    "total_iterations": 320000,
    "updates_per_env_step": 0.4,
    "policy_updates_per_wm_update": 1,
    "warmup_iterations": 40,
    "lr_final_ratio": 0.03,
    "lr_decay_fraction": 0.78125,
    "log_interval": 50,
    "checkpoint_interval": 5000,
    "max_hours": 6.0
  },
  "resume": null,
  "reference": "outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz",
  "profile": "refined-single-body",
  "execution": "alternating",
  "reward": {
    "box_sigmas": [
      0.2,
      0.4,
      1.0,
      2.0
    ],
    "box_weights": [
      1.0,
      1.0,
      0.5,
      0.5
    ],
    "sigma_pos": 0.05,
    "beta_c": 1.0,
    "dt": 0.02,
    "proximity_ablation": null
  },
  "sampler_g_max": null,
  "initial_wm": null,
  "initialize_from": "logs/hoi_refined_full_v3_continue/hoi_0018350.pt",
  "startup": {
    "wm_only_updates": 200,
    "min_windows": 32,
    "min_policy_starts": 32,
    "max_collect_iterations": 2000
  },
  "check_only": false,
  "reset_frames": [
    0
  ],
  "solver_iterations": 50,
  "box_min_height": null
}
```
