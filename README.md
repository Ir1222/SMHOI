# SMHOI

`main` 是日常使用的 HOI 运行时：从零训练、播放策略、检查策略、查看参考动作。
默认采用选定的 anchor 配置，启用 torso anchor 位姿反馈；不读取其他训练的初始化权重。

## 四个入口

在项目目录中运行（脚本也支持从其他目录调用）：

```bash
# 从零训练，自动建立带时间戳的新日志目录
./configs/hoi/train.sh

# 或指定训练名称
./configs/hoi/train.sh --run-name my_training

# 播放策略：默认打开 MuJoCo 窗口
./configs/hoi/play.sh --ckpt logs/my_training/policy_0005000.pt

# 只检查权重、结构、anchor 开关和训练步数；使用 CPU
./configs/hoi/inspect_policy.sh --ckpt logs/my_training/policy_0005000.pt

# 查看固定的 reference motion：空格播放/暂停，左右键逐帧，R 重置
./configs/hoi/view_reference.sh

# 浏览器查看：http://127.0.0.1:8765
./configs/hoi/view_reference.sh --browser
```

策略播放支持 `--headless`、`--max-steps 839`、`--start-frame 0`，可用 `--output logs/play.json` 保存这一条轨迹的误差。到达参考末帧表示播放完成，不等于搬运任务成功。
策略检查可加 `--evaluate` 做一次物理播放，或 `--export logs/actor.pt` 导出轻量 Actor。
参考查看支持 `--headless --output-dir logs/reference_frames --frames 0 298 839`，加 `--video` 可导出视频（需要 ffmpeg）。

## 默认训练配置

唯一配置来源是 [`training_config.py`](src/supermimic/hoi/training_config.py) 的 dataclass 默认值，没有额外 JSON 覆盖层。

| 项目 | 默认值 |
|---|---|
| 初始化 | 从零，`resume=None` |
| Anchor 位姿反馈 | 开启，当前参考 torso 相对实际 torso 的位置 3 + 旋转 6 |
| 并行环境 / Replay 容量 | 4096 / 每环境 256 行 |
| WM batch / 每次更新 batches | 2048 / 10 |
| Policy batch / 想象长度 | 4096 / 16 |
| WM / Actor / Critic 学习率 | 均为 0.0002 |
| Critic epochs / minibatches | 5 / 4 |
| 历史 / 未来参考帧 | 10 / 10 |
| 启动 | 先收集，完成 200 次 WM update，再交替训练 |
| UTD / 收集 warmup | 0.4 / 40 步 |
| 总迭代上限 / 单次时间预算 | 320000 / 3 小时 |
| 保存间隔 | 5000 步，退出时也保存 |
| 物理步长 / 控制步长 | 0.005 / 0.02 秒 |
| 求解器 iterations / line search | 50 / 20，保留精度修正 |
| 参考与场景 | 840 帧、50 Hz refined reference；单刚体 box + 两个固定 support |

`env.anchor_obs` 是训练的唯一 anchor 开关。其他超参数可通过 `--help` 查看并显式覆盖。
`Ctrl+C` / `SIGTERM` 请求在完整训练步结束后保存并退出。日志目录不能复用，避免混淆两次训练。

每次保存生成两个文件：`hoi_XXXXXXX.pt` 包含完整训练状态；`policy_XXXXXXX.pt` 约 35 MB，仅含播放需要的 Actor 权重及其运行契约。

继续同一配置的 clean 训练时，显式指定完整断点；修改过的超参数也需保持一致：

```bash
./configs/hoi/train.sh --run-name my_training_continue --resume logs/my_training/hoi_0005000.pt
```

恢复会检查代码、配置、依赖和物理模型，并恢复优化器、Replay、采样器、仿真工作区和随机数状态。后续 GPU 计算不承诺逐位一致。

## 原有策略与研究分支

两个已有策略可以直接在 main 播放：

```bash
./configs/hoi/play.sh --ckpt logs/hoi_refined_anchor_v1/hoi_0010150.pt
./configs/hoi/play.sh --ckpt logs/hoi_refined_full_v3_continue/hoi_0018350.pt
```

加载器识别各自的 anchor / no-anchor 特征契约，并核对权重和原场景身份。这是旧 Actor 在 clean 运行时的推理兼容；旧完整训练断点继续训练仍使用研究分支。clean 默认训练不支持 weights-only initialize 或 experiment fork。

| 分支 | 本机目录 | 用途 |
|---|---|---|
| `main` | `/home/han/pyx/SMHOI` | 日常四个入口 |
| `research/archive-20261118` | `/home/han/pyx/SMHOI-research` | 原有测试、实验、诊断、auto research、历史输出及源代码快照 |

两个目录是 Git worktree，不必来回切换当前目录的分支。研究分支以归档提交 `bd1eb15` 为基础；历史 `outputs/` 已移至研究目录，原训练 `logs/` 保留在主目录，研究目录通过软链接访问同一份日志。

研究目录共享现有 Python 环境，运行时明确选择其源码：

```bash
cd /home/han/pyx/SMHOI-research
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# 随后运行该分支原有脚本；新实验使用新的 run-name。
```

以后实验在研究目录工作；确认有效后，仅将需要的运行时改动移入 main。不要直接把整个研究分支合并回 main，否则会带回测试和历史产物。

## 代码与资源

- `src/supermimic/hoi/`：四个入口、HOI 模型、特征、奖励、环境桥接、断点和查看器。
- `src/supermimic/{training,imagination,world_model,policy}/`：复用的训练循环、可微 rollout、网络和优化器实现。
- `src/supermimic/{envs,data,kinematics}/`：原生仿真动作、参考采样、Replay 与运动学。
- `assets/hoi/`：运行时必需的 `reference.npz`、数组校验清单和固定 `scene.json`。这三个文件参与真实训练/播放，不是实验配置副本。
- `configs/hoi/`：四个 shell 入口；`logs/`：本地运行产物，Git 忽略。

测试、研究报告、诊断扫描、接触力标签导出、迁移初始化及 auto research 脚本不在 main 的运行文件中。训练仍保留必要的 loss/return 日志、有限数检查和求解器溢出检查。

## 环境

Linux、Python 3.12、NVIDIA CUDA 环境；现有 `.venv` 可直接使用。新环境按锁文件安装：

```bash
uv sync --locked
```

安装后也可使用 `smHOI-train` / `smHOI-track`、`smHOI-play`、`smHOI-inspect`、`smHOI-reference`。shell 入口默认使用本项目 `.venv/bin/python`，可通过 `SMHOI_PYTHON` 指定其他解释器。场景绑定的 G1 和 MuJoCo Warp 版本由运行时校验。
