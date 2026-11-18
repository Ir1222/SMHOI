# HOI 默认训练配置核对（2026-11-18）

用户确认：采用 `hoi_refined_anchor_v1` 的结构和超参数，启用 anchor 位姿反馈，
以后默认从零训练。历史最佳模型的登记不因这次默认入口修改而改变；
这次没有执行新的长训练或证明从零训练的任务效果。

## 启动与完整配置

在仓库根目录运行，使用尚不存在的运行名：

```bash
bash configs/hoi/refined_anchor.sh hoi_anchor_scratch_001
```

裸 HOI 命令的默认值也已同步，例如：

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl \
  .venv/bin/python -m supermimic.hoi.train --run-name hoi_anchor_scratch_002
```

完整默认快照：[refined_anchor_scratch.json](../../configs/hoi/refined_anchor_scratch.json)。
此 JSON 是归档和回归检查依据，不是另一个自动加载的配置入口。
参数的实际入口是 [HOITrainConfig](../../src/supermimic/hoi/training_config.py)。
`resume`、`initialize_from`、`initialize_anchor_from`、`fork_from`、`initial_wm`
均为 `null`；没有隐式查找“最新 checkpoint”。
显式传入初始化或续训参数仍可选择相应功能。

WM、Actor、Critic 创建随机权重，新建三套 Adam、Replay、采样器与计数器。
在线采集达到 warmup 和数据门槛后执行 200 次 WM-only update，随后进入 WM/Actor/Critic 交替训练。
200 次 WM update 各含 10 个 batch，即启动阶段共 2000 次 WM Adam step。
仍需 reference 和物理资产，但无需其他训练产生的权重。
这里“从 0”指训练权重及计数从零开始；return sampler 仍从多个参考帧重置，
不是把所有 episode 固定在 frame 0。

## 两次历史运行的全部差异

逐字段核对的来源：

- [anchor_v1/config.json](../../logs/hoi_refined_anchor_v1/config.json)
- [full_v3_continue/config.json](../../logs/hoi_refined_full_v3_continue/config.json)
- [anchor_v1/initialization.json](../../logs/hoi_refined_anchor_v1/initialization.json)
- 两个目录中的 `identity.json`、`startup.json`、`updates.json`、`learning.jsonl`。

保存的 config.json 仅以下五个字段不同；其余字段完全一致：

| 字段 | full_v3_continue | anchor_v1 |
|---|---|---|
| `run_name` | `hoi_refined_full_v3_continue` | `hoi_refined_anchor_v1` |
| `env.anchor_obs` | false | true |
| `policy_trainer.anchor_obs` | false | true |
| `resume` | `logs/hoi_autoresearch_20261114/originalrates4096_h16_final/hoi_0007000.pt` | null |
| `initialize_from` | 旧配置尚无此字段 | `logs/hoi_refined_full_v3_continue/hoi_0018350.pt` |

两个 anchor 开关对应同一个功能；配置校验会将环境开关同步给想象训练。
Anchor 是当前参考 torso 相对实际 torso 的位置 3 维与旋转表示 6 维，
直接进入 Actor decoder，并进入 Critic；没有新增奖励或改变 WM 结构。

| 实际维数 | full_v3 | anchor_v1 / 新默认 |
|---|---:|---:|
| Actor observation | 1080 | 1080 |
| HOI goal | 830 | 839 |
| Robot motion encoder 输入 | 680 | 680 |
| Actor decoder 输入 | 1058 | 1067 |
| Critic 输入 | 1015 | 1024 |
| WM 输入 / 残差输出 | 166 / 82 | 166 / 82 |
| Action | 29 | 29 |

`policy.goal_dim=680` 是 Robot encoder 字段，不是整个 HOI goal 的宽度。
Actor robot encoder/decoder 隐藏层均为 2048/1024/512/256，robot latent 为 32；
object history encoder 为 150→128→64，object goal encoder 为 150→128→64→32；
Critic 隐藏层为 256/128；WM 隐藏层为 2048×3，termination head 为 64/64。

`full_v3_continue` 从 7000 步完整续训，继承模型、优化器、Replay、采样器、RNG 和日程；
最终 18350 步，累计 Actor 更新 7124 次，其中本段新增 4540 次。
`anchor_v1` 迁移该 18350 模型的 WM/Actor/Critic 权重，新增 anchor 权重列置零以保留迁移时的旧函数；
优化器、Replay、采样器、RNG、日程和启动阶段重新建立。
它最终 10150 步，新增 Actor 更新 3844 次；不是独立从随机权重训练出的模型。
新默认直接随机初始化完整 anchor 网络，不执行旧函数保留的零列迁移。

两个 identity 的顶层差异只有 `code_sha256` 与 `policy_schema`。
Reference、Robot、Box、支撑台、接触目标、native model 和依赖版本一致。

## 共有参数与隐式设置

| 类别 | 两次运行与新默认 |
|---|---|
| 执行 | seed 0，cuda:0，单进程 alternating |
| 数据 | 同一个 840 帧 refined reference；继承的 `data.npz_dir` 不用于 HOI 数据加载 |
| 环境 | 4096；episode 上限 16.8 秒；每环境 Replay 256 行 |
| 噪声 | 物理动作 std 0.1；观测、reset 噪声、domain randomization 均关闭 |
| 历史/未来 | 10 / 10 |
| WM | window 8，batch 2048，每 update 10 batches，LR 2e-4，grad norm clip 1 |
| Actor | batch 4096，horizon 16，LR 2e-4，Adam betas=(0.9,0.95)，grad norm 1 / value 0.1 |
| Critic | LR 2e-4，5 epochs × 4 minibatches，γ=0.99，λ=0.95，grad norm clip 1 |
| 优化器 | Adam；WM/Critic betas=(0.9,0.999)，weight decay 0 |
| 启动 | warmup 40；WM-only 200；有效窗口/策略起点各至少 32；等待上限 2000 iterations |
| 更新比例 | 每向量环境步累计 0.4 次 update；启动后每 WM update 对应 1 次 policy update |
| 日程 | 总上限 320000；余弦衰减前 250000 步至初始 LR 的 0.03，即 6e-6 |
| 停止/保存 | 单次最多 3 小时；日志每 50 步；checkpoint 每 5000 步及正常结束 |
| 编译 | WM/想象路径 compile=null；物理仿真仍使用 Warp GPU graph |
| Return sampler | uniform/hard/memory = 0.5/0.4/0.1；temp 25；EMA 0.05；memory alpha 0.01；bin 50 帧；Gmax 18 |
| 物理 | refined-single-body；物理 dt .005、decimation 4、控制 dt .02；solver 50、line search 20 |
| Box | 2 kg；几何全尺寸 .18×.34×.27 m；摩擦 [1,.005,.0001] |
| 支撑台 | 几何全尺寸 .20×.20×.04 m |

Box position/orientation/linear/angular velocity 的 sigmas=[.2,.4,1,2]、weights=[1,1,.5,.5]；
proximity sigma_pos=.05、beta_c=1、dt=.02。Robot 奖励沿用原定义。
WM Robot/Object loss 权重均为 1，support context 开启。
没有单独的 force reward、成功奖励或箱子最低高度终止（`box_min_height=null`）。
完整归一化数组和其他字段见 JSON 快照。

`max_hours=3` 是本次运行的停止预算，不会把学习率衰减压缩到 3 小时，
也不表示 3 小时内能完成 320000 步或达到历史效果。

## 相对“原始配置”的两种比较

对比修改前的裸 HOI 默认值（不是大规模启动脚本）：

| 项目 | 旧 HOI 默认 | 新默认 |
|---|---:|---:|
| 并行环境 | 64 | 4096 |
| WM batch | 256 | 2048 |
| Actor batch | 256 | 4096 |
| Horizon | 32 | 16 |
| WM-only updates | 50 | 200 |
| Anchor | false | true |
| 保存间隔 | 4000 | 5000 |
| 时间上限 | 无 | 3 小时 |

对比实际原 Robot 训练文件
`/home/han/pyx/SuperMimic-Reproduced/logs/hdmi_robot_only/config.json`（本次已直接读取）：

| 项目 | 原 Robot 运行 | HOI 两次运行 / 新默认 |
|---|---|---|
| 环境 / WM batch / Actor batch | 4096 / 2048 / 4096 | 相同 |
| WM / Actor / Critic LR | 均 2e-4 | 相同 |
| UTD / γ / λ | .4 / .99 / .95 | 相同 |
| Episode 上限 | 20 秒 | 16.8 秒 |
| Replay | 1000 | 256 |
| Horizon | 32 | 16 |
| 观测/reset 噪声、domain randomization | 开启 | 关闭 |
| 物理动作噪声 | .1 | 相同 |
| WM/想象 compile | default | null |
| 保存间隔 / 时间上限 | 4000 / 无 | 5000 / 3 小时 |
| 数据与模型 | Robot-only reference、Robot WM/Actor/Critic | refined HOI reference、Joint WM/Actor B/Critic B+ |
| 奖励 | Robot tracking | Robot tracking + Box tracking + proximity |
| Anchor | false | full_v3=false；anchor_v1/新默认=true |

原 Robot 的网络与 HOI 网络并不因为 JSON 中共享了一些 `policy` 字段而相同。
本次只修改 HOI 默认入口，未修改 `TrainConfig` 的 Robot 默认值。

## 源码与效果边界

历史 full_v3 源码哈希为 `7a13581373c85116fd03701fadd5c56c29d573b6d44bfc530f8bceb27fd9ada1`；
历史 anchor_v1 为 `603cc835d265ff7b9db0942c7e8460bcd5d77357640117398b8515d94b4eb0c6`。
本次已验证 `outputs/hoi/stability_20261116/baseline_source` 的 83 个 Python 源文件
聚合哈希仍与历史 anchor 相符。当前工作源码已经包含后续实验功能，因此不是同一源码版本。

新默认没有开启这些实验：stability、target Critic、Critic 剩余时间/时域缩放/价值上界、
coverage、WM failure sampling、physical Critic、frozen starts、behavior teacher 均关闭。
`env.anchor_obs` 是位姿反馈，与 `behavior_anchor` 教师约束不同；后者仍为 0 权重且无 checkpoint。
历史严格续训仍须使用匹配源码，不能把新默认当作旧 checkpoint 的完整续训配置。

新默认与保存的 anchor_v1 所有历史字段逐项比较，仅运行名与 `initialize_from` 不同
（reference 的绝对/相对写法规范化为同一文件）；新增加的实验字段全部保持关闭。
完整默认快照与入口参数通过 CPU 回归检查。
从零训练效果没有被本次配置核对验证；历史较好结果含旧权重贡献，不能直接外推。
