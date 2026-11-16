# L1：降低Actor基础学习率

与无time、无target的MC候选相比，只将Actor基础LR由2e-4降至5e-5。Critic/WM仍为2e-4，同一原5000完整状态分叉，保留S2、C1和MC权重0.25，500新增Actor更新预算。源代码使用已冻结`source_target_screen`；后续准备的WM失败采样不会进入正在运行的这一组。

## +250，seed0中途回放

完整839帧、任务门槛通过，双手接触召回率98.28%。Root mean/p95 13.30/29.37cm；Box mean/p95/final 5.15/14.08/4.56cm。尾部稳定放置。Box p95仍超过12cm，不能登记最优。附加门槛也未通过：Box方向p95为0.305rad（限0.171），角速度mean/p95为0.230/1.022rad/s（限0.205/0.755）。

Critic实际回报RMSE为3.672，最后50步偏差11.001；当前任务完成不表示价值校准已解决。相比旧MC分支+250的任务退化，这个单次中途结果更好；+500及重复评估仍待完成，不从中间最优点宣称长期稳定。

数据：`l1_c1_mc_fork_seed0_u500/actor_0002034_seed0/evaluation.json`、`l1_mc_u250_secondary.json`、`l1_mc_u250_calibration.json`。视频：`video_l1_mc_u250_seed0/rollout.mp4`，800×600、25fps、421帧、16.84s；来自保存的实际姿态，不是新的物理仿真或额外评估。
