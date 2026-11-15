# Policy窗口GLX修复验证

本机X11桌面`:1`由Intel/Mesa驱动，NVIDIA4090D用于CUDA。系统`glxinfo -B`正常，但同一`.venv`的最小GLFW窗口可复现用户的`No GLXFBConfigs returned`、`Failed to find a suitable GLXFBConfig`。

## 原因

`.venv/bin/python`实际指向`/home/han/miniconda3/bin/python3.12`。直接加载`libGLX_mesa.so.0`得到：

```text
/home/han/miniconda3/bin/../lib/libstdc++.so.6: version `GLIBCXX_3.4.30' not found (required by /lib/x86_64-linux-gnu/libLLVM.so.20.1)
```

单独指定Mesa vendor、软件渲染或系统GLFW都未解决。问题是Mesa厂商库所需C++运行库版本不兼容，导致GLX拿不到窗口配置；不来自checkpoint权重或reset重叠。

## 修改与实测

只新增`configs/hoi/play_policy.sh`，在播放子进程预加载系统`/usr/lib/x86_64-linux-gnu/libstdc++.so.6`，不修改Conda安装、依赖包、训练源码或checkpoint。先用隐藏GLFW窗口验证显示环境，再运行原生产`supermimic.hoi.play`；每次创建独立输出目录。

- 修复后真实窗口创建通过，renderer为`Mesa Intel(R) Graphics (RPL-S)`、OpenGL4.6；实际加载系统`libstdc++.so.6.0.35`。
- 使用18350步checkpoint实际打开MuJoCo窗口；X服务器确认客户端窗口`0x5a0000b`，标题`MuJoCo : mjlab scene`，尺寸1706×960。
- 实际执行839步，正常`clip_end`，退出码0；WM/Actor/Critic optimizer更新均0。播放结果保存在`logs/hoi_policy_play_18350_glxfix/policy_play.json`。
- 本次回报83.1024、Box平均位置误差1.0519m，196个区间测得至少一只手接触。这是seed0的单次GUI播放，不能据此宣称搬运成功，也不与seed2026的固定验证直接混作同条件结果。
- 足底初态重叠12.236mm继续保留为独立诊断。播放结束自动关闭窗口属于原播放程序行为，不是GLX故障。

完整摘要和原始报告哈希见[play_summary.json](play_summary.json)。
