# 待选定初始化方式的P3实验spec

这些文件尚未启动，不是实测结果。等待S2F物理评估和短程GPU续训对照后，选择一种初始化方式，运行该方式下C1、C2；两种方式不能混为单变量比较。

C1/C2均从原5000同一来源重新开始相应配方，不从另一个候选的训练末状态继续。C1只改30%完整起点；C2在此基础上替换余下70%的采样。time、physical、target与LR改动均关闭。

执行一个已选定spec：

```bash
env -u PYTHONPATH .venv/bin/python scripts/hoi/supervise_candidate.py --spec outputs/hoi/stability_20261116/planned_specs/c1_initialize_seed0_u500.json
```

source_sampled_coverage SHA：`dcf5397eae95ac19bbaf6ec1a30b957770694a6d073adacfeb1af0665f46253c`。该源码包括实际WM/Actor批次覆盖诊断。
