# 完整4096条件提议的显存受限复核

现有完整batch预检因与R2-E共用显存而未完成。追加0物理步、最多3个scratch Actor更新的同batch复核：保持原4096 batch、模型、Adam、RNG和数学运算，使用PyTorch save_on_cpu(pin_memory=True)仅将autograd保存的中间激活暂存CPU。逐张量传输不改变训练规则，但不能据此承诺数值逐位等价；仍以相同baseline重复及历史提议最大参数差<=2e-6为门槛。

本次为独立诊断，记录完整身份/源码与scope。不会修改已冻结两支500训练配置，不替代它们的真实任务验证；原队列仍保留GPU空闲后的普通完整batch门槛。
