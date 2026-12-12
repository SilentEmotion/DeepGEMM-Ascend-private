# URMA Dispatch commit tail 的 16P 验证

2026-12-12，在相同两台 Ascend950DT 节点、每台 8 卡上验证了原始版本和 packet commit tail 版本。两版均通过 16 个 rank 的输出对比，并完成连续调用的性能采集。本次不要求新版本性能优于基线。

| 版本 | 被测提交 |
| --- | --- |
| 基线 | `9c2730099c5ce95548ef617218a0b4bd5b8d26a1` |
| packet commit tail | `3f99d0ad90563b88d0909c475097ad1c503124b1` |

## 测试条件

- 每 rank 1024 个 token，H=5120，I=2304，topk=6，384 个 routed expert，1 个 shared expert；balanced routing，RMSNorm 关闭。
- V0：不设置 POD Union mapping；`dispatch_urma_write=True`、`combine_urma=True`、`low_latency=True`。
- Python 3.11.6、PyTorch 2.14.0+cpu、torch_npu 2.14.0、CANN 9.3.0、driver 25.1.rc5。扩展使用 GCC 13.4.0 编译。
- 初始化、输入和权重准备、对称 buffer、JIT 和加载均在采集前完成。启动前复查全部 16 张卡没有进程占用。
- 采集顺序：AllReduce → 一次 `torch.npu.synchronize()` → 对预分配的 `[20000, 30000]` BF16 张量执行 20 次 `torch.exp(out=...)` → 连续提交 30 次 MegaMoE。调用之间不插入辅助算子、同步或 profiler step。
- 按原始 kernel 记录的时间排序，各 rank 丢弃前 5 次，仅统计后 25 次；每版共 400 个样本。按 kernel 名称和 Task Type 分组，没有把不同或重叠任务相加。
- 启用原生 ClockAlign，校准、定时放行和验证均在连续提交窗口之外。没有为 30 次调用逐次校准或插入 sleep，因此此结果不表示每次 kernel 都经过单独的定时放行。

## Kernel 耗时

单位为 µs；标准差使用 ddof=1。以下均为 `KERNEL_MIX_AIC` 的 task duration，不是端到端时延。

| 版本 | mean | median | min | max | P95 | 标准差 | CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线 | 788.674 | 787.687 | 765.175 | 820.700 | 801.527 | 8.215 | 1.042% |
| packet commit tail | 786.830 | 787.414 | 767.281 | 814.797 | 798.695 | 7.386 | 0.939% |

新版本的样本平均值低约 0.23%，差异小于本轮调用波动；一次采集窗口不足以证明稳定提速。逐次取 16 个 rank 中最慢 task 后，其平均值分别为 794.788 µs 和 793.604 µs。基线均值最快/最慢 rank 为 12/7，新版为 14/7；逐次跨 rank 极差最大分别为 22.378 µs 和 23.031 µs。

原始 `kernel_details.csv` 中 Type 和 Accelerator Core 为 N/A。Task Type 从同次采集的 `trace_view.json` 读取，逐条以 kernel 名称和开始时间匹配，并核对 duration 差不超过 0.001 µs；没有推断任务类型。每版的全部 480 条目标记录均匹配成功；每个 rank 保留后 25 条，每版共统计 400 条。

等待时间独立记录：基线 mean=0.054500 µs，新版 mean=0.055838 µs。没有采集端到端时延，不用这些数值代替端到端时延或 AIV_METADATA。

## 正确性和 trace

每版均将 URMA Dispatch + Combine 的输出与相同权重、输入及路由的原生 MTE Dispatch + Combine 融合路径比较，16 个 rank 均通过已有的整体和逐 token 误差检查，并检查输出有限值。这不是独立数学参考实现的验证。

每版还在性能窗口外单独执行一次 timer-on 调用，导出 16 份 native timer JSON 和 16 份 CSV。记录包含 Dispatch wait/block/sync、GMM1/GMM2、SwiGLU、Combine 和 AIV_METADATA；性能窗口关闭 timer，两类耗时不混用。每卡和跨卡的完整统计、包/头文件哈希、原始 kernel CSV、profiler trace、native timer trace 和 SHA256 清单保存在对应的测试证据包中。

## 环境问题与范围

初次尝试发现候选节点的同名 CANN 目录指向不同安装，HCCL 主机库身份不一致；混用主机库和 AICPU 库时，还出现拓扑数据反序列化错误。最终两版均在完整 CANN 安装一致的同一对节点上成功退出，没有修改共享 CANN，也没有停止其他负载或重置设备。

基线首次导出时 PATH 缺少 msprof，后续补全路径，对已保存的原始数据离线解析；没有重跑基线采集窗口。新版已在首次导出时完成解析。两版均保留完整的 30 次目标 task。

本次硬件验证限于上述 16P、balanced、bs=1024 场景。动态 batch、root/view 容量变化、skew routing 和部分 packet 的设备行为仍需另测；现有 CPU 布局测试不能替代这些设备测试。本次仍保留两条 WQE：payload WRITE 和 SO commit tail WRITE，没有证明一条大 WRITE 可以替代有序发布。
