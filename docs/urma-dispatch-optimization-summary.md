# 从包到达到 GMM1 消费：URMA Dispatch 优化总结

本文记录截至 `8437522` 的历史优化和测试。后续的 [512B 分段 data-as-flag](specs/2026-12-14-dispatch-inline512.md) 已删除本文所述的整包尾部 epoch。本文性能数据不代表分段 flag 版本。

本文覆盖 `codex/urma-dispatch-data-as-flag-ep16` 分支上基线 `9c2730099c5ce95548ef617218a0b4bd5b8d26a1` 之后、截至 `685c8ac` 的 16 个提交。最后一次修改内核并完成 16P 测试的版本是 `8437522`。[完整提交差异](https://github.com/SilentEmotion/DeepGEMM-Ascend-private/compare/9c2730099c5ce95548ef617218a0b4bd5b8d26a1...685c8ac49ad4eb8aad2fd7a995e5b18180578d95)

基线已经支持 URMA Dispatch + Combine。本轮改动集中在 Dispatch 如何发布数据、如何给首批 token 选传输路径，以及 AIV1 如何安排发送与接收，让 GMM1 更早拿到首块并持续拿到后续块。这里有两个粒度：**通信按最多 16 个 token 的 packet 发布，GMM1 按重排后的 routed block 消费，满块为 256 行。**

## 数据就绪与寻址

| 修改点 | 最终行为 | 目的 |
| --- | --- | --- |
| 用包尾 epoch 发布到达状态（`3f99d0a`） | 删除独立的 `dispatch_ready` 数组。每个 packet 的固定 32 B 尾区用前 8 B 保存本轮 epoch。URMA 先写有效载荷，再在同一发送队列有序提交写 epoch 的 SO WRITE。AIV1 读到匹配的 epoch 后才读包。 | 省掉每包单独占用的 128 B ready 区，保留 FP8 数据和 scale 的全部位模式。固定尾地址也让接收方能在读取有效行数前检查包是否到达。 |
| 按 source rank 划分 inbox，分区内紧排（`18d9e82`） | 每个接收 rank 为各 source 预留等跨度区域。源端根据本地路由统计，按目标 local expert 的实际包数计算区内偏移。零行 expert 不占包位，尾包记录实际行数。最终包头记录 expert、chunk 和有效行数，包尾记录 epoch。 | 发送方用 source 身份和本地计数即可确定目标地址，减少有效包之间的空洞。根 buffer 仍按容量上限预留，使不同 active view 能复用注册地址。 |
| 将接收偏移和计数按顺序发布（`18d9e82`、`63cf920`） | 源端先写本地包偏移和行数，再发布已有的 source epoch。目标端的偏移目录随 count 按 epoch 切换双 bank，目录先于 count 发布。每个 metadata core 统计涉及的完整目标区间，仅由负责该 expert 的 core 写路由。packed Combine 的前缀计数使用独立、对齐的 UB 空间。 | 发送可以随本地 expert 的路由逐步就绪而开始。接收方仍可用各 source 的计数确定 expert 总行数、任务边界及尾块大小，且同轮读到的目录与计数匹配。 |

**GMM1 的启动信号仍是 `kDispatched`。** 包尾 epoch 表示一个通信包可读。AIV1 还需要把相应 token 重排到 GMM1 输入区，完成 MTE3 写入后，各 core 通过原有机制发布自己的进度。在已测首个满块上，32 个 core 各完成 8 行。分支复用了已有的 `dispatch_epoch`，没有引入额外的 `dispatch_block_ready` 数组。[包尾发布设计](specs/2026-12-12-urma-dispatch-data-as-flag.md) · [最终包布局与目录设计](specs/2026-12-12-dispatch-mte-prefix-compact.md)

## 首块启动与后续块供给

| 修改点 | 最终行为 | 目的 |
| --- | --- | --- |
| 首批 token 走 MTE，其余走 URMA（`525905d`、`d3027d8`、`914486c`） | 对原本走 URMA 的每个远端 peer，仅将其 local expert 0 和 1 各自的 chunk 0 改走 MTE。逐 token 经 UB 直写目标 inbox，省去本地 GM 合包。H=5120 时可提交满 16 个 token 后，由**当前 core** 执行一次 MTE3 barrier 并确认写完，再发布包尾 epoch。较大 H 按 UB 容量分批，尾包只发有效行。设备编译使用常量计算暂存空间。 | 首包绕开发送端 URMA 打包和 WQE 组装，同时摊薄逐 token 等待的成本。已测 16P balanced 场景每个 rank 发送 16 个 MTE 包和 176 个 URMA 包。 |
| 首块接收提优先级，首包分散到多个 core（`698deb4`、`1cbb2ba`、`e45b20f`） | V0 + low-latency + URMA Dispatch 下，先推进首批 MTE 和首块接收重排，让普通 URMA 发送及 shared expert 的 epilogue 暂时让位。按目标 peer 和 local expert 分配首包，16P 的 16 个首包分给 16 个 core。若当前待收包需要普通 URMA，在轮询包尾前就恢复普通发送。 | 减少最慢 core 被发送或 epilogue 占用的时间，让首块更早凑齐。按实际需求放开 URMA，也使偏斜路由、后续 chunk 和空 rank 能继续推进。 |
| 按 local expert 顺序给各 peer 发送后续包（`8437522`） | 普通 URMA 从按全局 expert 编号推进，改为优先遍历同一 local expert 的各个目标 peer。首块优先阶段结束后，AIV1 每轮先尝试一次接收重排。如果包未到或 ring 槽暂不能复用，本轮继续执行 epilogue 和发送。 | 从两个方向缩短后续 GMM1 等待：后排 peer 更早收到对应 expert 的发送提交，接收 core 也更早有机会重排已到的数据。 |

首块就绪与后续供给在 trace 上可以分别核对。逐 token MTE 版本的 rank 0 样本中，首个 MTE chunk 从 **18.907 µs** 开始提交，早于 metadata 最晚结束点 **27.800 µs**。后续供给优化后，rank 0 的 core 8 从第一条 GMM1 ISSUE 结束到第二条开始的间隔由 **66.360 µs** 缩至 **1.143 µs**，core 0 对应间隔由 **36.300 µs** 缩至 **8.501 µs**。这些是指定 core 的单次诊断样本。[首批 MTE 时间线](validation/2026-12-12-dispatch-token-mte-ep16.md) · [后续块等待对比](validation/2026-12-13-dispatch-supply-ep16.md)

## 打点与验证工具

- **发送和接收各自有一条 trace 轨道。** `b50698a` 引入 timer v9，细分发送初始化、等待本地路由、等待 peer、PACK 和 WRITE_ISSUE，记录 expert、peer、chunk、行数。v10 区分 MTE 与 URMA，v11 进一步拆出 MTE 逐 token 提交与 chunk barrier。解码器和校验脚本兼容旧协议，发送事件溢出时拒绝导出截断的 trace。[发送打点设计](specs/2026-12-12-urma-dispatch-send-trace.md) · [发送端验证](validation/2026-12-12-urma-dispatch-send-timer-ep16.md)
- **按事件的实际含义判断耗时。** WRITE_ISSUE 结束表示本地已提交写请求。接收端通过包尾确认到达，通过首块 SYNC 观察重排后的 `kDispatched` 发布。GMM1 ISSUE 记录发射区间。对比两版时，timer-on trace 用于定位停顿，timer-off profiler 用于统计完整 kernel/task。
- **补充布局和收发分工测试。** CPU 测试覆盖 root/view 地址、空 expert、尾包、多 chunk，以及 8/16/32/64 rank 下 packet 的发送归属。16P 设备测试将融合内核输出与同输入、同权重的原生 MTE 通信路径对照，覆盖主场景及小 batch、skew、hot expert 等另外五组。64P 的实际延迟和首块差距仍待设备实测。[正确性与验证范围](validation/2026-12-13-dispatch-supply-ep16.md)

## 16P 性能记录

主场景为每 rank 1024 个 token，H=5120、I=2304、topk=6、384 个 routed expert、1 个 shared expert，balanced 路由，V0、low-latency、URMA Dispatch + Combine，关闭 RMSNorm。准备工作完成后，执行 AllReduce、一次同步、20 次预分配 BF16 张量（形状为 20000 × 30000）的 exp，再连续提交 30 次 MegaMoE。下表统计各 rank 后 25 次的 `KERNEL_MIX_AIC` task duration，每版共 400 条。ClockAlign timer 诊断单独采集。

| 被测提交 | 版本 | 均值（µs） | P95（µs） |
| --- | --- | ---: | ---: |
| `9c273009` | 起始基线，独立 ready 数组 | 788.674 | 801.527 |
| `3f99d0a` | packet 内联 epoch | 786.830 | 798.695 |
| `525905d` | 首批 MTE 原型，逐行等待 | 819.714 | 827.329 |
| `914486c` | 逐 token 直写、chunk barrier、source 紧排 | 765.272 | 794.035 |
| `e45b20f` | 首块优先，按实际 packet 需求放开普通发送 | 775.629 | 783.862 |
| `8437522` | 普通 URMA 按 local expert 供给各 peer，AIV1 提前尝试接收 | **727.764** | **731.011** |

首块优先版本在 48 组诊断中将首块发布差距全部控制在 10 µs 内，最大 **9.978 µs**。最终版本同口径最大 **8.163 µs**，同时缩短了后续 GMM1 等待。这里每组取一个 rank 内 32 个 AIV1 core 首块发布结束时刻的最大值减最小值。[首块验证](validation/2026-12-13-first-dispatch-skew-ep16.md) · [最终版本逐卡结果](validation/2026-12-13-dispatch-supply-ep16.md)

起始基线与最终版本的记录均值相差 **60.910 µs（7.72%）**。表中各阶段在不同时间采集，部分阶段使用不同节点对，因此这一差值描述两次实测结果。单独考察包尾协议时，同节点上 `9c273009` 与 `3f99d0a` 的均值仅相差 1.844 µs，小于该轮样本波动；首块与后续供给的效果应结合调度 trace 解读。[基线与包尾协议对照](validation/2026-12-12-urma-dispatch-ep16.md) · [最终版本采集条件](validation/2026-12-13-dispatch-supply-ep16.md)
