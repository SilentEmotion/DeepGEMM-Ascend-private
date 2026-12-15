# 机内 Dispatch 路径比较与 MTE send 对照

用户要求仔细比较 bf76131 与 bea15bb，重点检查机内路径，并在必要时先将机内 MTE read 简化为 MTE send。这个对照保留原请求的每个 AIV1 core 先提交全部 Dispatch send、再接收和处理 SwiGLU。

## 已有证据的边界

bf76131 的 EP64 BS=256 原始运行包复测已得到 64 rank 正确性通过和 8 台退出码 0。bea15bb 的独立准备验证证明 native/Dispatch SymmBuffer 和全对端 URMA 通道能够建立，尚未证明候选数据传输与计算正确。前两次完整尝试在候选内核前收到 SIGTERM，来源未明。第三次使用信号记录的尝试没有记录 SIGTERM，明确报首次 ClockAlign 校准在 64 rank 全部失败，仍未进入机内 URMA 准备和候选内核。

两版 deep_gemm/mega/clock_align.py、csrc/jit_kernels/clock_align.hpp 和 deep_gemm/include/deep_gemm/clock_align.hpp 没有代码差异。目前证据不支持把上述失败归因于机内 URMA。需要继续核对运行时身份与校准数据。本对照用于减少待验证的变化，不作为机内 URMA 已失败的结论。

## 路径对比

| 行为 | bf76131 | bea15bb | 本对照 |
| --- | --- | --- | --- |
| 机内其他 7 卡 Dispatch | 接收端直接 MTE read | 前两组 MTE send，后续新增 URMA | 全部 MTE send 至目标 inbox |
| 自身 Dispatch | 本地输入读取 | 全部 MTE send 至自身 inbox | 全部 MTE send 至自身 inbox |
| 跨机首批 | local expert 0、1 的首 chunk | 每目标 rank 前两个非空 chunk | 每目标 rank 前两个非空 chunk |
| 跨机后续 | URMA | URMA | URMA |
| AIV1 调度 | 首批发送、接收和 epilogue 交错 | 本 core 全部发送提交后才接收和 epilogue | 保留先发送后接收 |
| 通道与 Jetty | 原始跨机通道和状态 | 全对端通道与额外 Combine peer mask | 与 bf76131 完全一致 |
| data-as-flag 接收 | 跨机 inbox 检测，机内直接读取 | 所有来源的 inbox 检测 | 所有来源的 inbox 检测 |

机内判断沿用原始 URMA peer 集合。EP16/32/64 中无 URMA peer 的来源是同机 rank，包含自身，全部走 MTE send。EP8 明确按机内处理。此判断不引入 rank/8 的设备端拓扑假设，测试用的 host-ID 列表仍须与真实节点对应。

EP64、384 expert、每卡 BS=256 balanced 时，每个 source 给每个 destination 的 6 个 expert 各 4 行。所有 384 个 chunk 均非空。机内 8×6=48 个 chunk 使用 MTE send，跨机 56×2=112 个首批 chunk 使用 MTE send，跨机余下 56×4=224 个 chunk 使用 URMA。MTE 总数为 160，每个目标 rank 的首批按 compact packet prefix 选择，空 expert 不消耗首批名额。

## data-as-flag 与额外检测

沿用 dispatch_data_as_flag.hpp 的真实编码、解码和布局 helper。H=5120 时，X 为 5120B，SF 为 160B，总 payload 5280B。按 480B payload 加 32B flag 编码，使用 11 个 512B 单元，总 5632B。每个 token 的 flags 为 352B，共 44 个 uint64 epoch 字。

发送端从源输入加载 payload 后，等待 MTE2 完成才写 UB flags，调用原有 UB 数据屏障，再以相同 MTE3 传输写出 payload 与 flags。沿用每 chunk 的本 core MTE3 drain，保证复用 UB 槽前本次搬运完成。接收端以 NOTALLOC_DROP 读取 11 组 flags，等待 MTE2，逐字验证完整 epoch。任意一个字仍旧、为零或来自上上轮时均返回调度循环等待，不推进来源行游标，也不消费该行 metadata。全部匹配后才解码 payload，写本地 routed 输入区。

本 core 发送完成不等于其他 source/core 已完成，不能以先发后收顺序删除 flags 检测。active-bank metadata、retired epoch 保护、尾 chunk 有效行数和 root/view 的 stride 规则均保留。MTE 单次提交同时携带 payload 与 flags 的真实跨卡可见性仍需要设备正确性和多 epoch 测试，CPU 检查不能证明硬件发布语义。

相对原始机内直接 MTE read，新路径增加源端编码、目标 inbox 写入及接收端 flags 探测和 payload 解码。即使首次探测就成功，也有每 token 352B 的 flag 读取，未就绪重试还会增加读取次数。不能预设改为 MTE send 后必然加速。

## 验证

CPU 覆盖空 expert、部分 chunk、多 chunk、source 分区、唯一 owner、每对端前两组选择、机内全 MTE 与跨机余下 URMA，以及全部 44 个 flag 字的部分到达和旧 epoch 拒绝。运行已有通道布局、progress、timer 设备 stub 和 timer Python 测试。

设备端先独立做 native 参考对比、多个 seed 和 epoch 的正确性，随后独立采集 timer trace 核对 MTE/URMA 任务数及每个 core 的发送提交完成点与接收/SwiGLU 顺序。性能测试关闭 timer 诊断，保留 ClockAlign 和原始 profiler，按用户的 AllReduce、一次同步、20 次 BF16 exp、30 次 MegaMoE、保留后 25 次流程采集。硬件验证期间每 60 秒检查指定 64 卡全部空闲后运行，不停止其他任务或重置设备。
