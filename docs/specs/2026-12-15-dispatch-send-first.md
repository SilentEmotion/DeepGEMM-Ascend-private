# Dispatch 先发送后接收的修改方案

本文件保留 bea15bb 的全对端 URMA 方案。当前简化分支采用 [机内 MTE send 对照](../specs/2026-12-15-dispatch-local-mte-comparison.md)。

基于已完成 EP64 BS=256 测试的 bf7613129092225bb1c8fdd264b46621e502b9ce，在独立分支实现。工作区现有 2ac6219 的后续改动保留在原分支。

## 数据路径

每个发送 rank 按目标 rank 的 expert 顺序排列非空 chunk，每个 chunk 最多 16 行。前两个非空 chunk 使用 MTE send，包含同机 rank。其余 chunk 对其他 rank 使用 URMA send，包括新增的机内卡间通道。接收端统一消费 inbox 中的 payload 与内联 flag，不再直接拉取其他卡的原始输入。

本 rank 发给自身的数据需要单独处理。现有通道创建明确排除自身，不能把卡间通道接口解释为已支持自身 URMA。用户已确认自身的全部 chunk 使用本地 MTE 写 inbox，保持先发送后接收，并在统计中单列。

URMA Combine 的现有路由保持不变。新增机内 Dispatch 通道需要与 Combine 的 peer 选择区分，避免扩大 Combine 的实际传输范围。

## 调度

每个 AIV1 core 先提交自身负责的全部 Dispatch MTE 与 URMA 发送，再进入 Dispatch 接收、SwiGLU 和 Combine 调度。此阶段不调用 Dispatch pull。允许已有的 MTE 槽复用等待和 URMA 队列信用管理，不要求等待所有远端接收完成，不添加设备全局 barrier。

源 metadata 来自 AIV0，发送阶段可等待其发布。检查 metadata 发布与 AIC、AIV1 epilogue 的依赖，避免先发后收形成等待环。128 个首发候选任务按 32 个 AIV1 core 分摊，每 core 最多 4 个；空 chunk 不发，不把实际存在的少量行补成 16 行。

## 验证

先检查机内 rank 的 HCCL rank graph 和 UBC_CTP 通道支持，再实现通道建立，禁止静默回退为 MTE read。CPU 检查覆盖每个 packet 唯一归属、前两组选择、空 expert、部分 chunk、自身策略，以及后续 packet 的传输选择。检查 EP16、EP64 设备编译及 URMA 队列容量和 source buffer 生命周期。

EP64 每卡 BS=256，H=5120，I=2304，TopK=6，384 routed expert、1 shared expert，balanced，V0，URMA Combine，ClockAlign。先做正确性与独立调度 trace 验证，确认同机 MTE send、后续 URMA 和每个 core 的发送完成点早于接收与 SwiGLU。性能测试关闭 timer 诊断，按用户约束执行 AllReduce、一次同步、20 次 BF16 exp、连续 30 次 MegaMoE，统计后 25 次原始 kernel/task 记录。每 60 秒检查指定 64 卡占用，全部空闲后运行，不停止其他负载或重置设备。

每卡及跨卡报告 mean、median、min、max、P95、标准差和 CV，区分 timer 诊断、kernel/task duration、wait 和端到端时延。与已测版本比较时注明调用调度和机内传输路径均发生变化。
