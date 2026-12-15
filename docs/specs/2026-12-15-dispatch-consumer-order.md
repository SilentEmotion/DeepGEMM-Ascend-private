# Dispatch 按 GMM1 消费顺序供给

用户已在调度分析后要求开发和测试。本轮基线为 bf76131，目标场景为蓝区16P、BS=1024、H=5120、I=2304、topk=6、每卡6个 routed expert、V0、ClockAlign。

## 约定

1. 每个 source 对同一 expert 的 counts 完全相等时，V0 的非 packed Dispatch 按 source 轮次排列。每轮每个 source 提供 BLOCK_M/ranks 行，尾轮紧排有效行。16P 时前两个256行块使用各 source 的 slot0～15 和16～31。非均匀 counts、packed Combine 和 POD 模式保留原行映射。
2. 每个目标 peer 的前两个有效 chunk 按 local expert、chunk 顺序走 MTE。由本地路由 counts 确定，不新增目标端 ready 数组。metadata 发布每个 expert 的 MTE chunk 数，普通 URMA 跳过这些 chunk。
3. 普通发送按 local expert、peer、chunk lane 分配。16P 中两个发送 core 分担同一目标 peer 的同一 expert，优先服务 GMM1 当前 expert。不同 peer 仍并行推进。
4. 普通 URMA PACK 在前两个输入块供齐前按4个 token 分段，之后恢复整 chunk。GM 暂存保留进度，每段完成后归还 pull UB。完成整个 chunk 后再提交 WRITE。接收每轮先推进，必要 shared epilogue 继续归还 FIX credit。
5. 480B+32B 编码、512B 对齐、16-token MTE barrier、CQ 生命周期和 kDispatched 不改变。

## 执行与验证

先实现可供 CPU 验证的行排列、warm chunk 选择和发送 owner 算法，再接入 metadata 和 AIV1。CPU 测试检查排列双射、尾轮、每个发送 chunk 恰好一个 owner，以及新旧路径的条件。最终 CANN9.3 编译检查覆盖16P、timer16P、EP64和view。

硬件先做交替输入与1023/1024 token 正确性，再单独采集 timer。与 bf76131 在相同两节点、相同脚本和流程下做 A/B，性能窗口使用 AllReduce、一次同步、20次 exp、连续30次调用、保留后25次。检查全部rank原始task、首块发布差距、前两计算块就绪顺序和整体耗时。指定蓝区候选节点不空闲时继续轮询，不停止其他负载。

实测、环境调整、源码身份和适用范围见[16P验证记录](../validation/2026-12-15-dispatch-consumer-order-ep16.md)。
