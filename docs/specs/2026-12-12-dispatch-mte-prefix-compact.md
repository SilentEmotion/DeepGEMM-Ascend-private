# Dispatch 首批 MTE 与 source 分区紧凑布局

用户已批准分两步实现并在指定蓝区机器中选择两台空闲节点进行 16P 测试。基线为 be7bed7；两步分别提交，使用同一对节点验证。

第一步保留现有固定 inbox。在 URMA 远端 peer 中，local expert 0、1 的 chunk 0 通过 MTE 直接写入接收 packet，其余 packet 保留 URMA。每个 packet 只有一个传输路径。该定义避免 balanced 输入每 source/expert 仅一个 chunk 时，按“每 expert 前两个”选择导致全部使用 MTE。activation 和 scales 写完后发布原有 epoch tail；接收重排及 kDispatched 保持不变。

第二步将 inbox 和发送暂存区按 rank 等分，各 source→destination 区域内按 local expert 顺序紧凑排列有效 packet。地址使用本 source 的 per-expert packet prefix，仍为每个 packet 保留对齐空间。保留根 buffer 的容量、固定分区跨度和 view 不变量，不声称减少注册空间。源端发布本地 prefix，并在发往目标的 count 记录前发布该 source/expert 的接收 offset。接收 offset 使用与 counts 一致的双 bank；packet 自带 expert、chunk、有效行数，接收端不使用全局 prefix 解释 packet 内容。现有 counts 仍决定 expert 总量、调度和最后不足 256 行的任务；本次不增加动态任务队列，不承诺完全取消 counts 等待。

两条路径共用既有 peer retirement 和 packet epoch 协议，不增加 dispatch_block_ready。MTE payload 的 activation、scale 和描述信息必须先完成，再发布 epoch；不假设 MTE 与 URMA 之间有到达顺序。后续 GMM1 继续等待完整 routed block 的 kDispatched。

## 实施与验证顺序

1. 实现首批 MTE；更新 timer 区分 MTE 发布与 URMA 提交，保留旧 trace 解码。验证 packet 选择、尾部行数、disabled 路径和 root/view 布局。
2. 独立审查后提交第一步固定版本，推送既有任务分支。
3. 实现 source 紧凑 packet prefix、发布和接收寻址；验证零行、skew、尾部 packet、跨 metadata owner 的 expert 区间和 root/view 地址稳定性。独立审查并提交第二步。
4. 用户已改为只用蓝区，从 177.31.21.1、177.31.22.1、177.31.23.1、177.31.25.1 中检查占用和依赖。仅选择两台所有设备0～7均空闲且 SDK/扩展兼容的节点；未知状态不作为空闲。没有空闲节点时每轮间隔5秒查询，不停止其他任务或重置设备。
5. 对基线、第一步和第二步分别执行原生 MTE 参考输出对比；细粒度 timer 单独采集。测试 BS=1024、H=5120、I=2304、topk=6、E=384、shared=1、balanced、V0、URMA Combine、ClockAlign。额外正确性场景覆盖非完整 packet 和偏斜路由，不把它们混入主性能窗口。
6. 性能使用 AllReduce → 一次 synchronize → 预分配 [20000,30000] BF16 的20次 exp → 连续30次 MegaMoE，丢弃前5次。窗口内不增加同步、辅助算子、读回、测量buffer清零或 profiler step。
7. 依据原始 kernel/task 记录核对每 rank 30 次并统计后25次，分别报告 task duration、wait、metadata 和诊断 trace。比较首批 payload、完整 kDispatched、首个 routed GMM1 及完整 kernel；不以 WRITE 提交时间代替到达或端到端时延，不要求新版必然更快。

本次测试脚本和证据保存在蓝区任务目录；源码只从固定 Git 提交部署。硬件未运行前不把 CPU 检查称为性能或设备正确性验证。

## 第二步的具体布局

注册 root 保留原来的 packet 数量，每个 source 分区跨度为 `(root.experts / ranks) * ceil(root.capacity / 16)` 个 packet。分区内按目标 local expert 顺序，对实际 `ceil(rows / 16)` 求局部 prefix；零行 expert 不占 packet，尾部不足16行仍占一个对齐 packet。发送暂存区按 destination 使用相同跨度。减少的是有效 packet 之间的空洞，不声称减少注册容量。

新增的本地 prefix 表和接收 offset 双 bank 都放在 `DispatchStorage.base` 之后，大小及 bank/source stride 使用 root 的 expert 数。active view 缩小 batch、expert 数或 hidden 后，这些表、packet stride 和 inbox 起点保持不变。接收目录先于原有 count 发布；本地 prefix 和 source 行数先于原有 source epoch 发布。

packet 前32B中的首个64位描述字依次保存 expert（16位）、有效行数（16位）和 chunk（32位），后面是 activation、scale，末尾独立32B保留原有 epoch tail。URMA 的 payload WRITE 包含描述头和数据，后续 SO WRITE 只发布 epoch；MTE 的描述头与数据都完成后，再执行独立 tail 传输。接收端取得当前 epoch 后，从描述头读取有效行数计算 scale 起点，并核对 expert/chunk 身份。

metadata core 将计数范围扩展到其负责 expert 所涉及的完整 destination 区间，但仅 owner 写路由 slot。PACKED_COMBINE 的 earlier-route scratch 单独保存，避免与扩展范围的 expert 0 计数冲突。现有 per-expert counts 和 source prefix 仍决定接收重排顺序及 GMM1 任务；packet 的数据解释不再借助全局 count 推导有效行数。


## 逐 token MTE 和 chunk barrier（用户补充）

用户明确“16 个 MTE”是一个 chunk 的16个 token。MTE 路径不创建本地 GM 数据包：每个 token 的 activation、scale 从本地输入经独立 UB 槽直接写目标接收地址。GM→UB 完成通过 MTE2→Scalar event 等待，Scalar 消费 event 后再提交该 token 的 MTE3；下一 token 的本地搬运可与前一 token 的远端写重叠。删除 MTE 路径逐 token 的 MTE3→MTE2 完成等待。

H=5120 时，原有3个 pull 槽加完整 Jetty state/WQE 区之后的13个附加槽，可保存整个16-token chunk，所有槽在 chunk 完成前不复用。较大 hidden 按可用 UB 容量拆成若干 wave，复用槽前排空 MTE3。尾部不足16行时只发送有效 token。

16个 token 提交后，本 core 执行 PIPE_MTE3 barrier，并通过 MTE3→Scalar event 确认数据写完，然后发布独立 epoch tail；tail 完成后才归还 pull 槽并进入后续调度或 URMA。此处没有跨 core barrier。原有接收重排和 kDispatched 不变，GMM1 仍等待完整 routed block。

Timer v11 将 MTE 提交标为 AIV_DISPATCH_MTE_TOKEN_SEND，将 chunk 排空及 epoch tail 发布标为 AIV_DISPATCH_MTE_BARRIER。前者是发起区间，不代表远端数据完成；后者包含本 core 先前 MTE3 任务的等待。URMA 保留 PACK 和 WRITE_ISSUE。旧版 v9/v10 trace 继续按原语义解码。设备正确性与耗时以新版本的蓝区16P结果为准。
