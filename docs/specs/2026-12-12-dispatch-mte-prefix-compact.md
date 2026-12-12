# Dispatch 首批 MTE 与 source 分区紧凑布局

用户已批准分两步实现并在指定绿区机器中选择两台空闲节点进行 16P 测试。基线为 be7bed7；两步分别提交，使用同一对节点验证。

第一步保留现有固定 inbox。在 URMA 远端 peer 中，local expert 0、1 的 chunk 0 通过 MTE 直接写入接收 packet，其余 packet 保留 URMA。每个 packet 只有一个传输路径。该定义避免 balanced 输入每 source/expert 仅一个 chunk 时，按“每 expert 前两个”选择导致全部使用 MTE。activation 和 scales 写完后发布原有 epoch tail；接收重排及 kDispatched 保持不变。

第二步将 inbox 和发送暂存区按 rank 等分，各 source→destination 区域内按 local expert 顺序紧凑排列有效 packet。地址使用本 source 的 per-expert packet prefix，仍为每个 packet 保留对齐空间。保留根 buffer 的容量、固定分区跨度和 view 不变量，不声称减少注册空间。源端发布本地 prefix，并在发往目标的 count 记录前发布该 source/expert 的接收 offset。接收 offset 使用与 counts 一致的双 bank；packet 自带 expert、chunk、有效行数，接收端不使用全局 prefix 解释 packet 内容。现有 counts 仍决定 expert 总量、调度和最后不足 256 行的任务；本次不增加动态任务队列，不承诺完全取消 counts 等待。

两条路径共用既有 peer retirement 和 packet epoch 协议，不增加 dispatch_block_ready。MTE payload 的 activation、scale 和描述信息必须先完成，再发布 epoch；不假设 MTE 与 URMA 之间有到达顺序。后续 GMM1 继续等待完整 routed block 的 kDispatched。

## 实施与验证顺序

1. 实现首批 MTE；更新 timer 区分 MTE 发布与 URMA 提交，保留旧 trace 解码。验证 packet 选择、尾部行数、disabled 路径和 root/view 布局。
2. 独立审查后提交第一步固定版本，推送既有任务分支。
3. 实现 source 紧凑 packet prefix、发布和接收寻址；验证零行、skew、尾部 packet、跨 metadata owner 的 expert 区间和 root/view 地址稳定性。独立审查并提交第二步。
4. 通过绿区 PC 的 ep64-57～ep64-64 别名，检查 deepep* 容器和依赖。仅选择两台所有设备0～7均空闲且 SDK/扩展兼容的节点；未知状态不作为空闲。没有空闲节点时每轮间隔5秒查询，不停止其他任务或重置设备。
5. 对基线、第一步和第二步分别执行原生 MTE 参考输出对比；细粒度 timer 单独采集。测试 BS=1024、H=5120、I=2304、topk=6、E=384、shared=1、balanced、V0、URMA Combine、ClockAlign。额外正确性场景覆盖非完整 packet 和偏斜路由，不把它们混入主性能窗口。
6. 性能使用 AllReduce → 一次 synchronize → 预分配 [20000,30000] BF16 的20次 exp → 连续30次 MegaMoE，丢弃前5次。窗口内不增加同步、辅助算子、读回、测量buffer清零或 profiler step。
7. 依据原始 kernel/task 记录核对每 rank 30 次并统计后25次，分别报告 task duration、wait、metadata 和诊断 trace。比较首批 payload、完整 kDispatched、首个 routed GMM1 及完整 kernel；不以 WRITE 提交时间代替到达或端到端时延，不要求新版必然更快。

本次测试脚本和证据由跨区 session 脚本保存；源码只从固定 Git 提交部署。硬件未运行前不把 CPU 检查称为性能或设备正确性验证。
