# Write Dispatch 的 count metadata

用户在本会话确认接收侧仅保留 source×local-expert count 与 weight，并在接受“保留每来源 return_base 及同步状态”的分析后要求开发并测试。以 d6992f3 为基线，保留机内全 MTE send、跨机前两 packet MTE 后续 URMA、发送优先及完整 data-as-flag 检测。

针对当前 V0、low-latency、packed URMA Combine 的 write Dispatch，接收按 source 顺序把同一 expert 的数据拼成紧凑 GMM M-block。count 发布仍包括零计数，接收端保存原始 count；只规约每 expert 的总行数供现有 GMM 调度，不生成跨来源 prefix 和 stride。其他已支持模式继续使用原有路径。

发送侧保留本地 route 分组和 token→return-row 映射。接收侧 weight record 仅携带权重位及 arrival 标志。每来源 return_base 独立发布并以完整 epoch 保护，接收端从 count 推导 packet prefix、expert 内 row prefix 和回传 row。根视图新增字段按注册容量分配，保持跨 view 地址稳定；旧模式共享的控制区不重排。

接收端所有 flag 字匹配 epoch 后才消费 payload；weight arrival 独立验证。来源 count、return_base、GMM 行总数的发布各有对应 fence/ready；不得把 count 到达等同于 weight 或 payload 已到达。packed Combine 的连续回传组必须限制在同一来源与同一 M-block 内。

验证包括本地 count/packet/return-row 映射、零来源、尾块与多块等模型检查，原有布局/flags/Combine/timer CPU 检查，CANN 9.3 950DT 实际编译，以及 EP64 多 seed/token/epoch 正确性和 ClockAlign 对齐 trace。正式性能严格采用用户授权的 AllReduce→一次同步→20次 [20000,30000] BF16 exp→连续30次 MegaMoE、后25次原始 profiler 记录流程，timer关闭。

用户新增验收目标：在每轮紧邻kernel的ClockAlign放行、timer清零在放行之前、全部采完后再读回导出的独立诊断中，3轮×64卡×32 AIV0的 AIV_METADATA 样本池均值小于20 µs；同时报告P95、最大值及逐卡/逐轮分布。

第二版调度约束：首warp专注count收发，权重由其余warp发布，metadata VF退出前仍完成全部权重工作。count规约不等待return_base；AIV1第一次使用某来源基址之前验证完整epoch，并在当前内核内缓存已验证的基址。payload和weight各自的到达检测保留。
