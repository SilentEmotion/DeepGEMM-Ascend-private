# 连续 Dispatch inbox 接收

用户已批准在独立 worktree 基于 bea15bb 开发并测试“每 core 连续8行，两个来源 rank 各4行”。EP64 BS256 balanced 每 expert 收256行，每来源4行。

接收 expert 仅有一个 M-block，且为 V0、low latency、packed Combine、inbox 路径时，每 core 按 ceil(valid_m/32) 分配连续目标行。整个 expert 在一个 block 时，现有 packed 目标行就是来源拼接行，改变接收遍历顺序不改变最终数据布局。每次最多接收同一来源、同一 packet 的相邻两行。批量读取全部 flags，检查每行所有64位 epoch，再读 metadata 和解码数据。已有三个 UB pull 槽支持两个相邻槽；不跨槽尾、peer、packet 或 core 所属范围。

批量解码以既有 MTE batch loop 合并相同片段的 DMA，MTE2 完成后执行连续目标行写回。按原有 MTE3 有序进度发布，每 core 完成一次贡献，32个 core 完成后 AIC 仍按原来条件消费。尾块无所属行的 core 也发布一次完成贡献。多 M-block expert、POD 相位、非 inbox 和非 packed 路径继续现有映射。

发送策略、通道、GMM任务调度、Combine布局和 data-as-flag 格式不变。分别验证 CPU 行覆盖、源/目的地址与批量边界、partial/stale flag，以及设备正确性与trace。性能用 ClockAlign、无timer的原有 AllReduce→一次同步→20次 BF16 exp→30次调用，丢弃前5保留25。先等64卡全空闲，健康单列，不停止其他负载。
