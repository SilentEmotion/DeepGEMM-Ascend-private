# Dispatch 分段 data-as-flag

按用户确认的协议实现，每个 512B 对齐单元包含 480B payload 和 32B flag。接收端检查一个 token 的全部单元，然后重排，最后沿用 `kDispatched` 通知 GMM1。

## 布局和生命周期

- 原始 token 字节流由 FP8 X 和 int16 scale 连续组成，不改变数值位模式。H=5120 时为 5120B X 和 160B scale，共 5280B。
- 每 480B 数据插入 32B flag，5280B 编码为 11 个 512B 单元，共 5632B。末段未用 payload 补零，不读输入边界以外的字节。
- 每个 flag 的四个 uint64 均写入本轮已有的 `current_epoch`。接收端比较全部 flag 的全部字，旧轮次或部分到达不能满足条件。
- send 和 inbox 的首地址、token stride 和 chunk stride 均为 512B 的倍数。保留 16-token 逻辑 chunk 和按 source 划分的紧凑目录，删除 packet descriptor 和整包 commit tail。
- 根 buffer 的 token stride 固定。较小 hidden 的 view 只使用每个根 token slot 的前若干单元，URMA 逐行提交，不能把含空洞的 view 当作连续 payload 发送。
- 前两个 local expert 的首个 chunk 仍走直接 MTE，逐 token 写到目标 inbox。H=5120 时提交完一个 chunk 的 16 个 token 后执行本 core 的 MTE3 barrier，再进行 URMA 操作。较大 hidden 延续受 UB 容量限制的分波处理。
- 普通 URMA 先编码到本地 send buffer，再发送包含 payload 和 flag 的完整单元。删除独立 ready WRITE。保留 SQ/CQ checkpoint、发送源生命周期和 peer retirement，它们管理复用，不作为 token 到齐的判断条件。
- `dispatch_epoch`、metadata 双 bank、`kRecordArrivalBit`、routed ring 复用及 `kDispatched` 保持原有职责。不新增 `dispatch_block_ready`。

## 顺序前提

按用户给定的硬件约束，512B 对齐单元内部 payload 先于末尾 flag 可见。不同单元允许乱序到达，因此必须检查 token 的全部 flag。对齐只是该约束的必要条件，CPU 布局测试不能证明目标机上的 URMA 和 MTE 传输顺序。

原版本的包尾 epoch 不属于这个协议。`9c273009` 的 layout 已有 `dispatch_epoch` 和独立 `dispatch_ready`，没有 `dispatch_commit_offset`。本次删除后续迁移引入的包尾存储，不再回退到独立 ready 数组。

参考 [PR #46](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/46) 的根分配约束。该 PR 修复 Combine bank 在 target/draft view 切换时覆盖彼此数据的问题，没有实现 480B+32B 编码。本次复用 Dispatch 已有的根存储描述，并使新增的 token stride 同样由根 hidden 决定。Combine bank 的迁移属于独立改动，不包含在本次 Dispatch 编码修改中。

## 实施和验证计划

1. 修改 `layout/mega_moe.hpp` 的 token 编码尺寸、地址换算和全 flag 检查，更新现有 CPU 布局测试。覆盖 512B 对齐、尾段、部分 chunk、旧 epoch、部分 flag、root/view 地址和关闭 Dispatch 时的存储。
2. 修改 `mega_moe.hpp` 的 UB 划分及收发。接收端不消费未就绪 token 的 metadata 或源索引。保留同机直接 pull 和两行拉取路径。
3. 用目标 CANN 9.3 头文件核对 DMA stride、padding 和同步，编译目标设备代码，核对所有 UB 区域无重叠。
4. 在用户指定蓝区节点查询空闲 16P，运行数值正确性与 timer 检查。性能采集沿用 AllReduce、一次同步、20 次 exp、连续 30 次调用、后 25 次统计，计时窗口内不新增同步。
5. 简化最终改动并独立审查，再记录实际完成的验证及未覆盖范围。原包尾版本的性能数据不能作为本协议的验证结果。

验证已完成本轮 16P、H=5120 的 192 次交替输入对比，均通过。400 个保留样本的 kernel/task 平均耗时为 761.605µs。该均值高于此前的 750µs 门槛，首块发布差距也未达到此前的 10µs 门槛。完整结果和未覆盖范围见 [16P 验证记录](../validation/2026-12-14-dispatch-inline512-ep16.md)。
