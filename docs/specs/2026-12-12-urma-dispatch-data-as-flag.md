# URMA Dispatch packet 内联 ready 迁移

本文记录历史包尾版本。当前 Dispatch 改为每 480B payload 附带 32B flag，并删除整包 commit tail，见 [512B 分段设计](2026-12-14-dispatch-inline512.md)。本文后续的设备结果均属于历史版本。

基线：`9c2730099c5ce95548ef617218a0b4bd5b8d26a1`。

## 改动与目的

本次采用 packet 内联 commit tail 形式的 data-as-flag：接收者检查 packet 尾部的 epoch，不再轮询独立的 `dispatch_ready` 数组。保留完整 FP8 和 scale 位模式，不拿某个输入数值当未到达 sentinel。

| 改动 | 目的 |
| --- | --- |
| 删除独立 `dispatch_ready` 数组 | 每个 packet 不再额外占用一个 128B ready sector |
| 把 packet 开头的 32B 预留区移到固定 slot 尾部 | 复用原有 packet 空间，packet stride 保持不变 |
| X 从 byte 0 开始，scale 紧接实际有效 X 行 | 满包和尾包均紧排 payload；收发两端一起修改偏移 |
| SO ready WRITE 改写 inbox packet 尾部 epoch | ready 与 payload 属于同一个 packet 地址范围 |
| AIV1 从 packet 尾部读取本轮 epoch | 通过后才读取 inbox，MTE3 重新布局后沿用 `kDispatched` 通知 GMM1 |

## 内存布局和顺序

```text
固定容量 packet slot
[X: actual_rows × hidden]
[scale: actual_rows × num_input_sf_pairs × 2]
[尾包未使用的容量]
[32B commit tail：前 8B 保存 current_epoch]
```

commit tail 的位置只依赖根 buffer 的容量和 hidden，不随 view、实际包行数或 batch size 移动。16 行满包也不覆盖 commit tail；尾包不传未使用空间。

发布顺序保持基线的两条 WQE：

1. 本地 MTE3 完成 payload staging，并写好本轮 epoch 源值。
2. 普通 WRITE 传有效 X 和 scale。
3. 同一 SQ 的 SO WRITE 将 8B epoch 写到目标 packet 的 commit tail；保留 fence 和 CQE。
4. 接收端比较 tail 与完整 `current_epoch`，通过后执行已有 DDR barrier 并读取 payload。

这里没有把两条 WRITE 合成一条。当前证据不能证明同一条大 WRITE 内最后几个字节可见时其余字节均已可读，因而仍需要最后一条 SO WRITE。此版本减少独立 ready 存储，不宣称减少 WQE 数量，也不是 Combine 直接检查 BF16 数值 sentinel 的逐字复制。

## 生命周期和兼容边界

- Dispatch packet 使用基线已有的单组 send/inbox 存储，由完整 epoch 和 peer retirement 约束复用；不要把 Combine/metadata 的双 bank 误当作 Dispatch packet 的双 bank。
- 新建或重新取得 HCCL lease 时已有整段清零，使初次 tail 为 0。每轮仍使用基线的 `current_epoch`，不截断为 bank parity。
- 同一次 invocation 中每个 source/expert/chunk 对应独立 packet slot。下一轮发送仍等待 peer 的前一轮退休；源 slot 保持有效直到 CQ 退役。
- 保留 `dispatch_source_epoch`、`dispatch_epoch`、`kRecordArrivalBit` 及 `kDispatched`。本次改变的是跨机 inbox 的到达判断，不改变 GMM1 的 block 通知粒度。
- Combine 数据布局、SO 配置、channel/SQ/CQ 归属、同机和 self 的 MTE 路径保持基线行为。
- Dispatch 尾部存储缩小，host 与 device 必须使用同一版本头文件重新编译，不可复用旧 layout 的 buffer 或旧 device ELF。

## 验证

CPU 布局测试覆盖满包、部分包、根/view 地址一致性、关闭 Dispatch 时零额外存储。现有 POD 调度测试检查周边布局和调度兼容性。

已完成 CANN 9.3 下的设备编译及 16P、bs=1024、H=5120、topk=6、balanced routing 的硬件验证，两版各有 400 个保留样本，16 个 rank 的输出对比均通过。完整条件、结果和限制见 [16P 验证记录](../validation/2026-12-12-urma-dispatch-ep16.md)。

CPU 布局测试不能替代变更 batch size、root/view 容量、skew routing 和部分 packet 的设备测试；这些配置尚未验证。当前不设置性能优于基线的门槛。
