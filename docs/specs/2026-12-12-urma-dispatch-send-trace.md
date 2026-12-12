# URMA Dispatch 发送打点

本次保持 Dispatch、epilogue 和 Combine 的执行顺序，补充 AIV1 发送路径的时间记录，用于判断发送与 AIV0 metadata 是否重叠。

| 事件 | 起止位置与含义 |
| --- | --- |
| `AIV_DISPATCH_SEND_INIT` | AIV1 通信函数入口至首次调度循环前，包含 Jetty 初始化 |
| `AIV_DISPATCH_SOURCE_WAIT` | 首次尝试处理 packet 至 AIV1 观察到本 expert 的 source epoch 和行数；结束时间不是 AIV0 实际发布时间 |
| `AIV_DISPATCH_PEER_WAIT` | 等待上一轮 peer 退休；仅在观察到未退休时记录 |
| `AIV_DISPATCH_PACK` | 打包所需的 UB 信用等待、activation/scale 搬运、本地 MTE3 完成及 commit 源值准备 |
| `AIV_DISPATCH_WRITE_ISSUE` | 已有 SQ 前缀处理、payload/commit WQE 构造和 doorbell 提交；不代表远端到达或 CQ 完成 |

每条 packet 记录携带 expert、chunk、peer 和有效行数。源路由等待跨调度轮次记录，不为每次失败轮询单独创建事件；零行 expert 可以保留源路由等待记录，但没有 PACK 或 WRITE。

v9 将发送记录追加在原有 v8 buffer 后，保留旧有 lane、动态事件和工作标签的偏移。Python decoder 继续读取 v4 和 v8；新 trace 中接收重排与发送使用 `AIV_1_Dispatch_Recv`、`AIV_1_Dispatch_Send` 两条独立轨道。发送事件溢出时拒绝导出截断结果。

所有新增时钟读取和记录均由 timer 开关控制；不增加设备同步、barrier 或通信操作。仍在性能窗口外单独采集 timer-on trace，timer-off 性能测试采用既定的 20 次 exp 和连续 30 次调用流程。
