# URMA Dispatch base1.0 设计文档

日期：2026-12-11。状态：已按本方案开发 demo，代码仅做源码 review，尚未编译或运行验证。

目标仓库：`SilentEmotion/DeepGEMM-Ascend-private`。代码基线为 PR43 的 `44dfea92e124bcd95e069de3ae3a17e378abcf15`，开发分支为 `codex/pr43-urma-optimization`。参考 PR16 的 `c1368c56357cf2a924ff4e12006735f461f6b544`，只迁入所需的 Dispatch 能力。

## 1. 目标与约束

在当前 EP64、8 机 × 8 卡、V0 低延迟融合 kernel 中增加跨机 URMA WRITE Dispatch，同时满足以下约束：

1. 保留当前 Combine 的算法、数据布局和返回协议，包括四行合包、compact return metadata、双 bank、sentinel 归约及最终 CQ 与归约重叠的处理。
2. 尽可能不改建链逻辑。沿用现有 `prepare_combine_urma(rank_hosts)` 和 `UrmaChannels`，不增加 endpoint、channel、独立 SQ/CQ 或独立内存注册。
3. Dispatch 与 Combine 在同一个 AIV1 上执行，复用该 AIV 当前选用的 Jetty、SQ/CQ，并共用发送和完成状态。
4. Dispatch 使用真实 ready WRITE 承担有序通知和完成请求，不新增 NOP。Combine 保留原有 checkpoint 插入策略；按精度排查要求，将数据 WRITE、最终 WRITE checkpoint 和现有 NOP checkpoint 的 ODR 设置为 6（SO）。
5. 沿用当前融合 kernel 的代码布局，不复制 PR16 的整套 `ep64_dispatch` kernel，不增加只有转发或简单计算作用的辅助封装。

这里的“保留 Combine 逻辑”不等于所有涉及 Combine 的代码行都零修改。公共发送状态、提交边界和最终完成判断需要适配为同时覆盖 Dispatch 与 Combine；Combine 的数据处理、合包和归约算法保持现状。

## 2. 连接资源与队列归属

### 2.1 单卡现有资源

以下数量以每个 host 有 8 个 rank 为前提，只统计 URMA，不包含基础 UBMEM 映射通道。

| 项目 | 当前数量或选择方式 | base1.0 |
| --- | --- | --- |
| 跨机 peer | 56 | 保持不变 |
| endpoint | 2：6-port、2-port 各一个 | 保持不变 |
| channel | 每个 lane 56 个，共 112 个 | 保持不变 |
| AIV1 发送核 | 32 | 保持不变 |
| owner 选择 | 24 个 AIV1 选 6-port，8 个选 2-port | 沿用当前选择 |
| 每个 AIV1 的发送管理 | 当前 Jetty 使用选定 channel 的默认 SQ/CQ | Dispatch 与 Combine 共用 |

上述“32 个 owner”描述 kernel 使用的资源，不代表 Hcomm 实际只创建了 32 个物理 SQ。base1.0 不依赖其他 channel 是否还有未使用的独立队列，也不尝试减少 Hcomm 的队列分配。

Hcomm channel 创建时关联确定的本地和远端 endpoint。当前底层发送代码从 owner channel 取得本地 SQ/CQ，再从目的 peer channel 取得 EID、token、远端地址，填写每条 WRITE WQE。因此同一个 owner SQ 可以承载发往不同跨机 peer 的 WRITE，仍然需要已有 peer channel 提供目标访问信息。

### 2.2 通信范围

| Dispatch 输入来源 | base1.0 传输方式 |
| --- | --- |
| 跨机 peer | 源端打包后 URMA WRITE 到本地 inbox |
| 同机其他 7 卡 | 当前 MTE 拉取路径 |
| 自身 | 当前本地路径 |

现有 Combine 建链过滤了同 host peer。保持建链不变，就不迁入 PR16 覆盖同机其他 rank 的 Dispatch CTP 通道。

## 3. 数据流

```text
源端现有 expert 路由列表
    → 发布该 expert 本轮的行数和就绪 epoch
    → 按 expert slot 顺序打包最多 16 行 FP8 activation 与 scale
    → 通过本 AIV1 共用的 SQ 提交 payload WRITE
    → 在同一 SQ 提交有序 ready WRITE
    → 接收端检查 ready 的 epoch 与 chunk 前缀
    → 从本地 inbox 读取 activation / scale
    → 沿用当前 routed 行位置、权重和 store_route 过程
    → 原有 GMM、Combine 发送与归约
```

现有 metadata 仍按当前路径交换，保持计数、路由、权重和 compact return 编码。Dispatch packet 以 expert slot 与现有 metadata 对齐，首版不重复迁入 PR16 的整套路由 map 传输。

### 3.1 源端打包

- 在本地 expert 路由列表与行数可见后，发布该 expert 的就绪 epoch。只附加 Dispatch 所需信息，不改现有 metadata 的含义。
- 按目标 peer、expert、source slot 顺序生成最多 16 行的 chunk，尾包使用实际有效行数。
- 完成 activation、scale 和 ready 源值的本地 GM 写入后，才允许提交对应 WQE。
- 包偏移、对齐和有效行数由收发两端使用一致的布局计算。
- 发送源区和 ready 源值在对应 CQ 完成前保持有效，不能因切换任务而提前覆盖。

### 3.2 接收与落地

- 跨机输入检查本轮 ready，确认所需 chunk 已到达后，从本地 inbox 读取。
- 同机和自身继续使用现有路径。
- 接收后沿用当前 `DispatchDestination`、routed 行位置和 `store_route`，继续生成原格式的返回 metadata。
- 现有双行 MTE 合读在 inbox 分支需要按 expert slot 跨度和 chunk 边界判断，不能直接使用原始 token 地址跨度定位 inbox。
- 不迁入 PR16 的来源轮转交错排列，保持当前同来源行连续排列对四行 Combine 合包的支持。

## 4. 同一个 AIV1 共用 SQ/CQ

```text
AIV1
  ├─ Dispatch 打包、payload WRITE、ready WRITE
  ├─ 现有接收与 epilogue
  └─ Combine BF16 WRITE
                 ↓
       同一个 Jetty / SQ / CQ / 完成状态
```

### 4.1 共用一份队列状态

Dispatch 接入现有底层 Jetty，不同时使用另一个由 Hcomm `WriteNbi` 自行维护游标的发送器操作该 SQ。共用状态包括：

- SQ 的 `head`、`committed_head`、`start_head` 和空间统计。
- WQE stage、暂存条数及 stage 复用信用。
- CQ 的 `completions`、`completed`、tail 及 doorbell。
- 未产生完成请求的已提交前缀状态，包含现有 `has_unsignaled` 所表达的含义。

Dispatch 与 Combine 可以在同一队列中交替提交，不各自保存一套游标或独立消费 CQ。

### 4.2 提交边界与完成

1. 切换发送类型时，明确处理当前尚未提交的 WQE stage，避免覆盖另一类发送准备的描述符。
2. WQE 搬入 SQ 并完成必要的数据可见性处理后，再敲 doorbell。
3. Dispatch 的 ready WRITE 与 payload 位于同一 SQ，ready 显式将 ODR 设置为 6（SO），保留 fence 和 CQE；不额外插入 NOP。设置时先清除原 ODR 三位，再写入 6，避免与原值按位 OR 得到错误编码。Combine 通过数据内 sentinel 判断到达，因此其 BF16 数据 WRITE 也使用 SO；最终 WRITE checkpoint 和现有 NOP checkpoint 同样使用 SO，原有批次及插入位置保持不变。Dispatch 的普通 payload WRITE 保留原配置。
4. CQE 表示共享 SQ 中相应前缀完成，可能同时覆盖此前的 Dispatch 和 Combine WRITE，统一推进完成状态。
5. 每次 Dispatch/Combine 切换不强制 Drain；按队列压力、源区复用需求和最终退出要求收 CQ。
6. Combine 的行计数继续只统计 Combine BF16 行，不能把 Dispatch payload 或 ready WQE 计入。

同一个 AIV1 避免了两个执行核同时修改队列，但不自动解决状态一致性；共享 Jetty 状态和上述边界仍然必要。

## 5. Workspace、UB 与迭代复用

新增 Dispatch 专用存储：

- 本地 send staging 与接收 inbox。
- 每个 expert 的源端路由行数、就绪 epoch。
- 接收 ready epoch / chunk 前缀及必要的发送调度状态。

GM 区域追加到现有 workspace 后面，不移动现有 Combine 区域。按根 buffer 的注册容量预留，并确保 `base` 与 view 的偏移和容量解释一致。原有注册流程覆盖扩大的整块 GM，不增加一套独立内存注册。

打包与接收按信用事件交接 Dispatch UB。WQE 使用共享发送 stage；新增事件不得与当前 Combine、epilogue 和归约事件冲突。实现时需要核算 UB 容量与生命周期，不能通过压缩 Combine 缓冲或覆盖其活跃数据容纳 Dispatch。

ready 同时检查当前 epoch 与所需 chunk 前缀，不能将上一轮标记当成本轮完成。覆盖远端 inbox 前检查已有 `retired.epoch`，确认上一轮接收已结束；不新增独立 ACK 协议或全组 barrier。

主循环退出条件增加“本 AIV 负责的 Dispatch 全部提交”。进入当前最终 CQ 状态捕获和 UB 归约复用前，提交所有待发送 WQE 并完成描述符搬运；最终完成判断覆盖共享 SQ 中两类发送。Dispatch 的源区复用和最终退出纳入现有退休流程，不另外维护一套 CQ 消费或退休协议。

## 6. Kernel 内的七部分改动

| 部分 | 改动内容 |
| --- | --- |
| 1. Dispatch workspace | 追加 staging、inbox、路由就绪描述与 ready 标记 |
| 2. Metadata 发布 | 附加发布本地 expert 行数和就绪 epoch，保留当前返回 metadata |
| 3. 源端打包 | 按 expert slot 组织最多 16 行的 FP8 与 scale chunk，安排 UB 复用 |
| 4. 发送调度 | 在 AIV1 中推进跨机 peer 的打包和 WRITE，与现有接收、epilogue、Combine 交替执行 |
| 5. 接收路径 | 跨机输入改从 ready 后的 inbox 读取，继续使用当前落地与返回 metadata 生成过程 |
| 6. 共用 SQ/CQ | 接入同一个 Jetty、队列游标、stage 和 CQ 消费，处理提交边界 |
| 7. 完成与复用 | 扩充主循环退出条件，将 Dispatch 完成纳入最终队列收尾与现有退休流程 |

新增发送工作应及时提交已打包的数据，并优先让当前可推进的接收和 epilogue 继续执行。只调整 Dispatch 工作如何接入现有调度，不迁入 PR16 的整套调度实现。

## 7. 预计文件修改范围

以下路径均相对仓库根目录。

| 文件 | 预计职责 |
| --- | --- |
| `deep_gemm/mega/inference.py` | Dispatch 选择开关、base/view 模式继承和资源准备约束 |
| `csrc/apis/mega_moe.hpp` | 追加存储容量、视图和参数；复用已有 `UrmaChannels` |
| `csrc/jit_kernels/mega_moe.hpp` | Dispatch 编译开关和 kernel 参数，保留现有 Combine 编译条件 |
| `deep_gemm/include/deep_gemm/layout/mega_moe.hpp` 或 Dispatch 专用布局头 | 追加 Dispatch 存储与包布局，不改变既有 Combine 偏移 |
| `deep_gemm/include/deep_gemm/comm/mega_moe.hpp` | 附加发布源端 expert 路由就绪信息 |
| `deep_gemm/include/deep_gemm/mega_moe.hpp` | 接入 AIV1 打包发送、inbox 接收、共享提交与退出条件 |
| 必要的 Dispatch 专用头文件 | 集中实现包布局、打包和发送调度状态，避免复制整套融合 kernel |

`csrc/backends/hccl.hpp`、`csrc/backends/urma.hpp` 的建链、端口交换、内存注册、channel 创建及 owner/peer 表原则上保持原样。公共 Jetty 若需要调整，仅处理共享队列接入，不改变现有 Combine 的 WQE 格式和 CQ 解释。

## 8. 迁入范围与实施边界

base1.0 迁入 PR16 的源端打包、16 行 chunk、payload/ready WRITE、接收 inbox 和发送调度思路，并适配当前实现。

不迁入以下部分：

- PR16 独立的 Dispatch endpoint、63 个专用 channel 与独立队列。
- 来源交错排列以及依赖该排列的首包固定省略四行、只发十二行优化。
- PR16 的旧 Combine 布局、单行发送和收尾过程。
- V5、POD Union 调度、完整 phase trace 或其他与本次约束无关的机制。

实施时重点检查三处边界：共享队列状态在发送类型切换后保持一致；inbox/source staging 的生命周期覆盖所有在途访问；当前四行合包所依赖的行排列和返回 metadata 完整保留。保留 Combine 实现不代表新增 Dispatch 流量不会影响其耗时，共用 AIV 和链路的性能需要后续在目标环境评估。

按当前约定，开发和 review 完成后直接提交，编译与运行验证由用户在其他环境执行。

### 8.1 Demo 接入与存储

在原有根 buffer 构造参数中增加 `dispatch_urma_write=True`，然后继续调用 `base.prepare_combine_urma(rank_hosts)`。通过 `base=base` 创建的 view 继承该开关。forward 使用 `low_latency=True, combine_urma=True`，保持 POD Union 关闭；关闭 Dispatch 开关继续使用原路径。

实现使用固定容量的 16 行 packet slot：byte 0 保存发送用 epoch，byte 32 开始为有效 FP8 行，之后紧接有效行的 scale。尾包按实际有效行数传输。接收 ready 按 packet 独立存储 epoch；packet 索引已经标识 source、expert 和 chunk，不另外发送 route map。

Dispatch 存储的偏移、packet stride 和容量固定于根 buffer，view 的普通 Combine workspace 仍按原方式计算。view 不得超过根 Dispatch 区域预留的容量或使普通 workspace 覆盖该区域。这样切换 view 后，ready 不会重新定位到旧 payload 中。

源端使用一个完整的打包发送逻辑块，逐行借用已有接收 UB，完成本行的 MTE3 写入后再读下一行。跨机 inbox 分支先逐行读取，保留同机 MTE 原有的双行合读；后续优化可在 slot 与 chunk 边界允许时合并 inbox 读取。

## 9. 源码与参考

- [PR43：当前 Combine 基线](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/43)。
- [PR16：参考 Dispatch 实现](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/16)。
- [现有建链与 owner/peer 表](../../csrc/backends/urma.hpp)。
- [现有 lane 选择](../../deep_gemm/include/deep_gemm/comm/combine_qp_layout.hpp)。
- [现有 Jetty、WQE 与 CQ 处理](../../deep_gemm/include/deep_gemm/comm/urma.hpp)。
- [当前融合 kernel](../../deep_gemm/include/deep_gemm/mega_moe.hpp)。
