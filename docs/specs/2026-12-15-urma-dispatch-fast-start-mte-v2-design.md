# URMA Dispatch 快启动 MTE 首包与静态归属设计文档（v2 初版）

日期：2026-12-15。分支：`codex/pr43-urma-fast-start`（基线 `a627e73`）。状态：初版设计定稿并开始实现。

## 1. 目标与背景

在 `codex/pr43-urma-fast-start` 现有实现中，Dispatch 首包发射前存在四类额外开销：

1. **32 核全局栅栏**：每个 AIV1 发送核必须等全部 `metadata_cores`（EP64 下为 32 个）AIV0 核发布 `dispatch_routes_ready`，再整表搬运 `dispatch_source_rows` 到 UB，才能通过全局压缩任务序号 `dispatch_task % 32 == core_idx` 识别首包。
2. **AIV0 发布前冗余**：AIV0 扫描循环内 Core 0 需额外写 `token_dst_metadata`；发布路由时又逐专家执行 `asc_threadfence()` 并写入全仓未读取的 `dispatch_source_epoch`。
3. **AIV1 首包前串行初始化与插队**：AIV1 必须先同步完成 3200B 的 URMA `Jetty::init()` 与 `CombineReduceState` 栈清零，进入主循环后还可能先被 `advance_epilogue` / `advance_dispatch_pull` 干扰或落入 `backoff(64)`。
4. **首包走 URMA + 本地 GM 中转**：首包需先打包写入本地 GM `dispatch_send`，再构 WQE、MTE3 写 SQ、`wait(kCommDone)`、`DSB_DDR`、敲 SQ doorbell；且当前 AIV0 用并发 `asc_atomic_add` 分配槽位，槽位不按本卡 token 出现序排列。

本版（v2 初版）目标是把第一波快启动数据发射尽可能前移，同时保持与常规 URMA Dispatch、Combine 及现有 timer v11 协议兼容：

- **AIV0 保序扫描候选与全部专家**：继续由 AIV0 负责路由扫描，但按本卡 token 出现序（`token_topk_idx` 递增序）写入 `expert_token_topk_idx`，并清理发布前的死代码与多余 fence。
- **AIV1 首包前极简路径**：砍掉首包前对 32 核 `dispatch_routes_ready`、`Jetty::init()`、`CombineReduceState` 清零、主循环 epilogue/pull 插队与 `backoff` 的依赖。
- **首包采用 MTE 直写，按目标卡各发 6 个 Token**：采用**全程静态包干（策略 B）**，`AIV1[core_idx]` 与 `AIV0[core_idx]` 一对一绑定。快启动阶段对本核负责的**每张远端目标卡**，优先从目标卡的本地专家 0 按本卡 token 出现序取数，不足 6 个则顺延至本地专家 1、2……，直到发满 6 个 token（若发往该目标卡的全部专家总数不足 6 个，则有多少发多少）。EP64 下 32 个核每核负责 2 张目标卡（本卡跳过），每张远端卡各发 6 个 token（每核最多 12 个 token）。
- **常规阶段无缝接力 URMA**：首包 MTE 发完并释放 `dispatch_fast_release[core_idx]` 后，再完成 `Jetty::init()`，进入主循环按同一静态归属用 URMA（同机 peer 用 MTE 直写）补发各专家剩余行与剩余专家。

## 2. 关键协议升级：行交错包布局与 `dispatch_ready` 行计数编码

首包按“每张目标卡最多 6 个 token”顺延发送，可能只发某个专家 `chunk 0`（16 行）的前 `k` 行（`1 <= k <= 6`），剩余行 `[k .. chunk_rows)` 留给常规阶段补发。原有 `[count * X][count * SF]` 布局与二值 `epoch` 就绪标志无法支持部分 chunk 提前消费和单 WQE 补发，因此做以下零额外显存的布局升级：

### 2.1 行交错包布局

在 `dispatch_send` 和 `dispatch_inbox` 中，每个固定 16 行 packet 槽（前 32B 保留，byte 0 存放 URMA ready 源值）内改为**按行交错存放 `[FP8 X | int16 SF]`**：

```text
row_bytes = hidden + (hidden / MX_SF_DIVISOR) * sizeof(int16_t)
packet_bytes = aligned(32 + kDispatchChunkRows * row_bytes, 32)
行 r（0 <= r < 16）：
  X  位于 packet + 32 + r * row_bytes           （长度 hidden，32B 对齐）
  SF 位于 packet + 32 + r * row_bytes + hidden  （长度 hidden/32，32B 对齐）
```

由于 host 约束 `hidden % 1024 == 0` 且 `MX_SF_DIVISOR == 64`（每 64 个元素 1 个 `int16_t`），`hidden` 和 `row_bytes` 均为 32B 的整数倍（例如 H=5120 时 `row_bytes = 5120 + 160 = 5280B`），总显存占用与原布局完全一致。核心收益：
- 任意连续行段 `[row_begin .. row_end)` 在 `dispatch_send` 与 `dispatch_inbox` 中都是一段**单次连续字节区间**；
- 常规 URMA 补发 `[k .. chunk_rows)` 仍只需 **1 条 payload WQE** + **1 条 ready WQE**；
- 接收端读取行 `r` 时不再依赖总行数 `inbox_rows`。

### 2.2 `dispatch_ready` 单调编码

`dispatch_ready[packet_idx]` 编码为 64 位单调值：

```text
pack_dispatch_ready(epoch, ready_rows) = (epoch << 8) | ready_rows
```

- 首包 MTE 写完某专家 `chunk 0` 的前 `take` 行（`1 <= take <= 6`）并完成 `MTE3 + DSB_DDR` 后，向对端写入 `pack_dispatch_ready(current_epoch, take)`。
- 常规阶段补发完该 chunk 剩余行 `[take .. chunk_rows)` 后，更新为 `pack_dispatch_ready(current_epoch, chunk_rows)`。
- 接收端读取槽位 `src_slot_idx`（包内行号 `chunk_row = src_slot_idx % 16`）时，仅需判断：
  ```text
  dispatch_ready[packet_idx] >= pack_dispatch_ready(current_epoch, chunk_row + 1)
  ```
  即可立即消费已到达的前缀行，无需等待该 chunk 剩余行；且上一轮 `epoch - 1` 的最大值 `(epoch - 1) << 8 | 16` 严格小于本轮最小值 `(epoch << 8) | 1`，跨轮复用安全。
- **前缀消费对齐**：启用 `dispatch_urma_write` 时，接收端对所有本地专家统一启用 `prefix_dispatch()`（按来源槽位前缀 `0, 1, 2...` 消费），保证首包顺延至本地专家 1、2……的前缀行也能被首波优先命中。

## 3. AIV0 侧改动：保序扫描与发布路径瘦身

涉及文件：`deep_gemm/include/deep_gemm/comm/mega_moe.hpp`

1. **静态专家区间不变**：`num_metadata_cores = min(max(num_ranks, ceil(num_experts / 32)), 32)`，核 `core_idx < num_metadata_cores` 负责 `[expert_begin, expert_end)`，区间宽度满足 `num_core_experts <= 32`（因 `kNumMaxExperts == 1024`）。
2. **两遍无原子保序扫描（仅在 `dispatch_urma_write == true` 启用）**：
   - Warp 0 继续重叠执行 `retired` / `metadata_reusable` 检查；
   - Warp 1..15（`kNumScanWarps = 15`）将 `[0, num_tokens * num_topk)` 切分为 15 段**连续区间** `[slice_begin, slice_end)`：
     - **Pass 1**：各 warp 顺序扫描本段 `input.topk_idx`，通过 warp 内 `asc_shfl_up` 前缀和与 `asc_reduce_add` / `asc_shfl` 将命中本核 `[expert_begin, expert_end)` 的项按 lane 递增序统计到私有 `ub_warp_counts[w][local_e]`（零原子操作）；`DEEP_GEMM_PACKED_COMBINE` 同步统计 `earlier` 到独立标量 `ub_earlier`。
     - **块前缀和**：`asc_syncthreads()` 后，前 `num_core_experts` 个线程并行对 15 个 warp 的计数做前缀和，原地将 `ub_warp_counts[w][e]` 转为各 warp 的起始 `slot_idx`，同时写出 `ub_expert_send_count[expert]` 和 GM `dispatch_source_rows[expert]`。
     - **Pass 2**：`asc_syncthreads()` 后，15 个 warp 再次扫描 L2 热的 `input.topk_idx`，按严格递增顺序将 `token_topk_idx` 写入 `expert_token_topk_idx[expert][slot_idx]`。
   - 结果：`expert_token_topk_idx` 严格按本卡 token 出现序排列，后续 AIV0 发送 `fast_src_metadata` 直接复用同一列表，收发槽位 100% 一致。
3. **删除死代码与多余 fence**：
   - 移除 `dispatch_source_epoch` 字段及其循环内写入与逐专家 `asc_threadfence()`。
   - Pass 2 结束后只执行 1 次 `asc_threadfence()` + `asc_syncthreads()`，立即由 `thread_idx == 0` 发布 `dispatch_routes_ready[core_idx] = next_epoch`。
4. **隐藏 Core 0 `token_dst_metadata` 初始化 + 按核等待 `dispatch_fast_release`**：
   - `dispatch_routes_ready` 发布后，Warp 0 **只等待配对的 `dispatch_fast_release[core_idx] == next_epoch`**（不再等全 32 核）；
   - 同时让 Core 0 的 Warp 1..15 在等待期间重叠完成 `token_dst_metadata` 初始化，随后 `asc_syncthreads()` 进入原有 `send_counts` 和 `fast_src_metadata` 发送。

## 4. AIV1 侧改动：首包前路径裁剪、MTE 直写与策略 B 全程静态归属

涉及文件：`deep_gemm/include/deep_gemm/mega_moe.hpp`、`deep_gemm/include/deep_gemm/layout/mega_moe.hpp`

### 4.1 砍掉首包前不必要内容
- **延后 `CombineReduceState` 初始化**：低延迟模式下仅在进入 `combine_reduce` 前初始化，不在核入口清零栈上大数组。
- **延后 `Jetty::init()`**：`dispatch_urma_write` 路径先用轻量构造函数仅预置 `kCombineWqeDone` 信用，不触发 3200B `urma_jetty_cache` 搬运与 `sq_head`/`cq_tail` 读取；等首包 MTE 发完并释放 `dispatch_fast_release[core_idx]` 后再调用 `jetty.init(...)`。
- **首包独立前置快速通道**：在进入主循环 `comm::wait_until` 之前执行首包 MTE，避免主循环里 `advance_epilogue`（多波 shared Linear1 插队）、`advance_dispatch_pull`（无效 GM 读）和 `backoff(64)` 干扰。
- **单核同步与寄存器计数**：仅紧轮询 `dispatch_routes_ready[core_idx] == current_epoch`，命中后 `DSB_DDR` 并只读本核的 `num_owned_experts`（EP64/E384 下仅 12 个）`dispatch_source_rows` 到栈数组 `dispatch_total_rows`，移除 UB 中的 `ub_dispatch_counts`。

### 4.2 首包 MTE 直写（每张目标卡发满 6 个 Token）
对 `core_idx < kMetadataCores`：
1. 按 `(r_step + rank_idx) % num_owned_ranks` 旋转遍历本核负责的目标卡 `peer ∈ [owned_rank_begin, owned_rank_end)`（跳过本卡 `peer == rank_idx`）。
2. 若目标卡非空且对端 `retired->epoch >= current_epoch - 1`（未退休则跳过该卡首包、留给常规阶段补发，不阻塞 metadata）：
   - 设剩余预算 `rem = kDispatchFastMteTokens`（默认 6，由 `DEEP_GEMM_DISPATCH_FAST_MTE_TOKENS` 控制）。
   - 按 `local_expert` 从小到大遍历该目标卡归属本核的专家（EP64 下为 `0..5`）：
     - `take = min(rem, total)`，将 `slot 0 .. take - 1` 直接通过 **3-slot 流水 MTE**（`input.acts` → `ub_pull_token/sf[stage]` → 对端 `SymBuffer::map` `dispatch_inbox` 行交错地址，`NOTALLOC_CLEAN`）写出，**不经过本地 `dispatch_send`**。
     - 3 个 UB 槽在专家与目标卡间连续滚动复用，无中间 MTE3 排空。
     - 记录 `dispatch_sent_rows[local_idx] = take`，并将 `(peer_base, remote_packet, take)` 记入局部 ready 列表，`rem -= take`。
3. 所有首包 MTE payload 写完后，统一执行 **1 次** `wait_for_stores()` + `DSB_DDR`，依次向 ready 列表中的各 `(peer_base, remote_packet)` 写入 `pack_dispatch_ready(current_epoch, take)`。
4. 立即调用 `release_dispatch_metadata()`（内含 `DSB_DDR` 再写 `dispatch_fast_release[core_idx] = current_epoch`，保证 MTE ready 写先于后续任何 URMA WQE 全局可见）。
5. 执行 `jetty.init(urma_channels, core_idx, jetty_cache_gm)`，进入常规主循环。

### 4.3 常规阶段（策略 B 全程静态归属）
- `AIV1[core_idx]` 继续只负责本核的 `[owned_expert_begin, owned_expert_end)`，按 `local_expert` 优先 → `chunk` 递增 → 旋转目标卡顺序推进。
- 对每个 `(exp, chunk)`，计算 `row_begin = max(chunk * 16, dispatch_sent_rows[local_idx])` 与 `chunk_end = min((chunk + 1) * 16, dispatch_total_rows[local_idx])`：
  - 若 `row_begin >= chunk_end`（已由首包 MTE 发完或为空）：直接跳过；
  - 若跨机 URMA peer：3-slot 流水打包 `[row_begin .. chunk_end)` 到 `dispatch_send` 行交错槽位，写 `pack_dispatch_ready(current_epoch, chunk_end - chunk * 16)` 到 `packet + 0`，提交 1 条连续 payload WQE + 1 条 SO=6/fence/CQE ready WQE；
  - 若同机 MTE peer：直接复用 3-slot 流水 MTE 直写对端 `dispatch_inbox`，去掉原本地 `dispatch_send` 二次中转。
- 非参与核（`core_idx >= kMetadataCores`，如 EP8/16 的多余核）直接释放 metadata、初始化 Jetty 并标记 `dispatch_done = true`。

## 5. 打点口径与验证范围

- 保持 `TIMER_PROTOCOL_VERSION = 11` 与 `timer.py` 解码完全兼容：
  - `AIV_FAST_ROUTES_READY`：本核 `dispatch_routes_ready[core_idx]` 就绪时刻。
  - `AIV_FAST_FIRST_PACKET_ISSUE`：本核首包 MTE 发送开始到全部首包 `dispatch_ready` 发布完成的区间。
  - `AIV_FAST_METADATA_RELEASE`：本核写入 `dispatch_fast_release[core_idx]` 时刻。
  - `fast_packets / fast_rows / fast_payload_bytes`：记录本核首包 MTE 实际触达的专家数、发送 token 数（EP64 下最多 12）与字节数。
- 本地 CPU 单元测试覆盖：行交错偏移与 `pack_dispatch_ready` 单调性/部分 chunk 判定、每目标卡 6 token 顺延与不足 6 边界、有序扫描分配与策略 B 不重不漏覆盖性，以及既有 timer/policy CPU 测试回归。

## 6. 后续备选优化项

1. **AIV0 候选专家早发布**：大 BS 下在保序扫描中途先发布本地专家 0（或凑满 6 个 token 即发布），不等非候选专家扫完。
2. **批量 MTE2 预读路由索引**：将 `routes[0..take-1]` 一次搬入 UB，替代循环内逐行 `asc_load_dev`。
3. **MTE3 管线内保序写 `dispatch_ready`**：验证用 UB 常量 + `asc_sync_pipe(PIPE_MTE3)` + `copy_ub_to_gm` 替代 `wait(kCommDone) + DSB_DDR + asc_store_dev`。
4. **常规 URMA 跨 packet 合批敲 DB + WQE 双缓冲**：将常规阶段“每 1 包（2 WQE）= 1 次 DB + 1 个 CQE”改为每 `K` 包合批敲 DB、仅批尾请求 CQE，配合 `kNumWQEStages = 2` 隐藏 WQE DMA。
5. **策略 A 动态均衡版本对比**：在极端路由倾斜或 EP8/16 场景下，对比策略 B（静态包干）与策略 A（首包静态 + 常规全局分核跳过已发）。
6. **接收端跨机 inbox 双行合读**：利用行交错布局评估恢复跨机 inbox 的同 chunk 连续双行合并 MTE2 读取。
