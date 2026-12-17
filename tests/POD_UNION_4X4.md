# POD Union EP64 两阶段 MegaMoE

适用前提是 EP64 经过 8 个 Union 物理口，每口对应连续的 8 个进程组 rank。进程组 rank 0–31 为第一组，32–63 为第二组。端口映射请从 POD 部署拓扑取得。EP32 可用于两种同步模式的功能和耗时对照，按 0–15 与 16–31 分组，映射为每组两个物理口。HCCL host ID 用于建立 URMA 通道，两份映射按同一进程组 rank 顺序传入。

| 阶段 | Dispatch | Combine |
| --- | --- | --- |
| 0 | 各 rank 拉本组来源的 token 与 scale | 各 rank 将本阶段生成的 routed BF16 行写回本组 |
| 1 | 各 rank 拉另一组来源的 token 与 scale | 各 rank 将本阶段生成的 routed BF16 行写回另一组 |

每阶段按 expert 组织 M-block，允许 Dispatch、GMM1、SwiGLU、GMM2 和 Combine 在阶段内重叠。每个 AIV1 发完阶段 0 的 Dispatch 和 Combine 后，提交剩余 URMA WQE、收完 CQ，并排空 MTE3。两版在排空后按不同的范围切换。

| 模式 | 何时开始跨组 |
| --- | --- |
| `v2` | 当前 AIV1 排空即可开始 |
| `v3` | 同一 rank 的 32 个 AIV1 都排空才开始，零行 AIV1 也参与 |

各版都允许不同 rank 的阶段交错。GMM2 ring 回绕等 `kCombineSent` 放行，阶段 0 的最后一个窗口可以在不足 16 blocks 时收口。路由元数据和小控制消息可以跨组，最终仍通过 Combine sentinel 发布全量结果，并按 top-k 槽顺序归约。

## V4 固定 M-block

`union_sync='v4'` 保留全互拉时每个专家的 M-block 数量和每块有效行数。偶数专家按组内、跨组排源行，奇数专家反过来。相邻同组的纯块共用一个通信段，当前 AIV1 排空后切组。任意路由下，两个来源组的边界落在块内时，该块只分通信、不分 GEMM。

以 M128/N512 下 EP64 balanced 的 rank 0 为例，每专家按 `BLOCK_M=128` 划分逻辑 M-block，48 槽 ring 最多可容纳 48 个 routed M-block（对应 BS1024 balanced 的 6 专家 × 8 块）：

| BS | 每专家的原版块 | V4 通信顺序 | V5 调度路径 |
| --- | --- | --- | --- |
| 32 / 64 / 128 | 一块，有效 32 / 64 / 128 行 | 各块先填本组一半行，再填跨组一半行；凑齐块后算一次，跨组写回后补组内写回 | 两阶段分块（12 块 ≤ 48），快启动 D1，严格 D1 → D2 → C1 → C2 |
| 256 | 两块，各 128 行 | 奇偶专家交替按组内/跨组切段 | 启用 V5 快启动 + 严格四阶段 D1 → D2 → C1 → C2（12 块 ≤ 48） |
| 512 | 四块，各 128 行 | 相邻同组纯块合并切段 | 启用 V5 快启动 + 严格四阶段 D1 → D2 → C1 → C2（24 块 ≤ 48） |
| 1024 | 八块，各 128 行 | 相邻同组纯块合并切段 | 启用 V5 快启动 + 严格四阶段 D1 → D2 → C1 → C2（48 块 ≤ 48） |
| 2048 | 十六块，各 128 行 | 相邻同组纯块合并切段并按 ring 窗口回绕 | 超过 48 槽 ring，回退两阶段 ring 回绕（D1/C1 → 排空 → D2/C2） |

混合段只在跨组行也写入后发布 `kDispatched`。V4 混合段中跨组 Dispatch 和跨组 Combine 按块重叠，跨组排空后补组内 Combine，两个组都写完才发布 `kCombineSent`。长混合段最多留一个 16-block 完成窗口，纯块保留原来的窗口回绕。V4/V5 的跨组放行仍然以当前 AIV1 为单位。

## V5 两阶段 Metadata + 延后组内 Combine

`union_sync='v5'` 将 Metadata 也彻底拆分为 **Phase A（仅本组 32P）** 与 **Phase B（仅跨组 32P）**，不需要 `pod_v4_segments` 和 core 0 串行建调度表：

1. **Phase A（`M1 + D1`，仅本组 32P）**：`AIV0` 的 `build_metadata` VF 本地一次扫描 `topk_idx` 缓存全部专家的发送路由（`expert_send_meta` + `expert_token_topk_idx` + 本地 `token_dst_metadata`），但**只向本组 32P 发送** `expert_recv_count` / `fast_src_metadata`，并**只等待本组 32P 计数**。本组前缀建完即发布 `kMetadataPrefixesReady` 启动全量 Phase 0 的 `D1` 早拉；`pod_phase0_blocks` 汇总后 `AIV0` 立即退出 VF，唤醒 `AIC` 和 `AIV0` 权重流水提前进入 Phase A 路由 GMM 计算。
2. **Phase B（`M2` 藏入 D1 尾部 + `D2`，无跨核屏障）**：`AIV1` 优先把本核 `D1` 全部 MTE2/MTE3 指令下发完后，**不先排空 D1 的 MTE2/MTE3，也不做 32 核屏障**，立刻按同核归属（各核发送各自 AIV0 缓存的跨组专家，本地缓存读）在 `PIPE_S` 发出跨组 `M2`，与在途的 `D1` DMA 尾部并行重叠；`0..kNumExpertsPerRank-1` 号 `AIV1` 在 `metadata_ready` 后即以无队头阻塞 bitmask 轮询本地跨组 `recv_count` 并汇总写入 `routed_m_block_count`。待 `M2` 汇总完成且本核 `D1` 排空后再进入 `D2`，`AIC`/`AIV0` 做完 Phase A GMM 后无缝衔接 Phase B GMM。
3. **Combine（`C1 → C2`）与 >48 块安全回退**：
   - 总 routed M-block 数不超过 48 槽 ring（涵盖 M128 下 BS ≤ 1024 balanced 及多数 skew 场景）时，严格按 **M1+D1 → 排空 → M2+D2 → 排空 → C1 → 排空 → C2** 执行，全程任意时刻单卡仅与单一 32P 组通信；空阶段自动跳过冗余排空。
   - 超过 48 槽 ring（如 BS2048 或极端 skew）时，若 `phase0_blocks <= 48` 则在 `M2` 完成后先排空 `C1` 再跑 `D2/C2`，若 `phase0_blocks > 48` 则 Phase A 内允许 `D1/C1` 窗口回绕、排空后再发 `M2` 进入 `D2/C2`，同样严格不混组、无死锁。

## 启用

在每个 rank 用同一份端口映射和模式构造 buffer，派生视图可从 base buffer 继承。端口 ID 允许任意编号，连续的每 8 个 rank 必须使用同一 ID，各区段的 ID 必须互异。提供端口映射时，`union_sync` 默认选择 `v3`。

```python
sym = deep_gemm.SymmBuffer(
    group, num_experts, capacity, num_topk, hidden, intermediate_hidden,
    num_shared_experts=num_shared_experts, union_port_ids=rank_union_ports,
    union_sync='v4',  # 保留原版 M-block，按相邻同组的块切换
)
sym.prepare_combine_urma(rank_hosts)
deep_gemm.fp8_fp4_mega_moe(
    y, l1_weights, l2_weights, sym,
    shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
    low_latency=True, combine_urma=True, timer=timer,
)
```

开启两阶段但使用 MTE Combine 时，省略 `prepare_combine_urma` 并传 `combine_urma=False`。全互拉基线使用单独构造的 buffer，省略 `union_port_ids`。所有组合使用同一组输入、权重、物理 rank 映射和 timer v4。阶段切换等待记入 AIV1 lane 的 `AIV1_SCHED_POLL`。

## 从 EP64 runner 切换

v2、v3、v4 和 v5 共用支持这些模式的 wheel。JIT 按模式分别编译并缓存 kernel。在协调节点上用同一个 `$WHEEL` 生成两个 run 目录。`$HOSTS` 是按 rank 顺序排列的 8 台主机地址，`PORT_ORDER` 是同一顺序下的 8 个物理 Union 端口 ID。每一项对应主机上的连续 8 个 rank。

```bash
python tests/run_dispatch_pair_ep64.py prepare "$RUN_V2" \
  --hosts "$HOSTS" --wheel "$WHEEL" --port "$PORT_V2" \
  --union-sync v2 --union-port-order "${PORT_ORDER[@]}"

python tests/run_dispatch_pair_ep64.py prepare "$RUN_V3" \
  --hosts "$HOSTS" --wheel "$WHEEL" --port "$PORT_V3" \
  --union-sync v3 --union-port-order "${PORT_ORDER[@]}"
```

按现有 EP64 流程在 8 台节点启动对应的 run。所有节点使用同一个 run 目录，节点编号依然是 0–7。模式和端口映射写入 run 的 manifest，`audit` 会核对各 rank 记录的模式。省略两项 Union 参数可准备全互拉基线。

## 验证

- CPU 检查运行实际的专家游标、任务调度器和完成窗口计算。从仓库根目录执行。
  ```sh
  c++ -std=c++20 -Itests/timer_cpu_stubs -Ideep_gemm/include \
      tests/pod_union_schedule_cpu.cpp -o /tmp/pod_union_schedule_cpu
  /tmp/pod_union_schedule_cpu
  ```
- POD 正确性对拍使用 EP64，H=5120、I=2304、384 routed experts、top-k=6、一个共享专家。先跑 BS256、1024 的 balanced 和 skew，再跑 BS2304 balanced 覆盖 48-block ring 回绕。另造一个阶段 0 无 routed 行的用例，同一 buffer 连跑不同路由以检查 v3 到达计数每轮清零。
- POD 性能用每轮 64 rank 中最慢的整核耗时。先对照全互拉 URMA 和两阶段 URMA，再用两阶段 MTE 看 Combine 后端的差异。同时采物理口吞吐，核实同一阶段的两组流量能一起跑到预期带宽。
