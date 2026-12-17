# 仅关闭 write Dispatch、保留 URMA/PACKED Combine 的 EP64 对照

本次 AIV_METADATA 的 6144 个样本均值为 **16.552896 μs**，P95 为 **24.161850 μs**，最大值为 **30.785000 μs**。实际 JIT 确认 `dispatch_urma_write=false`、`DEEP_GEMM_COMBINE_URMA=1`、`DEEP_GEMM_PACKED_COMBINE=1`。它验证了保留两项 Combine 开关也能取得约 16.6 μs 的 metadata 均值；本次关闭了 write Dispatch，不属于原 write Dispatch 优化目标的验收通过。

## 配置与代码身份

设备代码为 `e7e6fd09d39a9a585f5de876ec6daea27fae8413`，运行源码与 d6992f3 一致；后续分支提交只更新报告。复用此前 write 开启测试的同一 runtime 包，8 台核对全部 runtime manifest 文件，不重建或改动设备代码。

| 项目 | 本次值 |
| --- | --- |
| 规格 | EP64、BS256、H5120、I2304、TopK6、384 routed experts、1 shared expert |
| 路由、调度 | balanced、V0、low_latency、关闭 RMSNorm |
| Dispatch | native，`dispatch_urma_write=false` |
| Combine | URMA，PACKED_COMBINE 开启 |
| 扩展 SHA256 | `1e7d9aa13462706fdbd2194ae0440b04eb3b97dc85354fe4325770943c1068a9` |
| 实际 timer JIT source SHA256 | `9f9427299976590b51518b3da2c69c83ef972efcf6d6f850cc99d2312242047a` |
| 实际 timer JIT object SHA256 | `cba81dccfcb3b9f240fd41d3d75e622a41c363d75991756fd5131e8f6b28192e` |
| 测量方式 | timer 开启，3 次预热，3 次独立 ClockAlign 放行，lead 200000 μs |

每次测量通过 `before_launch` 回调紧邻 MegaMoE 内核执行 ClockAlign 放行；timer 在进入回调前清零。3 个 timer 和输出 buffer 预分配，全部三轮完成后才读回 timer、检查输出和导出文件。启动前按每 60 秒一次的授权规则检查 64 卡占用，全部空闲才运行；本次第一次占用检查即全部空闲。硬件健康信息记录，不作为启动门槛。

## 正确性、采集进程失败与离线复核

`ep64-bs256-dispatchoff-correctness` iteration 1通过：64 卡、8 组输入各 2 次，共 **1024 次输出检查**，所有节点退出 0；实际 timer 关闭 JIT 的两项 Combine 宏为 1、Dispatch 模板开关为 false。参考为同输入、同权重的 native MTE Dispatch + Combine 融合路径，不是独立数学参考。

随后 `ep64-bs256-dispatchoff-aligned` iteration 1实际执行了三轮采集，64 卡三轮输出检查均通过，192 份原始 timer JSON 和 192 份 CSV 均已保存。但我新增的 trace 校验错误地要求 AIV_METADATA 位于 `core*6`，实际 exporter 的 AIV0 轨道是 `core*6+1`。64 个 worker 因该断言退出，8 台节点退出码均为 **1**，原始 capture 状态 **FAIL 保留**，没有改写成原进程通过。

`ep64-bs256-dispatchoff-aligned-recovery` iteration 1在离线复核中通过，未加载 NPU 库、未重跑内核。复核内容包括：

- 全部 192 个 JSON 与先前只读审计记录的 SHA256 一致。
- 每份 CSV 恰有 32 个不同 core 的 AIV0 AIV_METADATA，共 6144 个唯一 `(rank, sample, core)`；逐项核对周期差除以 1000 等于 JSON 时长，周期起点加拟合 offset 后也与 JSON 时间戳一致。
- 全部 JSON 为 timer protocol 11、rank0-calibrated，逐轮 clock_alignment 与保存的原始 ClockAlign 记录相同。
- 每份原始 CSV 有 96 个不同 kernel lane，JSON 有 64 个可见 kernel 标记；kernel span 与原始 96 lane 的最早开始、最晚结束一致。
- 64 卡 timer JIT 的 URMA/PACKED 宏均为 1，write Dispatch 参数为 false；全部 trace 的 write Dispatch 发送事件为零。write 路径 packet 发送顺序检查不适用于本次 native Dispatch。
- 当前 runtime manifest 与原包一致，自身 worker 已全部退出；192 个采集输出比较已通过。

离线证据状态为 **PASS**，与原采集进程 **FAIL** 分别报告。没有启动正式 profiler 性能测试。

## AIV_METADATA 统计

标准差使用 ddof=1，P95 使用排序后的线性插值。每卡 96 个样本，每轮 2048 个样本；全池不筛卡、不筛 core、不筛轮次。

| 分组 | Count | Mean μs | Median μs | Min μs | Max μs | P95 μs | 标准差 μs | CV % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全池 | 6144 | 16.552896 | 15.615000 | 9.565000 | 30.785000 | 24.161850 | 3.590012 | 21.688118 |
| 第 0 轮 | 2048 | 16.479402 | 15.519000 | 10.867000 | 29.308000 | 23.501400 | 3.346440 | 20.306804 |
| 第 1 轮 | 2048 | 16.323919 | 15.334500 | 9.565000 | 30.785000 | 23.792450 | 3.724835 | 22.818266 |
| 第 2 轮 | 2048 | 16.855368 | 15.891500 | 10.640000 | 30.221000 | 24.664450 | 3.668064 | 21.761992 |

以下为逐卡三轮均值，单位 μs；列号为节点内卡号，行首列出全局 rank 范围。

| ranks | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–7 | 13.963250 | 14.089115 | 13.962813 | 14.082417 | 18.022115 | 16.577833 | 17.305490 | 16.635740 |
| 8–15 | 14.749927 | 14.805396 | 15.721052 | 15.285698 | 16.547844 | 19.888927 | 17.106719 | 21.662813 |
| 16–23 | 16.022010 | 16.133854 | 15.884771 | 15.306292 | 19.663542 | 17.968958 | 18.392010 | 23.483406 |
| 24–31 | 15.139250 | 14.321646 | 15.565708 | 15.265365 | 19.148823 | 18.318208 | 21.173406 | 17.218167 |
| 32–39 | 14.339844 | 15.411635 | 14.011813 | 14.199302 | 17.943854 | 16.393302 | 20.030198 | 17.993531 |
| 40–47 | 13.514510 | 14.515802 | 16.649646 | 14.341760 | 17.718521 | 19.699521 | 19.173490 | 17.552750 |
| 48–55 | 13.901750 | 13.578479 | 15.046500 | 14.121083 | 17.903021 | 18.788833 | 16.025354 | 17.078948 |
| 56–63 | 13.996635 | 13.908802 | 13.732229 | 13.011865 | 17.648573 | 17.560177 | 21.744969 | 18.436104 |

最快三轮 metadata 均值卡为 rank59（13.011865 μs），最慢为 rank23（23.483406 μs）。统计 JSON 还含全部 64 卡的 mean、median、min、max、P95、标准差、CV，以及全部 192 个逐卡逐轮分布；6144 条明细保存在 `metadata_per_core.csv`。报告中的 kernel span 快慢卡与 metadata 快慢卡是不同指标。

三轮拟合时钟模型下的放行 skew 均为 1 cycle，校准误差上界分别为 2.664、2.640、2.636 μs；可见 kernel lane 的最早开始跨卡跨度分别为 0.306、0.890、0.750 μs。1-cycle skew 不代表实际跨卡精度达到 1 cycle。

本次 timer-on kernel span 共 192 条，mean 298.444057 μs、median 298.447000 μs、min 289.008000 μs、max 308.629000 μs、P95 304.080800 μs、标准差 3.752426 μs、CV 1.257330%。这是插桩 trace 包络，不是 timer 关闭 profiler task 耗时、等待时间或端到端耗时。

## 与已有测量的比较

| 配置 | write Dispatch | URMA Combine | PACKED Combine | AIV_METADATA Mean μs | P95 μs | Max μs |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 此前目标配置 | 开 | 开 | 开 | 22.189053 | 30.490850 | 36.075000 |
| 本次单开关对照 | 关 | 开 | 开 | 16.552896 | 24.161850 | 30.785000 |
| 用户指定已有 native 记录 | 关 | 关 | 关 | 17.366607 | 25.090550 | 33.388000 |

本次与此前目标配置使用同一运行包、同样 shape、3 次预热和逐次 ClockAlign 流程，只切换 write Dispatch；均值相差 5.636157 μs（相对此前值低 25.400619%）。两组在不同时段采集，不能把全部差值归为 packet prefix、某个 fence 或某段算术的独立成本；write 开关也会改变 AIV1 并发通信和访存行为。

本次结果支持用户提出的判断：取得约 16 μs 的 metadata 均值并不要求关闭 URMA Combine 和 PACKED_COMBINE。但它不量化两项 Combine 开关各自的开销：指定 native 记录采用另一运行包、5 次预热，且采集时间不同。详见[已有 native 记录核验](2026-12-17-native-write-metadata-comparison.md)。原 write Dispatch 开启配置仍是 22.189053 μs，尚未通过 <20 μs 优化目标。

## 原始证据与复核入口

已保存 **664 个原始文件，105264357 bytes**，逐文件 SHA256 核对通过，包括 192 份 JSON、192 份 CSV、每卡正确性/JIT/ClockAlign 回执，以及各节点原始退出码和实际采集脚本。用户指定的绿区 Windows 报告目录为：

`C:\Users\l00654177\Desktop\URMA技术报告\megamoe\ep64_bs256_e7e6fd0_dispatchoff_clockalign_timer_recovered`

- `evidence-manifest.json` SHA256：`afefc0f01db012d670edac7e880a1e26aa9e444723fe7640aee248ee5fe70956`。
- `timer-manifest.json` SHA256：`a79b87d06c77c0215a23109179ac3203047f7b307199ef90175c4daa1dd45a72`。
- 同目录 `EVIDENCE_SHA256SUMS`、`TIMER_SHA256SUMS` 可逐文件复核；`original-capture-result.json` 保留原 FAIL，`offline-evidence-certification.json` 和 `experiment-result.json` 记录离线证据通过。
- `statistics.json`、`metadata_per_core.csv`、`per_trace.csv`、`report.md` 提供完整统计。绿区会话状态位于 `dispatchoff-aligned-evidence01/`、`dispatchoff-aligned-recovery01/`；原采集状态在 `dispatchoff-alignedtimer01/`。

测试脚本在 CrossZoneScript 当前会话分支本地提交，采集脚本 `b182eeb`，校验修复及离线复核脚本 `9e0df53`，均未 push。运行时不需要修改生产代码。
