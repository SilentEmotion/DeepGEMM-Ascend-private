# MegaMoE 算子前时钟对齐

MegaMoE 支持算子前设备时钟校准和定时放行，EP64 默认开启。当前 timer v11 保留 metadata 三段计时及请求提交计时，并增加快启动的本核观察记录。

```bash
bash scripts/pull_and_run_megamoe_ep64.sh --timer 1
```

调用路径为入口脚本 → 集群 runner → `tests/test_mega_moe.py` → `fp8_fp4_mega_moe`。时钟对齐覆盖融合算子的性能采样、正确性主调用和 timer 采集。普通启动可用 `--clock-align 0` 关闭对齐。默认测试配置仍为 H/I=5120/2304、E384、top6、共享专家1、balanced、low-latency、FP8输入/FP4 routed权重/BF16输出。

## 放行位置与时间映射

独立的 HCCL SymmBuffer mailbox 用于校准，采用64组四时间戳样本中的有效最小RTT估计本卡到rank0偏移。所有rank使用共同reference，将放行时刻取整到rank0的1ms tick。默认预留200000 μs，可通过 `--clock-align-lead-us` 调整。

native 在JIT编译完成后调用 `before_launch`。回调先等待当前stream上的输入准备和timer清零完成，执行校准，再在当前stream排队sleep-until-tick，紧接融合launch。JIT冷编译及timer清零不会落在定时放行之后。组内所有rank必须以相同顺序调用；校准超时或错过deadline会报错，不把失效对齐当作成功。

沿用 `allocate_timer(device)` 和既有缓冲大小。测试 helper 在每次 timer-on 调用前清零 buffer；timer-off 传 None，仍走无打点编译特化。

CSV保留本地cycle，JSON根据校准偏移映射到共同rank0 tick参考系，并保存offset、估计误差界和release记录。校准后release时间戳极差不能直接解释成物理跨卡时钟精度。未开启clock时，trace保持原rank-relative坐标。

## Metadata 三段计时

当前每个 AIV0 仍只调用一次完整的 `build_metadata` SIMT VF。`AIV_METADATA` 总区间保留在 CSV 中，在 JSON 时间线上显示为总时长标记；同轨显示三个连续区间：

| 标签 | 内容 |
| --- | --- |
| `AIV_METADATA_ROUTE_SCAN` | 地址表加载、初始化、TopK 扫描和相关等待，直到 scalar 观察到扫描完成 |
| `AIV_METADATA_SEND` | 直到 scalar 观察到所有发送 warp 已提交计数和路由记录 |
| `AIV_METADATA_RECV_PREFIX` | 剩余接收等待、前缀计算、本卡汇总及原有收尾 |

三段共用四个系统时间戳，逐核满足 `SCAN + SEND + RECV_PREFIX = AIV_METADATA`。发送和接收可以在不同 warp 上重叠，因此它们是时间线分段，不能当作三个互不重叠的功能耗时；部分接收计算可能落在第二段。

SIMT 只发布完成标志，scalar 沿用 `asc_get_system_cycle()` 记录边界，不直接混用 SIMT `clock64()`。timer-on 增加标志写入和 scalar 轮询，边界包含观察延迟；不新增 SIMT barrier、fence 或通信排空。该计时适合分析阶段分布，性能对比仍使用 timer-off 测量。

v10 复用 v9 未使用的 work-tag 空间，缓冲大小和原偏移保持不变。解码器继续支持 v4、v8、v9、v10 数据；采集新事件时需使用更新后的 kernel 头文件和 Python 解码器。

## 快启动观察记录

v11 在每个物理核的保留区增加 AIV1 本核记录，仍不改变 timer buffer 大小：

| 标签 | 含义 |
| --- | --- |
| `AIV_FAST_ROUTES_READY` | AIV1 首次观察到本地发送列表就绪 |
| `AIV_FAST_METADATA_RELEASE` | 该 AIV1 发出自己的 metadata 释放通知，不代表其他 owner 已释放或本 rank 已实际开始交换 |
| `AIV_FAST_FIRST_PACKET_ISSUE` | 该 owner 首个快启动 packet 的打包及请求提交区间，不等待远端完成 |

前两个事件在 Dispatch 时间轨显示为瞬时标记，第三个为 issue 区间。`fast_packets`、`fast_rows`、`fast_payload_bytes` 是本轮该 owner 在自身释放前开始构建、且成功提交的前置预算任务最终总数，随相关事件一并导出到 CSV 和 JSON；不能解释成标记时刻的累计量。未承担快启动任务的核可以没有 first-packet 事件。

所有时间均由 scalar `asc_get_system_cycle()` 记录，不新增仅为计时的 CQ 轮询或通信排空。跨核、跨 rank 的首次数据到达、首波 block 覆盖率仍需结合 packet ready、`kDispatched` 和 consumer 的观察，不能从本核释放通知推断。

## 性能采样与统计

原 `--timer 1` 保留10次准备及第11次trace导出。显式追加 `--measure-timer` 后，再做10轮采样预热和30轮正式PMU采样：

```bash
bash scripts/pull_and_run_megamoe_ep64.sh \
  --timer 1 --measure-timer --clock-align 0
bash scripts/pull_and_run_megamoe_ep64.sh \
  --timer 1 --measure-timer --clock-align 1
```

两组固定相同timer、输入、机器、barrier、L2 flush和PMU设置，仅切换clock；建议按off/on/on/off交叉运行，保留所有慢样本。timer=0同样支持 `--measure-timer` 和独立clock开关。PMU只选择 `mega_moe_impl` 的完整task duration，包含原timer尾部flush，排除校准、sleep及host等待；这不是含提前等待的端到端耗时。

每rank原始数据写入 `rankXXXX_msprof.csv`，正式采样的clock元数据写入 `rankXXXX_clock_samples.json`。`kernel_distributions.json` 保存同轮所有rank的max-min极差、最慢rank及全rank样本分布，包含min/max/P50/P95。开启clock时逐轮核对所有rank的reference一致。BS是每rank token数，总BS为其乘实际EP数。

## EP64 部署

180 部署对远端 worker 使用固定命令格式。所有 rank 从同一 Git 快照的 `tests/ep64-clock-align.default` 读取默认值，当前为 `1`。需要关闭对齐做对照时，使用将该文件设为 `0` 的测试快照。在测试 checkout 运行 `bash scripts/launch_megamoe_ep64.sh --timer 1 --routing balanced` 即可。该部署使用 LL 模式、200000 微秒提前量和原生 timer；自定义提前量与额外的 `--measure-timer` 采样需使用支持这些参数的部署。

校准只改变 JSON 的时间坐标，CSV 仍保留本地 cycle；历史 v8 trace 继续按原 work tag 解析。
历史 v3 部署与本分支不能混用 timer buffer 或解码器，更新时须使用同版本的扩展、JIT 头文件和 Python 模块。
