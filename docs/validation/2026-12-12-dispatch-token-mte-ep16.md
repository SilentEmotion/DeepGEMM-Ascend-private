# 逐 token MTE 与 chunk barrier：蓝区16P验证

2026-12-12 UTC，在 `177.31.21.1`、`177.31.25.1` 各8张 Ascend950DT 上验证提交 `914486ce182a89387017974d20550ba0aab191b5`。两台节点退出码均为0，全部16个 rank 的原生 MTE 路径输出对比、额外正确性场景和原始采样检查通过。

## 代码行为

- MTE 首批数据逐 token 从输入经独立 UB 槽直接写目标 rank，不先构造本地 GM 数据包。每个 token 的 activation 和 scale 单独提交；MTE2→Scalar event 只等待该 token 的本地加载完成。
- H=5120 时，一整个 chunk 的16个 token 使用16个不同槽，不逐 token 等待远端 MTE3 完成。16个 token 提交后，本 core 执行 MTE3 pipe barrier，确认 payload 写完，再发布原有 epoch tail；tail 完成后归还槽并继续调度或 URMA。
- barrier 只约束当前 core。其他 core 可先提交其 URMA，所以全局最早 URMA 不必晚于所有 core 的 MTE barrier。
- 接收区按 source 等分，分区内按 expert 的 packet prefix 紧凑排列。描述头保存 expert、chunk 和有效行数；仍保留原有 count、双 bank、retirement、接收重排和 `kDispatched`。GMM1 等待完整 routed block。
- timer v11 将这两个区间分别标为 `AIV_DISPATCH_MTE_TOKEN_SEND`、`AIV_DISPATCH_MTE_BARRIER`；URMA 保留 PACK、WRITE_ISSUE。旧 v9/v10 trace 继续按原语义解码。

MTE 策略仍是每个远端 destination 的 local expert 0、1 的 chunk 0，其余远端 packet 使用 URMA。balanced 场景每 rank 共192个远端 packet：16个 MTE、176个 URMA。全部16个 rank 的 packet 身份、数量和同一 core 的 warm-first 顺序都已核对。

## 配置与采集

每 rank BS=1024、H=5120、I=2304、topk=6、384个 routed expert、1个 shared expert；balanced、V0、URMA Dispatch + Combine、low-latency 开启、RMSNorm 关闭。Python3.11.6、PyTorch2.14.0+cpu、torch_npu2.14.0、CANN9.3.0、driver25.1.rc5；两台节点使用相同通信库。

输入、权重、对称 buffer、JIT 和加载均在采集窗口之前准备。ClockAlign 校准及放行也在窗口之前完成。性能窗口为 AllReduce → 一次 `torch.npu.synchronize()` → 对预分配 `[20000,30000]` BF16 张量执行20次 exp → 连续提交30次 MegaMoE。窗口内不增加同步、读回、测量 buffer 清零或辅助算子，不使用逐次 Event；profiler 在最后一次提交后停止和导出。

逐 rank 从原始 profiler task 记录核对1次 AllReduce、20次 exp、30次目标 kernel，按开始时间排序丢弃前5次，保留25次。16卡共400条。Task Type 为 `KERNEL_MIX_AIC`，由 timeline 的 Task Type 与 kernel 名和开始时间连接；未把不同内核或重叠任务相加。profiler 有 stop-in-RECORD 提示，本次所需的目标30条及上述准备算子数量均已完整核对。

## Kernel/task 耗时

以下均来自 timer-off 的原始 kernel/task duration，单位 µs，标准差使用 ddof=1。

| 版本 | mean | median | min | max | P95 | 标准差 | CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| URMA 基线（be7bed7） | 782.091 | 782.572 | 760.588 | 797.658 | 793.478 | 7.721 | 0.987% |
| 逐行等待 MTE 原型（525905d） | 819.714 | 819.793 | 809.982 | 827.329 | 824.046 | 2.847 | 0.347% |
| 逐 token MTE + source 紧凑布局（914486c） | 765.272 | 764.060 | 727.383 | 816.367 | 794.035 | 19.037 | 2.488% |

新版相对 URMA 基线的跨卡样本均值下降约2.15%，但 P95 略高、CV 增大；逐次取最慢 rank 的均值也从787.907升至791.523 µs。因此本轮不认定为稳定加速，用户也已取消必须快于原版的要求。新版还同时包含 source 紧凑布局，不能把所有差异单独归因于 barrier 调整。

新版每卡25条样本：

| rank | mean | median | min | max | P95 | 标准差 | CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 765.577 | 754.744 | 730.698 | 816.367 | 813.662 | 27.039 | 3.532% |
| 1 | 764.854 | 758.467 | 731.087 | 804.742 | 801.682 | 22.880 | 2.991% |
| 2 | 764.637 | 758.756 | 730.501 | 803.085 | 797.223 | 22.501 | 2.943% |
| 3 | 764.580 | 758.204 | 728.772 | 806.727 | 798.515 | 23.072 | 3.018% |
| 4 | 764.768 | 761.837 | 736.121 | 794.000 | 786.868 | 17.090 | 2.235% |
| 5 | 764.665 | 764.264 | 734.395 | 793.856 | 790.469 | 17.520 | 2.291% |
| 6 | 764.676 | 768.933 | 736.152 | 792.144 | 788.243 | 16.103 | 2.106% |
| 7 | 765.179 | 764.197 | 742.112 | 786.930 | 783.126 | 13.094 | 1.711% |
| 8 | 765.986 | 768.079 | 727.383 | 803.156 | 799.920 | 22.931 | 2.994% |
| 9 | 766.020 | 766.030 | 731.626 | 800.946 | 797.951 | 21.681 | 2.830% |
| 10 | 766.122 | 764.556 | 733.372 | 793.994 | 788.144 | 19.372 | 2.529% |
| 11 | 765.944 | 769.837 | 733.061 | 795.872 | 794.263 | 21.401 | 2.794% |
| 12 | 765.348 | 767.004 | 735.091 | 790.027 | 787.025 | 15.117 | 1.975% |
| 13 | 765.294 | 766.982 | 733.874 | 797.050 | 793.576 | 18.945 | 2.476% |
| 14 | 765.516 | 763.474 | 743.294 | 789.779 | 788.449 | 12.951 | 1.692% |
| 15 | 765.191 | 762.219 | 750.102 | 790.216 | 781.555 | 10.624 | 1.388% |

新版均值最快 rank=3，最慢 rank=10；逐次跨卡极差最大69.395 µs，明显高于基线的26.537 µs。新版每卡均值范围764.580–766.122 µs。独立的 task wait 均值为0.053832 µs；未采集端到端耗时。完整每卡及跨卡统计保存在 statistics.json。

## 细粒度 trace

以下来自性能窗口外的一次 timer-on 诊断，时间以 ClockAlign 共同参考点为零，不能当成 timer-off kernel 耗时。

rank0 最早 MTE chunk：core=9、expert=265、chunk=0、peer=11、16行。TOKEN_SEND 为18.907–32.286 µs，chunk barrier及 epoch tail 发布为32.304–38.364 µs。本 rank 的 metadata 最晚在27.800 µs结束，因此该 MTE 提交区间与 metadata 重叠。TOKEN_SEND 只是标量发起区间，不代表首个 token 已到达；BARRIER 包含先前 MTE3 任务的等待及 tail 传输。

| rank0 诊断指标 / µs | URMA 基线 | 逐行等待 MTE 原型 | 新版 |
| --- | ---: | ---: | ---: |
| metadata 最晚结束 | 24.542 | 25.471 | 27.800 |
| 最早 URMA WRITE_ISSUE 开始 | 32.632 | 32.919 | 34.388 |
| 首个 routed GMM1 对应 block 的最后 kDispatched 发布结束 | 125.846 | 188.045 | 101.909 |
| 首个 routed GMM1 开始 | 127.276 | 189.557 | 103.339 |
| timer-on kernel span | 866.833 | 881.170 | 811.905 |

新版 rank0 首个 routed GMM1 在103.339 µs开始，所需32个 core 的该 block 发布均在101.909 µs前结束。此处32个 core 是对现有 kDispatched 的核对，不是新增的跨 core MTE barrier。全部16个 rank 均核对到同一 core 的 MTE barrier 结束先于其后续 URMA PACK。

新版 timer-on kernel span 范围796.619–823.178 µs；跨 rank 时钟校准误差上界最大2.300 µs，定时放行偏差最大0.001 µs。同 rank 比较使用同一时钟 offset。

已导出每 rank JSON/CSV，并合并为 `ep16-clock-aligned-native-trace.json`（16 rank，含进程名和共享时间基准），可直接用 Perfetto 打开。合并文件含91,679条事件，约12.75 MB。

## 验证边界与证据

- 主场景及额外 `(17, balanced)`、`(128, skew)`、`(1024, skew)` 均通过与相同输入/权重的原生 MTE Dispatch + Combine 路径输出对比。额外场景各重复3次，包含有效行不足16的尾部、多 packet、零行 expert 和重复 epoch。它们均在性能窗口外执行。这是通信路径对比，不是独立数学参考验证。
- 15项 timer CPU 检查、5项 runner CPU 检查和2个 C++ fixture 通过；独立审查后修复 timer 版本检查遗漏。硬件覆盖本次H=5120，较大 hidden 的 wave 复用未在本轮设备测试。
- 紧凑布局初版18d9e82曾因 `__ubuf__` scalar 声明被 CANN 拒绝，63cf920改为对齐数组；逐 token 初版d3027d8曾因设备 `min` 不支持 constexpr 被拒绝，914486c改为编译期条件表达式。失败版本没有有效性能结果，日志保留；本报告只把914486c称为新版本实测。
- 启动前重新确认16卡无进程，运行期间未停止其他任务或重置设备。本次不提供设备独占锁保证。
- 基线及旧 MTE 原型也是同一21/25节点和相同采集流程；旧原型两台退出码0。基线原始 SSH 包装丢失最终退出状态，但16卡结果及全部原始记录已核对，不把它记为观察到退出码0。

新版本扩展 SHA256：`a617f8cb690f109454bb679993f34dbd9ea4bd88fad23d6c2c3d541985d5dc46`。所有16卡扩展一致，头文件哈希逐个与被测提交清单核对。

libhccl.so SHA256：`d6f06885917872e3b892e20ee88adea19f3fe994c3a2e2bd3df95c8bce3d12c4`。

libhcomm.so SHA256：`e42456a37524bf59a68e5b3fc37ee33d4d8979aa8aa51d0a36f8a6768a06bb37`。

证据包 SHA256：`9cccc4b215314f8216acb5d49b47ace475f4192936c7fd5066a9f18f3eeb16b2`，129个文件均逐个校验。

合并 trace SHA256：`1e7ee18256cb537d1e3cb9227ff07fbf21b4901b8480be93430790ec17cecfe5`。

原始采集仍保存在21/25两台节点的 `/tmp/codex-megamoe-hybrid-tokenfix-20261212`。本地证据保存在 `artifacts/blue16-hybrid-compact-20261212/tokenfix`，包含 statistics.json、send-timing-analysis.json、SHA256SUMS、各 rank 的原始 task CSV 和 JSON。
