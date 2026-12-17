# 指定 native 运行与 write Dispatch 的 AIV_METADATA 对比核验

指定目录的 6144 个样本全池均值为 **17.366607 μs**，中位数为 **16.286500 μs**。核对的核心源码和计时辅助文件当前哈希与我们一致，但该运行关闭 write Dispatch、URMA Combine 和 PACKED_COMBINE；我们的 **22.189053 μs** 来自三项均开启的目标配置。相同源码生成了不同通信路径的内核，两个数不能作为相同配置的测量冲突。

用户指定目录：`/share/c00996840/ep64-fixed/run-evmeta-d6992f3-native-20261217_160547/`。本次仅只读检查既有记录、静态分析关联脚本和复算周期差，没有执行对方脚本或重跑 NPU。我们对应的运行、代码身份及原始证据见[恢复版本测试报告](2026-12-17-restored-dispatch-metadata.md)。

## 样本与数值复算

读取全部 64 卡 metadata、192 份原始周期 CSV 和 192 份 timer JSON，合计 448 个文件并记录逐文件 SHA256。每份 CSV 恰有 32 个不同 core 的 AIV0 AIV_METADATA，3 轮合计 6144 个唯一 `(rank, sample, core)`。使用 `(end_cycle-start_cycle)/1000` 重算时长，1000 cycles/μs 与导出 metadata 及双方相同的 timer.py 一致；每个时长都与 JSON 的 dur 和 metadata.per_round 对应值核对，通过。

| 全池统计 | 指定 native 运行 μs | 我们 write/URMA 运行 μs |
| --- | ---: | ---: |
| 样本数 | 6144 | 6144 |
| Mean | 17.366607 | 22.189053 |
| Median | 16.286500 | 21.659500 |
| Min | 10.457 | 12.287 |
| Max | 33.388 | 36.075 |
| P95 | 25.090550 | 30.490850 |
| 标准差（ddof=1） | 3.857308 | 4.513673 |
| CV % | 22.211064 | 20.341890 |

| 轮次 | 每组样本数 | native Mean μs | write/URMA Mean μs |
| --- | ---: | ---: | ---: |
| 0 | 2048 | 16.935283 | 22.253215 |
| 1 | 2048 | 18.033060 | 24.177293 |
| 2 | 2048 | 17.131479 | 20.136651 |

指定目录的 rank0 三轮均值为 15.592771 μs；全池中位数为 16.286500 μs，因此已有记录中存在接近“16 μs”的统计量，但没有证据确定原说法引用的是哪一个。若按本任务要求的 6144 样本池均值，准确值为 17.366607 μs。该运行最快三轮均值卡为 rank50（12.975740 μs），最慢为 rank12（27.060240 μs）；不能用单卡或快卡代表全池。

## 实际运行参数和 JIT 身份

双方 shape 均为 EP64、BS256、H5120、I2304、TopK6、384 routed experts、1 shared expert、balanced、low_latency、V0，timer 开启、profiler 关闭。指定目录的以下开关在全部 64 卡 metadata 中一致，并与其 JIT kernel.asc 的宏和模板参数相符：

| 参数 | 指定 native 运行 | 我们的目标运行 |
| --- | --- | --- |
| dispatch_urma_write | false | true |
| combine_urma | false | true |
| DEEP_GEMM_COMBINE_URMA | 0 | 1 |
| DEEP_GEMM_PACKED_COMBINE | 0 | 1 |
| timer 模板参数 | true | true |
| timer warmup 次数 | 5 | 3 |
| ClockAlign lead | 200000 μs | 200000 μs |
| 实际 JIT 额外语言参数 | -std=c++20 | -std=c++20 后接 -std=c++17 |

指定 native timer object 为 127904 bytes，SHA256 `3c5edefc4a585df001e9df07819ce3a11f15a84555d21b68523930a20acaa5eb`；我们的实际 write/URMA timer object 为 165000 bytes，SHA256 `eca77d2b5a2517635197af6bd7278f9a8fbb8df7ccf4222b3ab46e8080d18452`。双方 object 的宏和 dispatch 模板布尔值不同，不是同一内核二进制。对方 `_C` 扩展 SHA256 为 `57e0db91c57add08e94ea4a2dad34626ebd98c077564ab335c390ae82e4f677d`，也与我们记录的 `1e7d9aa13462706fdbd2194ae0440b04eb3b97dc85354fe4325770943c1068a9` 不同。

对方 192 份 trace 中没有 write 路径的 AIV_DISPATCH_MTE_TOKEN_SEND、AIV_DISPATCH_WRITE_ISSUE 或 AIV_DISPATCH_MTE_BARRIER 事件；我们的每份 trace 分别为 160、224、160 个，与机内全 MTE、跨机前两 packet MTE 后续 URMA 的目标路径一致。

这些开关会改变 AIV_METADATA 内部的工作：PACKED_COMBINE 控制 earlier-expert 计数归约、return prefix 和 packed return route；dispatch_urma_write 控制 source packet directory、inbox prefix 发布及相关 fence。因而差异不只发生在后续 Combine 网络发送阶段。此次未做同一时段、同一脚本只切换一个开关的成对重跑，不将 4.822446 μs 的均值差全部归因于某一开关或某一个阶段；warmup 和编译参数也同时存在差异。

## 源码与计时边界核对

对方 JIT include 指向 `/share/c00996840/ep64-fixed/rev-d6992f3/src/build/lib.linux-aarch64-cpython-312/deep_gemm`，与我们实际 runtime/source 下的以下文件当前哈希逐一相同：

| 文件 | SHA256 |
| --- | --- |
| include/deep_gemm/comm/mega_moe.hpp | `7233198af9b0f5334d524215872208b8fe1ba08dbbf286886d2ab614b765339d` |
| include/deep_gemm/layout/mega_moe.hpp | `534a25e456ccf6b96c4666c51394c3c12d14c3970d50a38ead9a3eba8325c6cf` |
| include/deep_gemm/mega_moe.hpp | `a2111a9dd0348db8e283d9145a532e76fafbb83d2e5d9f546deab7e45c9f1e61` |
| include/deep_gemm/mega_moe_timer.hpp | `47c4b59dc1687520198eb656d430b8d430d05cb7081bb2b0d7dd802fb9f5a8a6` |
| include/deep_gemm/clock_align.hpp | `43619d122c00dc7de18f97d9ed18cec91e522f286ad93de064d4f14f7d1481f0` |
| mega/timer.py | `dd154825e1ac2c204d3ea1c24a8e60066d8a2cc4c424cdeeddd7c8a2f1e9bd40` |
| mega/clock_align.py | `7356e9b21f6404629daef4549aed8061dc4933f118a48d268673f176907e3602` |

对方 `rev-d6992f3/src/tests/test_mega_moe.py` 与我们 runtime 中的同名辅助文件 SHA256 也相同，为 `303e3dc7f32d85b6dd937045bd648d307e51cdb95ea1c2a5123c4d27ede63930`。这些是检查时文件身份，不是完整的历史构建快照证明；历史运行参数另有已保存 metadata 和实际 JIT 源/object 交叉支持。

关联脚本 `evmeta.py` SHA256 为 `7215c238c0e79bc3a9a03750d3b0f77b495faf4c066647ba0300ff56eb53e7fb`。静态分析确认第 135 行的 `align.launch` 上下文中，第 137 行以 timer 和 `before_launch=aligned_launch` 调用 run_fused。相同的 run_fused 辅助实现会在进入放行回调前清零 timer，因此不能断言对方没有使用 ClockAlign 或错误地把对齐等待计入 metadata。

但第 144 行 export_trace 只传入 rank，没有传入 clock_alignment；全部 192 份 JSON 因而显示 rank-relative，clock_alignment 为空。metadata 中记录 release_skews_cycles=[1,1,1]，但原始 JSON 未保存每轮校准/放行信息及误差界，不能像我们那组独立核对这些字段。阶段时长是同一 core 上周期差，缺失 offset 不改变上述时长复算；导出字段缺失也不等于没有做放行。

## 证据位置与结论适用范围

绿区会话 `.state/67f0f321-c089-4608-a60c-034225b69de0/` 中保存：

- `evmeta-comparison-metadata01/result.json`：64 卡参数值、JIT 宏/模板与 object 身份。
- `evmeta-comparison-raw02/result.json`：6144 样本重算、逐卡/逐轮统计、448 文件哈希、当前源码和实际 JIT 对比。
- `evmeta-comparison-harness01/result.json`：导出参数及已有 URMA 对照指针核对。
- `evmeta-comparison-release01/result.json`：实际放行回调链和 run_fused 辅助文件哈希。

已有 `latest_evmeta_d6992f3_urma.txt` 指向 `run-evmeta-d6992f3-urma-20261217_015232`，核查时没有任何 rank metadata，无法提供完整的同配置对照。

本次验证支持“相关核心源码相同”及“native 模式可取得这组较低时长”，没有推翻 write Dispatch + URMA Combine 目标配置下 22.189053 μs 的记录，也没有建立该目标配置已达到 16 μs 或通过 <20 μs 验收的证据。native 数据的数值复核不替代目标配置的正确性、发送顺序及正式 timer 关闭性能验证。

## 后续单开关对照

按用户要求复用我们的 e7e6fd0 运行包，保留 URMA Combine 和 PACKED_COMBINE，仅关闭 write Dispatch，完成 64 卡 1024 次正确性检查及三轮 ClockAlign 采集。6144 个 AIV_METADATA 样本均值为 **16.552896 μs**、P95 **24.161850 μs**、最大值 **30.785000 μs**。该结果说明保留两项 Combine 开关也能取得约 16 μs 的均值；此前差异不能笼统归因于 Combine 开启。

采集后的校验脚本误将 AIV0 轨道设为 core*6，导致原采集进程 FAIL；原始 192 份 JSON/CSV、全部输出比较和 ClockAlign 记录完整。修正为 core*6+1 后逐项离线复核并保存证据，没有重跑内核，原进程失败状态保留。完整配置、逐卡/逐轮分布、证据哈希和结论边界见[单开关对照报告](2026-12-17-native-dispatch-urma-combine-control.md)。write Dispatch 开启配置的原验收结论不变，正式 timer 关闭性能仍未采集。
