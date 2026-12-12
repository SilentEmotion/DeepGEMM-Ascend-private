# MegaMoE M128 设计文档

日期：2026-12-12。状态：用户已授权按本方案实现；代码已修改并完成源码 review，未执行编译或测试。

目标仓库：`SilentEmotion/DeepGEMM-Ascend-private`。当前分支：`codex/pr43-urma-m128`，代码基线：`9c2730099c5ce95548ef617218a0b4bd5b8d26a1`。该基线已经包含共享 Combine SQ/CQ 的 URMA Dispatch 和仅针对 Dispatch ready WRITE 的 SO 修复，但计算布局仍是 M256/N256。

之前的全流水线 M128 改动为 `e087d7f7ab41981b000d28e23ad673cea253cba1`，可在本地 `DeepGEMM-m128-test1` 查阅。该实现采用 N256，只作为 M128 布局适配的参考，不直接合并其 TileXR 队列、独立 Dispatch kernel 或测试框架。

## 1. 已确认的设计

| 项目 | 确定方案 |
| --- | --- |
| 逻辑计算块 | `BLOCK_M=128`、`BLOCK_N=512`、`BLOCK_K=256` |
| 生效范围 | 只修改 V0，现有受支持的所有 BS 都走 V0；本次不启用或迁移 V5 |
| 逻辑 M 的范围 | GMM1、SwiGLU、GMM2 及 routed/shared 路径统一采用 M128，不将两个 M128 汇合成 M256 |
| 奇数 N-task 分工 | 两个 domain 按逻辑 M-block 奇偶采用 4+5 / 5+4 交替分工，见第 6.2 节 |
| FIX/SwiGLU 行 stage | 保持两个 stage，每个最多 64 行，即 `STORE_BLOCK_M=64` |
| AIV0 单次权重搬运子片 | N512/K128；每两个子片组成一份 N512/K256 的 L1B |
| AIV0 FP4 槽 | 保留单槽 32 KiB、4 个 stage |
| AIV0 FP8 NZ 槽 | 保留单槽 64 KiB，V0 低延迟路径保留 2 个 stage |
| L1B 发布 | 两个子片全部写入同一份 L1B 后，只发布一次 Full，通知 Cube |
| L1 与 scale | 保留 3 份 L1A、3 份 L1B、4 份 A/B scale stage，每个 SF chunk 取 4 pair |
| SwiGLU | VF 每轮处理 1 行；完整载入该行 gate/up 后执行原位 FP8 写回，保持原数学及量化规则 |
| token/fast metadata 容量 | 显式保留 4096，不再依赖 `completion_blocks × BLOCK_M` 推导 |
| completion window | 保持 16 个逻辑 block；M128 下最多对应 2048 行 |
| Dispatch 打包 | 保持 16 行 packet，以及 ready WRITE 的 SO 修复 |
| 通信资源 | 保持现有 endpoint、channel、owner 选择，同 AIV1 共用 Jetty/SQ/CQ |
| Combine | 保留四行合包、compact return metadata、双 bank 和 sentinel 归约协议；按新 block 几何适配就绪、地址及回收关系 |

实现采用上述确定方案。先前讨论过的 K128 计算块、160/192 搬运子片、减少 FP4/NZ stage 数等替代方案均未选用。

## 2. 讨论用模型与单任务含义

当前例子为：每 rank BS128，hidden=5120，intermediate=2304，共 384 个 routed expert，64 个 rank，TopK=6，均匀路由。这里 384 是专家数，通信并行规模是 EP64。

```text
每 expert 行数 = 64 × 128 × 6 / 384 = 128
每 rank expert 数 = 384 / 64 = 6
```

一个 expert 完整的 GMM1 为：

```text
[128×5120] × [5120×4608] → [128×4608]
```

逻辑 N512 包含 256 个 gate 通道和对应的 256 个 up 通道。因此一个 Cube 领取的 GMM1 task 为：

```text
[128×5120] × [5120×512] → [128×512]
SwiGLU：gate256 与 up256 → [128×256]
```

一个 expert 的 GMM1 有 `4608/512=9` 个 N-task，GMM2 有 `5120/512=10` 个 N-task。一次 task 不等于整个 expert 的 GMM；同一个 Cube 在后续轮次还可能领取其他 task。

`MAD_M/N/K` 是底层矩阵乘加 tile 的容量。沿用当前 MMA 计算公式时，M128 特化对应 `MAD_M=128`、`MAD_N=128`、`MAD_K=256`，逻辑 N512 在每轮 K256 中分四个 N128 片段执行。实际 M 取有效行数按 16 对齐，尾块不会把补齐行计入有效 token。

## 3. AIV0：槽大小不变，只增加搬运批次

### 3.1 当前槽位与生命周期

```text
GM FP4 权重
    → MTE2 → UB FP4 slot
    → Vector 展开 → UB FP8 NZ slot
    → MTE3 → L1B
    → AIC MTE1 → L0B → MAD
```

| 缓冲 | 单槽大小 | stage 数 | UB 总量 |
| --- | --- | --- | --- |
| 压缩 FP4 | 32 KiB | 4 | 128 KiB |
| 展开 FP8 NZ | 64 KiB | 2 | 128 KiB |
| 合计 | | | 256 KiB |

“槽大小”是一份暂存数据的容量，“stage 数”是同类缓冲的份数。FP4 槽在 Vector 读完后归还 Empty；NZ 槽在 MTE3 搬运完成后归还 Empty。L1B 有自己的 Full/Empty 和 stage 索引，与 UB 槽的数量及生命周期分别管理。

### 3.2 每轮 K256 拆成两个 K128 子片

完整 N512/K256 权重需要 64 KiB FP4、128 KiB FP8，超过当前单槽容量。选定方案只在 AIV0 内拆分搬运：

| 子片 | K 范围 | FP4 | 展开后的 FP8 |
| --- | --- | --- | --- |
| 0 | `[k, k+128)` | 32 KiB | 64 KiB |
| 1 | `[k+128, k+256)` | 32 KiB | 64 KiB |

Cube 仍按 K256 计算，不把 `BLOCK_K` 或 `MAD_K` 改为 128。

每份 L1B 的生产过程为：

1. 等待本 L1B stage 的 Empty，取得整份 N512/K256 区域的写入权。
2. 读取、展开并写入第一个子片。
3. 读取、展开并写入第二个子片。
4. 两次 L1 写入均完成后，发布一次 L1B Full。
5. L1B stage 索引推进一次；Cube 消费后按原依赖归还 Empty。

FP4 和 NZ 的槽索引按子片推进，即每份完整 L1B 各推进两次；L1B 索引按完整计算块推进。不能第一个子片完成就通知 Cube，也不能两个子片分别取得、归还整份 L1B 的信用。

实现时按实际 NZ 的 K 分组布局核对 GM 源偏移、L1B 子片偏移和 DMA 步长，保证两个子片构成同一个完整权重块。仅增加循环次数而保留旧地址、长度或信用规则是不够的。不得通过修改硬件常量 `L0BSizeBytes` 来改变 UB 槽大小。

### 3.3 一个 GMM1 task 的批数与数据量

对 H5120 的一个 N512 task：

| 项目 | 数量 |
| --- | --- |
| Cube 的逻辑 K256 轮数 | `5120/256=20` |
| AIV0 的 K128 搬运子片数 | `20×2=40` |
| AIV0 累计读取 FP4 权重 | `40×32 KiB=1.25 MiB` |
| AIV0 累计向 L1B 写入 FP8 | `40×64 KiB=2.5 MiB` |
| Cube 的 MAD 次数 | `20×4=80`，按当前 MAD_N128 推算 |

这是累计流量，不是同时驻留量。GMM2 的 K 为 2304，对应 9 轮 K256、18 个 K128 搬运子片。

权重 scale 沿用 AIC 单独加载到 L1 scale 区的路径，不经过 AIV0 的 FP4 展开。GMM1 的一个 N512 task 需要 `(5120/64)×512×2B=80 KiB` 权重 scale 累计流量。

## 4. L1、L0 与 FIX/SwiGLU 的容量推导

L1 是每个 Cube 对应的一块统一存储，L1A/L1B 是软件划分的区域；L0A、L0B 是不同的硬件存储。

采用三份 L1A、三份 L1B、四份 scale stage，容量与地址如下；实现时需核对实际指针布局和对齐：

| 区域 | 计算 | 大小与起点 |
| --- | --- | --- |
| L1A | `3×128×256×1B` | 96 KiB，起点 0 |
| L1B | `3×512×256×1B` | 384 KiB，起点 96 KiB |
| scale 可用区 | `512−96−384` | 32 KiB，起点 480 KiB |
| 完整 FP32 累加输出 | `128×512×4B` | 256 KiB，达到 L0C 容量上限 |
| AIV1 两份 FIX 缓冲 | `2×64×512×2B` | 128 KiB |

按当前 scale 容量公式，剩余 L1 可放 `floor(32 KiB/(4×(128+512)×2B))=6` 个 SF pair。K256 每轮需要 4 pair，因此需要向下对齐到 4 pair。此时四份 A scale 共 4 KiB，四份 B scale 共 16 KiB，A/B/scale 合计 500 KiB。该容量推导不等于已完成设备可用性验证。

SwiGLU 的数学运算与量化规则保持不变，但当前实现只支持 N256。N512 每行要消费 gate256/up256，产生 256 个 FP8 通道和 4 个 SF pair；将 `kNumOutputSFPairs` 从 2 改为 4，并采用每轮一行的向量处理方式，见第 6.3 节。

## 5. 必要修改范围

以下为本次实现覆盖的位置。

| 位置 | 需要处理的内容 |
| --- | --- |
| `layout/mega_moe.hpp` | M128/N512/K256、fast metadata 4096、block/ring/workspace 推导 |
| `mega_moe.hpp` 的 AIV0 权重流水 | 保持 UB 槽位容量和数量，增加 K128 子片搬运、地址及两子片一次 L1B 通知 |
| `mega_moe.hpp` 的 AIC | 与 AIV0 一致的 L1B 起点、SF chunk 对齐、四个 MAD N128 分片与 FIX 地址 |
| `simd/mega_moe.hpp` 与 AIV1 epilogue | SwiGLU N512、输出 SF 4 pair、64 行 stage、原位处理和 UB 偏移 |
| `scheduler/mega_moe.hpp` | GMM1 的 9 个 N-task 分配、全局 task ID、lookahead，保证三个执行角色一致 |
| `csrc/apis/mega_moe.hpp` | Host shape 约束、权重检查、M128 workspace 和视图 |
| `deep_gemm/mega/inference.py` | 按 N512 重新组织 gate/up 权重和 scale，保持数学维度 |
| `csrc/jit_kernels/mega_moe.hpp` | 为所有受支持 BS 的 V0 使用 M128/N512/K256 编译几何，保持 Host/device 参数一致 |
| `deep_gemm/mega/pod_union_policy.py` | 所有现有受支持 BS 统一选择 V0，移除正式路径按 BS 自动选择 MTE/V5 的策略 |

现有 metadata 的路由、权重和返回编码继续使用当前协议。Combine 发送、归约和队列格式不随 N512 重写，但 M128 的 block 编号、就绪计数、ring 回收和 UB 地址必须一致。Dispatch ready 继续仅使用已修复的 ODR=6（SO），不扩大到 Combine 的 WQE 配置。

N512 改变 packed 权重布局；M128 改变 workspace 布局。后续必须重新转换权重、创建根 buffer 和视图，不能复用旧的 packed 权重、workspace 或冻结的中间路由数据。不修改模型真实的 hidden/intermediate 维度来绕过分配问题。

## 6. 实现约束与验收方案

### 6.1 所有 BS 走 V0，暂不启用 V5

用户已确认只修改 V0，并让现有受支持的所有 BS 使用 V0，不再仅讨论 BS128。低延迟 token 上限仍为 4096，不因此增加新的大于 4096 行支持。

正式入口不按 BS 自动切回 MTE 或 V5，现有 BS1024 自动选择 V5 的策略也需纳入后续 V0 接入。MTE 可保留为显式验证对照。V5 留待后续启用，本次不调整其调度；公共布局与编译参数的修改需要避免无意改变 V5 的几何或权重解释。

### 6.2 按逻辑 M-block 交替分工

当前 scheduler 将 N-task 数直接除以两个 locality domain，并要求整除。I2304/N512 会产生 9 个 GMM1 N-task；只删除断言会使每个 domain 只分到 4 个，漏掉任务。

采用 4+5 / 5+4 轮流交替，以逻辑 M-block 编号的奇偶确定分工，使同核 AIC、AIV0、AIV1 从同一编号确定性重放。routed/shared 各自使用其任务池中的逻辑 M-block 编号，不使用核内领取任务的序号、各自执行进度或 kernel 调用次数。分配如下：

| 逻辑 M-block | domain 0 | domain 1 |
| --- | --- | --- |
| 偶数 | N0～N3，共 4 个 | N4～N8，共 5 个 |
| 奇数 | N0～N4，共 5 个 | N5～N8，共 4 个 |

调度与 Host 约束同步调整：

- Host 将 intermediate 的对齐要求调整为 gate/up 半块宽度 256，保留 I2304。
- scheduler 按每个 block 分别计算 domain 的 N 起点和任务数，返回 `block×总N数+domain起点+局部N编号`。
- 每个 domain 的累计任务数和局部任务到 block 的映射使用交替计数的前缀，不能继续用固定的 `block数×4` 或 `block数×5`。
- AIC、AIV0、AIV1 重放同一任务序列，lookahead 和 phase offset 使用对应 domain 的累计任务数。
- 保留 GMM2 N-task 的现有均分约束；本例 H5120/N512 为 10 个，可继续 5+5。

metadata 发布者数量、`kDispatched` 的 32 核贡献和 GMM1 完成的全局 N-task 数 9 是不同的计数，不能随 domain 分工改成 5 或 4。L1B 和 FIX 仍按每核依赖管理，5+4 分工本身不要求新增跨域 barrier。

所有 BS 纳入后，还需核对 shared epilogue 的信用压力条件。按 block 交替时，连续完整 block 的两个 domain 累计任务数最多相差 1；应据此检查 `shared_l1_needs_credit` 的全卡阈值与每个 domain 的实际任务压力是否一致，不直接沿用固定 5+4 分工的压力推断，也不预先增加新的同步。

### 6.3 SwiGLU 每轮一行，保持原位写回

保留两个 64 行 epilogue stage，将 VF 每轮处理行数由 2 改为 1。每行 gate256、up256 各分为两个 128 通道的 BF16 载入片段，完整载入本行输入后，再执行原有 FP32 运算、路由权重、分组量化和原位 FP8 写回。

当前 N256 的 VF 每轮处理两行，每行有 2 个 SF pair；本方案的 N512 VF 每轮处理一行，该行有 4 个 SF pair，因此 gate/up/value 的主要寄存器数组项数可维持在接近当前版本的规模。实际寄存器分配仍需后续编译确认。

| 每个 stage | 输入/输出 |
| --- | --- |
| 输入 BF16 | 最多 `64×512×2B=64 KiB` |
| 输出 FP8 | 最多 `64×256×1B=16 KiB`，复用输入区前部 |
| 输出 scale | `64×4×2B=512B`，仍放在已有独立 SF 区 |

输入行跨度为 512 个 BF16，输出行跨度为 256 个 FP8，SF 按 4 pair 和 STORE64 写回。先读完当前行再覆盖其原位输出，避免覆盖未读取的输入；不新增完整 stage 的临时 UB。尾部实际行数逐行处理，保留原数学公式、舍入和 scale 编码。

不能直接对整个 stage 连续调用两次旧的 N256 VF：旧 VF 的行跨度和 gate/up 地址不匹配，而且第一遍原位压缩可能覆盖第二遍尚未读取的输入。

### 6.4 沿用 L1/scale stage 数，SF chunk 取 4 pair

保留三份 L1A、三份 L1B、四份 A/B scale stage。AIC 与 AIV0 统一使用第 4 节的地址：L1A 起点 0、L1B 起点 96 KiB、scale 起点 480 KiB；每个 SF chunk 取 4 pair。

此方案总共使用 500 KiB L1，剩余 12 KiB。AIC 每个 K256 block 更新一次 scale；scale 按完整计算块组织，不跟随 AIV0 的两个 K128 权重子片分别发布。保留现有 Full/Empty 信用和预取深度；scale 加载的实际耗时纳入性能验收。

### 6.5 覆盖全部 BS，分别进行精度与性能验收

以 EP64、H5120/I2304、384 expert、TopK6、shared=1 为主配置，覆盖 routed 和 shared 流水，并补充 shared=0。所有正式用例固定 V0，不按 BS 回退 MTE 或 V5。

- 常用 BS：1、8、16、32、64、128、256、512、1024、2048、4096。
- 行边界：0、63/65、127/129、255/257、511/513，配合 balanced、uniform、skew 路由，观察空 expert、实际不足 64/128 行的尾块和跨 ring 回绕。
- 重复调用：相同输入重放、交替输入和 BS、根 buffer/view 复用、双 bank 多轮复用，以及 masked route。
- 对照：同一原始权重分别转成旧 N256 与新 N512 格式；最终输出与既有独立参考或 M256/N256 基线按原数值标准比较，不放宽容差。同版显式 MTE Dispatch 与 URMA Dispatch 对照用于区分计算和传输问题。
- 精度通过条件：最终输出有限、满足现有误差阈值，expert count 和有效发送行正确；不同 block/packed 布局的中间缓冲不作逐字相等要求。
- 性能：同机同卡、相同输入和计时配置，与 `9c27300` 的 M256/N256 基线比较。按现有 10 次热身、30 次无插桩测量记录全 rank 结果，主要报告 rank-max 整核耗时，另外关注 BS128、小 BS 和大 BS 的变化，不以单个阶段变短代替端到端收益。

上述矩阵和验收方式纳入本方案。按用户最新授权，本次进行开发和源码 review，但不运行编译或测试。目标环境的编译、精度与性能验证由用户执行。设备运行前先完成离线编译及变体准备，不在占卡期间临时 JIT。

## 7. 源码参考

- [URMA Dispatch base1.0 设计与精度修复](2026-12-11-urma-dispatch-base1.0-design.md)。
- [当前 layout 与容量](../../deep_gemm/include/deep_gemm/layout/mega_moe.hpp)。
- [当前融合 kernel：AIV0、AIC、AIV1](../../deep_gemm/include/deep_gemm/mega_moe.hpp)。
- [当前任务分配](../../deep_gemm/include/deep_gemm/scheduler/mega_moe.hpp)。
- [当前 SwiGLU 向量实现](../../deep_gemm/include/deep_gemm/simd/mega_moe.hpp)。
- [当前权重转换](../../deep_gemm/mega/inference.py)。

## 8. 本次实现与 review 记录

- 全局采用 M128/N512/K256，metadata token 容量仍为 4096，completion window 保持 16 block。
- AIV0 保留 32 KiB FP4 × 4 和 64 KiB NZ × 2 的低延迟槽配置，每份 L1B 写两次 K128 后发布一次 Full；AIC scale chunk 为 4 pair。
- Scheduler 用 domain 任务前缀及其反向 block 映射实现奇偶交替。shared Linear1 的全卡信用阈值保留，因为两个 domain 的累计任务数最多相差 1；GMM2 继续要求偶数 N-task。
- SwiGLU 每轮处理一行，保持完整行读取后原位写回；AIV1 输出 4 个 SF pair。Python 权重转换继续由 native BLOCK_N 驱动。
- 所有原生支持的低延迟 EP/BS 使用 V0 自动策略，4096 以上不新增低延迟支持；显式 MTE 和非低延迟对照保留。单机 EP8 的 runner 沿用原生省略 host 列表的建链入口。已有 policy 测试断言已更新但未执行。
- JIT 生成源码包含 M/N/K 几何，原有 Dispatch 根存储、共享 SQ/CQ 和仅 ready WRITE 使用 SO 的配置保持原样。
- 两项源码 review 分别覆盖片上容量/流水线/SwiGLU，以及 scheduler/Host/权重/V0 策略，未发现确认缺陷。没有执行编译、测试或 NPU 运行；编译器接受性、寄存器分配、数值正确性和设备时序未验证。
