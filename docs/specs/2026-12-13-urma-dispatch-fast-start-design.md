# URMA Dispatch 快启动设计文档

日期：2026-12-13。版本：初版 1.0。状态：用户已授权实现，已在 `codex/pr43-urma-fast-start` 分支开发；未编译、未运行测试。发送预算、参与核数和覆盖专家数需要结合目标环境的打点及性能结果确定，本文中的试验值不是生产默认值。

目标仓库：`SilentEmotion/DeepGEMM-Ascend-private`；分支：`codex/pr43-urma-m128`；源码基线：`409f609`。基线采用 M128/N512/K256，支持 metadata 三段计时，但尚未实现本文的快启动。

## 1. 目标与边界

将 Dispatch 分为快启动和常规发送两部分。快启动优先向其他 rank 的本地专家 0 发送输入，在跨 rank metadata 交换前提交首批 WRITE，使已提交的数据传输与 metadata 的计算、发送和接收等待重叠。常规阶段继续按接收端的消费优先级发送剩余数据。

目标是提高首批输入覆盖率、缩短首个 routed GMM1 的输入等待和整核耗时，不要求任何倾斜路由下都由快启动独立填满首个 M128。单纯增加提前发送的字节数不代表达到目标。

范围与约束：

- 仅设计当前 V0 路径，保持 M128/N512/K256 和原有数值公式；不启用 V5。
- 快启动按目标专家筛选，不再按源 rank 原始前 128 条 token 筛选。
- 跨卡输入统一由发送端推送：跨机使用现有 URMA WRITE，同机其他卡使用 MTE WRITE；自身输入仍可从本卡读取。“全 WRITE”指跨卡数据传输，不取消本地 GM/UB/L1 读取。
- 复用现有 endpoint、channel、每核 Jetty/SQ/CQ 和根 buffer 内存注册。Dispatch 与 Combine 仍由同一个 AIV1 管理共享队列。
- 保留 Combine 发送、compact return 编码、双 bank、sentinel 归约和四行合包协议。Dispatch 行映射及返回 metadata 的生成需要适配，但不重写 Combine 传输协议。
- 不为快启动增加跨 rank barrier，不等所有快启动 CQE 完成才启动 metadata。
- 本地路由列表和计数是快启动必要的准备，不属于“跨 rank metadata 交换”。预处理和打包开销必须计入整核耗时。

## 2. 当前实现与需要调整的部分

| 部分 | 当前基线 | 初版方向 |
| --- | --- | --- |
| 数据发送的依赖 | AIV1 等待 metadata 发布专家列表和 source epoch | 先发布本地列表，允许 AIV1 在 metadata 交换前发送 |
| 发送核分工 | 核 c 负责全局专家 c、c+32……，一个专家全部提交后再前进 | 按专家优先级生成 packet 任务，再按任务分核 |
| packet | 同来源到同专家，最多 16 行；token/scale 连续，路由记录单独发送 | 保留 packet 内容与大小 |
| 接收槽 | 固定 `[source rank][local expert][chunk]` | 沿用，不按到达先后申请位置 |
| 同机输入 | 接收端从源 rank 拉取 | 源端 MTE WRITE 到固定 inbox，再发布 ready |
| packed 的消费顺序 | 每来源 slot 按前缀逐块取数，块内同来源连续 | 候选专家采用这一规则，且与 Combine packed 开关解耦 |
| 非 packed 的消费顺序 | stride 直接选择分散 source slot | 候选专家也按来源 slot 前缀取数，提高提前发送前包的命中率 |

本设计不把快启动定义为独立 kernel。优先在当前融合 kernel 内调整 AIV0 本地列表发布、AIV1 发送和 metadata 交换的先后关系。

## 3. 快启动候选与专家优先级

设 rank 数为 R，总专家数为 E，每 rank 本地专家数 L=E/R，沿用现有 E 能被 R 整除的要求。对源 rank s，目标 rank d 的本地专家 0 对应全局专家 `d×L`，候选条件为 `d != s` 且该路由有效。

例如 E384、R64、L6，源 rank 0 的第一优先级是全局专家 E6、E12……E378。原始 token 编号可以位于本卡输入的任意位置。同一 token 命中多个目标卡的专家 0，需要分别发送；命中本卡专家 0 时不向自身进行网络发送。

第一优先级始终为本地专家 0。小 BS 或本地专家较多时，可按专家 1、2……扩展覆盖，但不让后续专家的包抢在当前已就绪的专家 0 首包之前。候选数不足不是错误；源 rank 没有发给某专家的行，也不代表其他来源都没有，该专家是否为空仍由正常 metadata 确定。

覆盖深度的估计只用于安排预算：

```text
均匀场景下，单专家预计总行数 μ ≈ R × BS × TopK / E
GMM1 每个 M-block 的 N-task 数 N1 = intermediate / (BLOCK_N/2)
首波 M-block 预算 Bwave ≈ ceil(32 / N1)
```

该估计未精确考虑 shared 任务、domain 分工和执行进度，不能用于真实行数、地址或完成计数。不同 rank 的 BS 不一致时，只能作为更弱的局部估计。

对 E384/R64/TopK6/I2304，N1=9，Bwave 约为 4：

| 每 rank BS | 均匀场景下专家 0 的 M-block 数 | 候选覆盖建议 |
| --- | --- | --- |
| 128 | 1 | 专家 0 优先，试验扩展到专家 1～3 |
| 256 | 2 | 专家 0 优先，试验扩展到专家 1 |
| 1024 | 8 | 先增加专家 0 的 packet 深度 |

倾斜场景结合本卡实际候选数调整发送任务，但不把本来源的分布当成全局分布。首版不引入历史路由预测或动态学习策略。

候选专家范围由全 rank 一致的配置确定。某来源因候选少或预算不足而未提前发送，不改变接收端该专家的排布；不能由各来源实际发送了哪些包，分别决定同一个专家采用不同的消费映射。

## 4. 本地准备、快启动提交与 metadata 重叠

### 4.1 本地准备与列表复用

为了找到本卡所有发往目标卡专家 0 的 token，需要扫描本卡全部 BS×TopK，不能只看原始前 128 条。生成专家内 source slot、token-topk 索引和本地计数；mask 路由不产生发送任务。

每个专家列表完成后，发布带本轮 epoch 的本地就绪标志。后续 metadata 和常规发送复用同一份列表与 slot，不能重新用另一套 atomic 分配顺序覆盖快启动列表。

优先考虑在一次本地路由整理中同时收集其他专家的路由，先发布专家 0 等候选列表，再进行原有 metadata 交换，减少重复扫描。若实现需要候选预扫描加常规扫描两个步骤，必须单独计量额外扫描成本；“提前发送”不能据此宣称本地准备免费。

### 4.2 有限预提交，而非全量排空

定义 metadata 交换开始前的提交预算 Ppre，以及候选列表就绪后的最大前置等待预算 Tpre。两者的最终值待测。

Ppre 按每 rank 的合法 packet 任务配额控制，包含已经取得前置资格且正在构建/提交的包。优先序列中最多前 Ppre 个任务取得资格；不能等提交完成后才由各核独立检查计数，否则多核会同时超出预算。候选为空时直接释放 metadata；Ppre=0 时不等待任何前置提交。

1. AIV1 对已就绪的候选列表构建 packet，并提交 payload WRITE 和 ready WRITE。
2. 达到预提交预算、没有可立即提交的候选，或前置等待预算到达时，释放本 rank 的 metadata 交换；不等待全部候选发送完成。
3. 已进入 payload/ready 提交流程的 packet 必须完整提交，不能因预算到达中断一半。达到 Tpre 后可以释放 metadata，尚未启动的前置任务转为后续发送，已经启动的包继续完成；不取消请求，也不提前回收其缓冲。预算检查放在包边界，Tpre 不是可抢占 DMA 的硬实时上限。
4. metadata 期间，AIV1 继续优先推进尚未提交的早期专家 packet，同时保留接收、epilogue、Combine 和 CQ 回收的进展机会。
5. metadata 释放只依赖本 rank 的本地准备与有限提交进度，不等待对端 metadata 或所有远端 ready，不引入跨 rank barrier。

前置协作信号使用本轮 epoch，避免 buffer 重用时误读旧状态。无任务核必须能退出前置协作，不能因等待一个不存在的 packet 阻止 metadata。

数据传输中能被隐藏的主要是首批请求提交后的传输时间。首批之前的列表准备、打包、WQE 构建和 doorbell 提交仍位于关键路径；URMA 与 metadata 共用 HBM、互联和标量资源时也可能互相拖慢，不能预先保证“不影响 metadata”。

### 4.3 提交前仍须满足已有生命周期

已有目标 peer 访问关系、上一轮接收区退休、源区复用信用和 SQ/CQ 容量仍是发送前提。前置阶段遇到未就绪条件时应让出执行机会，不为增加快启动覆盖而无限延迟 metadata。已经提交的源 packet 保留到对应 CQ 完成，不能被常规发送重新打包覆盖。

## 5. Packet 任务与核间分工

一个任务是 `(目标 rank d，本地专家 e，chunk q)`，每个任务最多 16 行。专家优先级在前，同专家内先安排各目标的 packet0，再安排 packet1、packet2……；空任务不参与分配。目标遍历起点随源 rank 旋转，降低所有来源集中先写同一张卡的压力。

将候选任务按优先级编号 t，首版采用确定性分工：

```text
AIV1 c 负责 t=c、c+32、c+64……
```

这些编号表示任务提交优先级，不是全核同步轮次。任务表可以显式保存，也可以按现有布局计算；不为了分工引入通用任务框架或抢占队列。

任务序列按已经确定的本地计数生成，编号与 owner 一经发布就固定。若分批发布列表，各批任务追加编号，不能因新列表就绪而重排已发布任务；不能让每个核根据自己看到的就绪列表临时压缩编号。

- R 较大：不同核并行服务不同目标。
- R 较小、单目标包较多：不同核发送同一目标的不同 chunk，避免一个长流固定压在单核上。
- 小 BS、任务不足 32 个：允许部分发送核没有候选任务；不为占满核拆 hidden 或人为拆碎 16 行包。
- 倾斜场景：大目标后续 packet 排在其他已就绪目标首包之后，避免其长期独占前置预算。
- 参与发送核数 Csend 可以小于 32，作为调优项；不改变现有物理建链数量和每核队列归属。

Csend 小于 32 时，先确定活动物理核的有序表，表内序号 a 领取 `t=a+k×Csend`，仍使用该物理核原有的 SQ/CQ。不能只关闭部分核而继续按步长 32 领取任务，否则会漏包。活动核选择覆盖现有通信 lane 的归属，调优时分别记录两个 lane 的任务和字节量，避免把核数变化与 lane 负载变化混在一起。

每个 packet 只由一个 AIV1 提交，使用该核既有 SQ/CQ。不同 chunk 可以由不同核通过不同 SQ 发往同一 peer，接收端按各包 ready 判断，不依赖跨 SQ 的全局顺序。每个 payload 和它自己的 ready 必须在同一个 SQ 上有序提交。

metadata 结束前后的任务必须唯一交接。常规发送跳过本轮已由快启动路径提交的 packet，也不能抢走正在由其他核构建的 packet。优先用确定性的任务归属与本轮提交进度解决，不让多个核竞争同一个包。

## 6. 接收槽、消费排布与常规发送

### 6.1 沿用固定 inbox，按完整 packet 提前提交

快启动和常规发送共用当前接收布局，不新增独立的快启动 token 接收区：

```text
C = ceil(根 buffer 单 rank token 容量 / 16)
packet = (source_rank × 本地专家数 + local_expert) × C + chunk
包内行号 = source_slot % 16
```

首版不将同一个专家的一个 packet 拆成“快启动几行、常规补几行”。快启动选择完整 packet；正常尾包按本地已知的专家总行数生成，之后不再追加或改写它。这样可以保持每来源每专家 C 个槽，不需要因两阶段分别取整增加额外 packet 容量。

包内保持 `[FP8 token 数组][scale 数组]` 连续，payload 一个 WQE，8B ready epoch 另一个 WQE。保留 URMA ready WRITE 的 ODR=6（SO）、fence 和 CQE；不新增 NOP。路由记录仍由正常 metadata 单独发送，首版不把它拼入 packet。

同机其他卡用 MTE WRITE 写同样的 inbox 布局，按 MTE 数据写完成后再发布本轮 ready 的顺序处理；不借用 URMA 的 SO 位解释 MTE 可见性。接收端看到 ready 后读取本地 inbox。自身路由可以直接读本卡原始输入，但必须参与同一份专家行映射和完成计数。

接收槽按最坏情况预留：每个来源到单个专家最多贡献该来源 BS 容量行，依据是现有低延迟路径要求每条 token 的 TopK 专家互不重复。倾斜不会增加单个来源到同一专家的这个上限。保留根 buffer 固定偏移、容量校验和单份 Dispatch inbox 的上一轮退休保护；不能当作 Combine 双 bank 使用。

### 6.2 消费前缀与 Combine packed 解耦

对快启动覆盖的候选专家，统一采用当前 packed 路径的来源前缀取数方式：

1. 正常 metadata 建立真实来源计数、prefix、stride 和 M-block 数。
2. 沿用现有 stride 确定每个 M-block 对各来源分配多少行，以及原有 M 行分块规则。
3. 各来源的实际 source slot 按前缀依次消费；第 b 个 block 从此前 block 已消耗的 slot 数之后继续取。
4. block 内同来源行连续。该输入排布不再由 Combine 是否开启四行合包决定。

这样，优先发送某来源的 packet0、packet1，供给的是该专家较早消费的本来源行。它不保证所有来源的快启动数据都能立即填满首块，也不把快启动未覆盖的数据排除在首块之外。

该改动会影响当前非 packed 路径的实际 token-to-block 映射，不能仅改发送核循环。候选专家之外的排布先保持原样，避免不必要地扩大范围。M-block 数、有效行数、GMM 数学语义保持不变；无论是否 packed，AIC、AIV0、AIV1、返回 metadata 和 ring 回收必须使用一致映射。

若候选专家的全部输入都已提前传完，则即使保留旧 stride 也能覆盖其所有 block。少量 packet 快启动的泛化性依赖本节的来源前缀取数；首版不采用根据均匀假设猜测远端真实 stride 的方式定位输入。

### 6.3 常规阶段和计算依赖

常规发送继续按本地专家编号优先，并在同专家内优先各目标较小 chunk；已经提前提交的包不重复发送。优先补足专家 0 尚未发送的包，再推进专家 1 等后续专家。不同发送核的实际完成可以乱序，接收端仍等待当前所需 packet，不新增按到达顺序动态拼块或跳过 block 的能力。

本地专家 0 为空时，计算从下一非空专家开始；只有快启动候选扩展覆盖到该专家时才可能获益。shared GMM1 仍优先读取本卡输入，允许与快启动及 metadata 并行。

packet ready 仅代表 token/scale 可读取，metadata 路由记录的 arrival 仍是独立条件。两者都满足并完成本地 ring 整理后，才能按原 32 核贡献发布 `kDispatched`，不能把 ready 或 CQE 直接当作 GMM1 的输入完成通知。

四行 Combine 合包仍只覆盖同来源、返回地址连续的行；在适配后的 `store_route` 中生成原格式返回 metadata，不跨不连续边界合包。

## 7. 初版参数与调优空间

下表是试验轴，不要求一次展开所有组合。参数的作用域应在比较时保持一致，避免不同 rank 使用不同预算而无法解释结果。首版不新增复杂环境变量接口或自动调参框架。

| 参数 | 初版处理与建议试验值 | 根据什么选择 |
| --- | --- | --- |
| packet 行数 | 首版固定 16，尾包按实际行数 | 先排除预算、分核和映射问题，再考虑包大小 |
| metadata 前提交预算 Ppre | 从 0 对照开始，试 1、8、16、32 个 packet/rank，受实际候选数限制 | metadata 交换启动延迟、首块就绪提前量、整核耗时 |
| 前置等待预算 Tpre | 先用包数约束；取得打点后，再选择时间上限 | 列表就绪到 metadata 开始的实测分布；不得凭链路标称带宽设定 |
| 每目标候选专家数 | 专家 0 起步；小 BS 试扩展到前 2、4 个，不超过本地专家数 | 首波被哪些专家占用，专家 0 空缺或不足几块的比例 |
| 每来源每候选专家提前包数 | 先比较 1、2、4 包及候选很少时全发 | 来源前缀覆盖量、尾包比例、HBM 打包成本 |
| 参与发送核数 Csend | 试 8、16、32；任务不足时不强求用满 | 发包并行度、metadata 变慢程度、各通信 lane 压力 |
| metadata 期间发送节奏 | 每轮最多推进 1 个 packet 起步，继续保留其他工作进展 | inbox 接收、SwiGLU、Combine 和 CQ 是否被长期延后 |
| 接收侧首波预算 Bwave | 先用 N1 推导的估计，结合实际任务和 shared 重叠修正 | 首波实际 M-block、domain 和核利用情况 |

H5120 时一个满包 payload 为 `16×(5120+160)=84480B`，每包另有 8B ready 和两条 WQE。32 个满包约 2.58 MiB payload，但实际小 BS 常为不足 16 行的尾包。比较 Ppre 时同时记录 packet、有效行、payload 字节及 WQE 数，不能只看包数。

不同 H 下，同样 Ppre 的打包和传输成本不同。取得基础数据后，可以按 payload 字节约束前置量，但首版不提前指定统一的字节阈值或微秒阈值。

## 8. 打点与性能决策

### 8.1 沿用现有 metadata 三段

保留 `AIV_METADATA` 及 v10 的三个连续分段：`AIV_METADATA_ROUTE_SCAN`、`AIV_METADATA_SEND`、`AIV_METADATA_RECV_PREFIX`。逐核分段和仍等于总区间，边界沿用 scalar 系统时钟，不能与 SIMT `clock64()` 直接混用。

若路由扫描前移，不能仅从 metadata 区间中删掉这部分耗时。新的本地准备与快启动计时必须覆盖被移出的工作，并在 trace 中解释 metadata 起点的变化。既有三段为观察式时间线分段，包含 scalar 观察延迟；不将其直接解释为互不重叠的功能成本。

### 8.2 建议补充的观察项

| 观察项 | 用途与语义 |
| --- | --- |
| 本地快启动列表准备区间 | 记录扫描、slot 建立及发布成本，检查重复扫描 |
| 首个候选列表可用、首个 payload/ready doorbell 提交 | 区分本地准备慢与发包慢 |
| 本 rank metadata 交换开始 | 量化快启动预提交使 metadata 启动推迟多少 |
| 快启动 packet issue | 包含打包与提交的范围应明确；不增加仅为计时的 CQ 等待 |
| 对端首批 packet ready 的首次观察 | 表示接收端观察时刻，不当作网络实际到达的精确时间 |
| 首波各 M-block 的 `kDispatched` 就绪观察、首个 routed GMM1 issue | 判断输入是否真正提前供给计算 |
| 快启动有效行/字节、首波实际消费的其中行数 | 衡量覆盖收益，避免无效提前发送 |
| CQ/SQ 压力及必要的原有等待区间 | 检查提前提交是否挤压 Combine 或常规 Dispatch |

保留总 kernel 时间。无需逐条 route 或逐次轮询落点，不为打点增加通信 drain、跨 rank barrier 或设备 printf。若采集完整早期 block 的 ready 需要聚合各核贡献，必须标明是最后贡献者或 consumer 的观察时间，不能只用任意单核的发布代表整个 block 就绪。

### 8.3 如何判断快启动量合适

分开比较三种时间：

- 启动推迟量：相对无快启动基线，metadata 首次交换开始是否变晚。
- metadata 执行变化：从实际交换开始到前缀与本卡汇总完成是否变慢，哪些现有分段增加。
- 有效收益：首波 block、首个 routed GMM1 及整核完成是否提前。

首先比较未改动的 `409f609` 基线与“新排布但 Ppre=0”对照，再增加 Ppre。这能区分行映射、本地预处理和提前提交各自的影响。需要时另做保留旧排布的对照，避免把排布改变的收益全部归给通信重叠。

覆盖率建议同时报告：metadata 汇总结束时首波 block 已就绪的比例，以及快启动行中被首波真正使用的比例。每个 block 必须满足完整输入依赖才算就绪；不能因为已有 127 行就按完成计算。

小规模候选中选择能提高首波覆盖、且整核 rank-max 耗时下降的较小预算。若增加发送量只让 metadata 更晚、没有进一步提前 GMM1，应减少 Ppre、参与核数或候选深度。若专家 0 已到齐而其他早期专家等待，应扩展专家数，优先于继续增加专家 0 的包数。

timer-on 用来定位阶段变化；最终比较使用同机同卡、同输入、同计时设置下的 timer-off 全 rank 整核耗时。沿用现有 10 次热身、30 次测量记录 rank-max 和分布，不把一次插桩 trace 的时间当作最终性能结论。跨 rank 时序比较需要现有时钟对齐；同 rank 区间保持本地 cycle。

## 9. 泛化与正确性检查范围

后续目标环境至少覆盖当前支持的 EP8/16/32/64，以及不同本地专家数、BS 和路由分布；不因本文扩大未支持的 EP 或 BS 上限。重点包括：

- 小 BS 不足一包、常用 BS128/256/512，以及 BS1024/2048/4096 的非 packed Combine 路径。
- 均匀、倾斜、专家 0 为空、仅少数目标非空、单个目标很大、masked route 和尾行。
- source slot 跨 16 行 packet、M128 尾块、ring 回绕及双 bank 多轮复用。
- 同机 MTE WRITE、跨机 URMA WRITE 和自身输入混合，前置任务不足 32 个或某核没有任务。
- 连续调用、切换 BS、共享根 buffer/view、epoch 复用，以及快启动与常规阶段无重复、无漏行、无覆盖。
- 最终输出按原容差比较独立参考；专家计数、路由有效行及返回行映射正确，不以容差放宽掩盖路由错误。

离线编译和所需 JIT 变体准备必须在取得 NPU 运行资源之前完成，正式占卡运行禁止临时编译。本次开发按用户约定只做源码 review，不执行上述编译或运行验证。

## 10. 后续实现范围及待测决策

| 位置 | 需要处理的内容 |
| --- | --- |
| `comm/mega_moe.hpp` | 本地列表提前发布，metadata 复用同一计数与 slot，不重复分配快启动行 |
| `mega_moe.hpp` | 有限前置提交、metadata 释放、本轮任务交接、packet 分核、同机 MTE WRITE 和消费就绪 |
| `dispatch_pair.hpp` | 将候选专家的来源前缀取数与 Combine packed 开关解耦 |
| `layout/mega_moe.hpp` 及 Host workspace | 必要的本地任务/发布进度，沿用固定 inbox，核对根 buffer/view 和退休规则 |
| timer 设备记录、Python 解码和现有 runner | 新观察项及含义、旧采集兼容、首波覆盖统计 |

初版固定候选优先级、完整 packet、来源前缀消费和资源复用原则。Ppre、Tpre、Csend、候选专家数、每专家提前包数及 metadata 期间发包节奏，均在后续测量后选择；其中 Ppre=0 必须作为对照保留。

本文件不表示已证明能够隐藏多少传输时间。性能参数需在目标环境按上述对照逐项试验。

## 11. 参考

- [URMA Dispatch base1.0](2026-12-11-urma-dispatch-base1.0-design.md)。
- [M128 设计](2026-12-12-megamoe-m128-design.md)。
- [metadata 三段计时与时钟对齐](../megamoe-clock-align.md)。
- [当前接收槽布局](../../deep_gemm/include/deep_gemm/layout/mega_moe.hpp)。
- [当前发送、接收和完成处理](../../deep_gemm/include/deep_gemm/mega_moe.hpp)。
- [当前 metadata](../../deep_gemm/include/deep_gemm/comm/mega_moe.hpp)。
- [当前行映射](../../deep_gemm/include/deep_gemm/dispatch_pair.hpp)。

## 12. 本次实现与目标环境接入

- 实现基于 `409f609`，分支 `codex/pr43-urma-fast-start`；不修改 M128 原分支。
- 本地一次扫描发布所有专家的 source 列表，AIV1 观察所有参与 metadata 核的本地 epoch 后，按固定任务顺序发包。metadata 等待 32 个本地 owner 的释放，不等待任何远端 metadata 或全部快启动 CQ。
- 试验初值为前置 8 包、32 个活动发送核、候选专家 1 个、候选 chunk 深度 1。参数通过 `layout/mega_moe.hpp` 的 `DEEP_GEMM_DISPATCH_FAST_PRE_PACKETS`、`DEEP_GEMM_DISPATCH_FAST_SEND_CORES`、`DEEP_GEMM_DISPATCH_FAST_EXPERTS`、`DEEP_GEMM_DISPATCH_FAST_CHUNKS` 编译宏调整。改变参数后重做离线编译与缓存准备，不在已取得运行资源后编译。
- 初版先采用包数约束，不设未经测量的 Tpre。peer 未退休或出现必要的队列回收时，该 owner 先释放 metadata 再继续等待；Ppre=0 和无任务核也会释放。实际时间上限留待观察结果确定。
- 候选 phase 先枚举候选专家的前几个 chunk，常规 phase 跳过这些 chunk 后继续；每个有效任务按序号模活动核数确定唯一 owner。实际候选不足时不补空包。
- 所有非自身输入都从 inbox 接收：URMA peer 通过原 SQ 提交 payload/ready，同机 peer 通过 MTE 写入再发布 ready。自身继续读取本卡输入。候选专家在非 packed 模式下也使用来源前缀映射。
- 为每核本地 ready/release 新增的控制槽位于根 Dispatch storage，Host/device 布局需要一致。必须创建新的 SymmBuffer 根存储；不能将旧进程中的 root 或旧编译产物与本次头文件混用。
- Python 接口沿用 `SymmBuffer(..., dispatch_urma_write=True)`，调用时显式指定 `low_latency=True, combine_urma=True` 并提前准备已有 Combine 链路。普通 MTE 对照仍使用独立的非 Dispatch-WRITE 根存储。
- `tests/test_mega_moe.py` 与 `scripts/run_megamoe_ep64.py` 增加 `--dispatch-urma-write` 入口；该选项要求所有用例均选择低延迟 V0 URMA，默认入口保持原对照行为。本文不启动这些命令，也不替代目标环境的离线准备与资源规则。
- timer v11 保持原缓冲大小，新增 AIV1 本地列表 ready、owner release、首个前置包的打包/提交区间，以及每 owner 的前置包量。计数只包含该 owner 尚未释放时开始构建并成功提交的预算包；不是全 rank metadata 真正开始前的精确总量。URMA 首包 issue 不包含后续压力 CQ 回收；同机分支包含既有 MTE 写完成到 ready 的协议步骤。
- 原 v10 metadata 三段保持连续，扫描仍在 AIV_METADATA 总区间内；前置协作等待落在发送分段中。列表 ready 与 owner release 都是 scalar 本地观察，不能当作 SIMT 精确时刻、远端实际到达或全 rank 交换开始。
- 已补充解码器测试源码，未执行。模板接受性、设备可见性、精度和性能均需目标环境验证；不将源码 review 当作设备验证结论。
