# EP64 BS256 write Dispatch count metadata 验证

## 版本与验收口径

代码提交 `a8e006d16d24fd66bb817d4b556d09bf5803e2e5`，基于 `d6992f370fd31989fb9dc2de271edc1418dbe4bd`。规格为 EP64、每卡 BS256、H5120、I2304、TopK6、384 routed experts、1 shared expert、balanced、V0、low_latency、URMA Combine，关闭 RMSNorm。

机内全部使用 MTE inbox send；跨机每目标前两组非空 packet 使用 MTE，后续使用 URMA；每个 AIV1 core 先完成自身发送阶段再接收、执行 SwiGLU。H5120 每 token 保留 11 个 512B 单元，5280B payload、352B flags，消费前验证全部 44 个 uint64 epoch 字。

优化验收为三次独立、紧邻内核的 ClockAlign 放行，每次采集 64 卡 × 32 AIV0，共 6144 个 AIV_METADATA 样本，样本池均值严格小于 20 μs。P95、最大值和逐卡、逐轮分布单列。timer 清零在放行前，三个 timer 和输出预分配，三轮采完后再读回、校验和导出。校准放行偏差与时钟拟合误差界分别记录。

正式性能使用 timer 关闭的独立运行：AllReduce → 一次同步 → 20 次预分配 `[20000,30000]` BF16 exp → 连续 30 次 MegaMoE。后 25 次原始 profiler 记录用于统计；不把独立诊断 span、task duration、wait 或端到端耗时混用。

## Metadata 阶段与分工

以下线程号属于每个 AIV0 的 512-thread SIMT metadata 任务；当前 384 experts 分给 32 个 core，每 core 拥有 12 个全局 expert。

| 阶段 | 执行者 | 保留或简化的工作 | 发布与消费约束 |
| --- | --- | --- | --- |
| epoch 与路由准备 | thread 0；thread 0–31 检查 retirement；thread 32–511 扫描本卡路由 | 保留本地 expert slot 分组、count 和此前 expert 的 return prefix | epoch 来自 retired epoch + 1；复用遵循原有 retirement 条件 |
| 本地 Dispatch 目录 | thread 0–31，每线程拥有 expert | 保留 source rows、packet prefix、source epoch，供发送侧 AIV1 编码和投递 | rows 与 prefix fence 后发布完整 source epoch |
| count 与 return_base 发布 | 当前 expert owner 对应的线程 | 发送每 source×local expert 的原始 count，包括零 count；每目标首 expert 发送一个 return_base | return_base fence 后发布完整 epoch；count arrival 独立于 weight/payload arrival |
| 权重发布与本卡回传映射 | 每 warp 处理一个 expert，lane 分担 slot | 接收记录只携带 weight bits 和 arrival；保留本卡 token→return-row 映射，供最终 Combine 归并 | 双 bank；权重消费后清零 arrival 记录 |
| 接收 count | core 0–5 的首 warp，lane 对应 source；两批覆盖 64 个 source | 原始 count 存入 `expert_recv_stats[source][local_expert]`，只规约每 expert 总行数 | 每来源 return_base epoch 必须等于当前完整 epoch；计数消费后清零瞬态 arrival |
| GMM 调度就绪 | 每 expert owner 的 thread 0；其余 core 等待总 block count | 保留紧凑 M-block 调度及 ready；省略接收侧跨来源 inclusive prefix、非空来源 stride 和远端 inbox prefix 目录发布 | count 与总行数 fence 后发布 expert ready；全 metadata 完成后发布 complete |
| 接收与回传标签推导 | AIV1 scalar 通信调度，按 core 分担行 | 从 count 找 source/slot、packet prefix、expert row prefix，结合 return_base 生成回传 row；组长限制在同一 source、同一 M-block 内 | 完整 payload epoch 验证与独立 weight arrival 均通过后才消费；保留 ring 复用与进度事件 |

接收端 count 表为 `64×6=384` 个 uint32，而不是仅六个本地专家总数。新增六个总行数供 GMM 调度；每来源 return_base 和完整 epoch 各有两个 bank。weight 以注册根容量寻址，EP64、384 experts、根容量 256 时两 bank 共 `2×384×256` 个 uint64，约 1.5 MiB。原有 read/POD/其他模式缓冲区仍保留，以保证视图和模式兼容；新路径省略这些字段的计算和发布，并未宣称已经移除全部旧缓冲区分配。

## 已完成的验证

本地七个 C++ 检查和十五个 timer Python 检查通过。count 模型覆盖 EP8/16/32/64、零 count、尾 packet、跨 M-block、return_base 与每行恰好回传一次；这些模型不能代替设备并发、缓存和通信验证。

绿区任务 `ep64-bs256-countmeta-prepare` 通过 CANN 9.3 环境的扩展构建和 8 机部署校验。头文件 50 个，源码归档 SHA256 为 `240d1e7545d03587a2a64dff6bacb31ea953b59a359b43ea91ca3f3bb4977e6f`，运行包为 `bdca6548b1192812b8e5c97bfcdc6010f6b40f5faf65e6f6f6daa1a85ecc1b1e`，扩展为 `fce4a9c27276167438ea5cdff11f16e4fe8a8c4699c5f82ec856006d919eab67`。

任务 `ep64-bs256-countmeta-correctness` iteration 1 已通过：8 台退出码均为 0，64 卡正确性、metadata 回执和 trace validation 均通过，未记录 signal origin 或错误。此前第九次占用检查全部 64 卡空闲后才启动。

| 输入组 | Tokens | Seed | Routing | 每卡候选重复次数 |
| --- | ---: | ---: | --- | ---: |
| 0 | 256 | 0 | balanced | 2 |
| 1 | 255 | 1 | balanced | 2 |
| 2 | 128 | 2 | balanced | 2 |
| 3 | 256 | 1 | uniform | 2 |
| 4 | 255 | 2 | uniform | 2 |
| 5 | 128 | 0 | concentrated 到全局 experts 0–5 | 2 |
| 6 | 255 | 0 | balanced | 2 |
| 7 | 256 | 0 | balanced | 2 |

每卡另有三份 rank-relative timer trace，每份均验证 160 个 MTE packet、160 次 MTE barrier、224 个 URMA packet，384 个 packet 身份唯一；同机每目标 6 个 MTE/0 个 URMA，跨机每目标 2 个 MTE/4 个 URMA，逐 core 验证最后发送点早于已记录的接收/SwiGLU 起点。这些 rank-relative trace 用于顺序验证，不用于 metadata 耗时验收。

正确性参考为相同输入与权重的 native MTE Dispatch＋Combine 融合路径，不是独立数学参考。目标 CANN JIT 已随上述设备调用实际执行。

原始正确性证据位于各主机 `/dev/shm/codex-megamoe-ep64-countmeta-bs256-correctness01/results/rankNNNN`；绿区回执为 `countmeta-correctness01/result.json`。后续固定脚本来自会话分支的不可变提交，脚本 commit、SHA256 与运行源码身份另存回执。

## 第一版计时结果：未达标

任务 `ep64-bs256-countmeta-aligned-acceptance` iteration 1 的三轮采集与64卡正确性、发送顺序验证通过，分析阶段因 `<20 μs` 断言未满足而退出1；这不是内核执行失败。

| 指标 | 样本数 | Mean μs | Median μs | Min μs | Max μs | P95 μs | 标准差 μs | CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AIV_METADATA | 6144 | 28.901589 | 28.757500 | 18.705000 | 37.031000 | 33.422600 | 2.525200 | 8.737237% |
| 插桩 kernel span | 192 | 414.980135 | 415.111000 | 406.094000 | 426.032000 | 421.907450 | 4.047096 | 0.975251% |

逐轮 metadata 均值为29.850878、28.048362、28.805526 μs，每轮2048样本。拟合后的放行偏差为1 cycle，三轮最大校准误差界分别为2.660、3.260、3.321 μs，不能把拟合放行偏差当成无误差的跨卡物理对齐。

192份trace已经下载至绿区 `C:\Users\l00654177\Desktop\URMA技术报告\megamoe\ep64_bs256_a8e006d_countmeta_clockalign_timer`，共86669974 bytes，SHA256全部核对；manifest SHA256为 `30699a22bd4f218260283bbb49ae4d402a60791816efb10f1929ba8314d6fdbb`。`statistics.json`、`metadata_per_core.csv`、逐卡逐轮分布保存在该目录。此版未启动正式性能阶段。

## 第二版依赖调整：准备验证

将完整 return_base epoch 检查从 count 规约移至 AIV1 第一次使用该来源的基址之前，并缓存本内核中已验证的来源基址。首 warp 专注 count 收发和规约，权重发布由其余 warp 分担。VF仍然完成全部权重发布后才退出，AIV_METADATA计时边界不变；完整payload/data-as-flag与独立weight arrival检查保留。此调整需重新通过设备正确性与ClockAlign计时，尚无第二版耗时结论。

## 尚待完成

- 第二版完整设备验证、三轮诊断与 `<20 μs` 均值验收，继续报告P95、最大值及逐卡逐轮分布。
- Timer关闭的正式性能采集，与d6992f3匹配流程对比，保存每卡全部30条原始目标记录、后25条统计、profiler CSV/timeline及身份哈希。
- 最终代码交付与报告复核。目前目标仍未达成。
