# 按用户补丁恢复 Dispatch metadata 路径

基于 `codex/ep64-dispatch-metadata-20261216` 的 `fdab68985663d38f54b646e2a01ca9b1e7a0e8fa`，按用户提供的补丁恢复设备实现。补丁 SHA256 为 `3071f1e2cc2647b3a2b3679a1c3fd5856d3836fad64544cf5d097a6636148412`。文件名虽包含 d6992f3-vs-fdab689，实际 hunk 方向为 fdab689 到 d6992f3；应用后三个设备头文件与 d6992f3 逐字节一致。

恢复每专家 owner 的来源 prefix、非空来源数、stride 和原 AIV1 行排列/回传分组；发送端恢复远端 inbox packet prefix 发布及相应 fence。删除协作 count 接收、本地 packet offset 重建、跨 M-block 来源游标和合并 packed-count 发布路径。机内全 MTE、跨机前两 packet MTE 后续 URMA、发送先于接收、完整 epoch/data-as-flag 和 URMA Combine 沿用 d6992f3。

| 设备头文件 | SHA256 |
| --- | --- |
| comm/mega_moe.hpp | `7233198af9b0f5334d524215872208b8fe1ba08dbbf286886d2ab614b765339d` |
| layout/mega_moe.hpp | `534a25e456ccf6b96c4666c51394c3c12d14c3970d50a38ead9a3eba8325c6cf` |
| mega_moe.hpp | `a2111a9dd0348db8e283d9145a532e76fafbb83d2e5d9f546deab7e45c9f1e61` |

移除仅针对已删除 count-only 接收和 `dispatch_return_rows` 接口的 `dispatch_recv_count_cpu.cpp` 实验模型。保留原 packet 布局、发送顺序、Combine QP 布局和窗口推进测试，四项均在本地以 g++ C++20/O2 编译运行通过；补丁一致性和 diff whitespace 检查通过。此前 count-only 实验的报告保留作历史证据，不作为当前实现的设备通过记录。

测试代码提交为 `e7e6fd09d39a9a585f5de876ec6daea27fae8413`。目标环境为 EP64、BS256、H5120、I2304、TopK6、384 routed experts、1 shared expert、balanced、V0、low_latency、URMA Combine。目标构建及本次设备正确性和发送顺序验证均已通过；ClockAlign 验收和正式性能尚未执行，原因见下文。

验证顺序为隔离构建/包身份核对、timer 开关两种目标编译、64 卡八组输入各两次输出比较、三轮逐 core 发送顺序、每次紧邻内核的 ClockAlign 放行后采集 3×64×32 个 AIV_METADATA。timer 清零在放行之前，读回与导出在三轮完成之后；报告池均值、P95、最大值及逐卡/逐轮分布。原有优化门槛与正式性能的放行条件保留，恢复版本不预设达到门槛。

正式性能若满足放行条件，仍采用 timer 关闭、准备与 JIT/内核加载先完成，AllReduce 后一次同步、20 次 BF16 `[20000,30000]` exp、连续 30 次 MegaMoE，后 25 次原始 profiler kernel/task 记录。连续提交窗口不添加同步、辅助算子、测量 buffer 清零或读回；不将插桩跨度当作正式性能。

## 构建与运行包身份

`ep64-bs256-restoredmeta-build` iteration 1通过。隔离运行根目录为 `/dev/shm/codex-megamoe-ep64-restoredmeta-bs256-20261217`，8 台主机均核对 50 个头文件和完整 runtime manifest。源码归档 SHA256 为 `c7c655cabbccd070e404a23a233eadf15661080a4b3c12b882c8815a6e7e7d2b`，扩展 SHA256 为 `1e7d9aa13462706fdbd2194ae0440b04eb3b97dc85354fe4325770943c1068a9`。

运行源码由已有、哈希核对过的 d6992f3 基线归档构建，依赖内容保持相同。该基线归档 SHA256 为 `533fd184c6af57a173bb54b6f84b6986775a53fa4cc26c716d3954a12eac505e`；蓝区核对 e7e6fd0 的 `deep_gemm/`、`csrc/` 和 `setup.py` 与 d6992f3 无差异。新报告及测试统计工具不作为设备运行源码差异。源码归档、扩展和实际部署头文件身份分别记录，不把二次打包归档的 SHA 当作 Git commit。

CANN 路径 `/usr/local/Ascend/cann-9.3.0`，目标 dav-3510；编译器 SHA256 为 `6c1bfec4cee603b62f1d853651ec96b621d8bce572c4ff8e4063ca2c2ae32b25`。timer 开关两种实际模板配置均完成目标编译链接；离线 object 未加载设备。

| timer | object bytes | object SHA256 |
| --- | ---: | --- |
| 关闭 | 152712 | `2f7d6df920af614ee94d046e07a4cfd84759b3601e39a4d585361713ffc5e7c7` |
| 开启 | 165000 | `eca77d2b5a2517635197af6bd7278f9a8fbb8df7ccf4222b3ab46e8080d18452` |

## 64 卡正确性与发送顺序

`ep64-bs256-restoredmeta-correctness-resume` iteration 1通过，8 台节点退出码均为 0，64 卡全部写出正确性和三轮 trace 验证 PASS。下表每个用例在每卡运行两次，共 1024 次常规输出检查；另外三轮 balanced trace 的输出也逐卡比较。对照为相同输入、权重的原生 MTE fused Dispatch/Combine 路径，非独立数学参考。worker SHA256 为 `344d1aa66bfbd06924b7d44babb51c268479213e9b01d8b60b833be0f489e5c3`。

| trial | tokens | seed | routing |
| --- | ---: | ---: | --- |
| 0 | 256 | 0 | balanced |
| 1 | 255 | 1 | balanced |
| 2 | 128 | 2 | balanced |
| 3 | 256 | 1 | uniform |
| 4 | 255 | 2 | uniform |
| 5 | 128 | 0 | concentrated，仅 experts 0～5 |
| 6 | 255 | 0 | balanced |
| 7 | 256 | 0 | balanced |

192 份 trace（64 卡×3 轮）各含 160 个 MTE token send、224 个 URMA write issue、160 个 MTE barrier，384 个唯一 `(peer, expert, chunk)` packet，每 packet 4 行。同机每 peer 6 个 MTE packet；跨机每 peer 前 2 个 MTE、后 4 个 URMA。共 6144 项逐 core 检查确认发送发射/MTE barrier 先于已记录的接收或 SwiGLU；这是 trace 顺序证据，不是独立网络传输完成耗时测量。epoch 和完整 data-as-flag 实现通过头文件身份核对确认沿用 d6992f3。

首次正确性流程只因连续 61 次占用检查未达到全部空闲而退出，未启动 NPU。原失败回执保留；恢复流程先核对已有准备目录的文件身份、无启动/结果标记、无自身 worker，再从占用检查继续，未重复构建或部署。恢复后的测试是第一次实际 NPU 执行。独立复核再次检查全部 runtime 文件 SHA、8 组×2 输出回执、192 份原始 trace、6144 项顺序和 8 个节点退出码，全通过，没有重跑内核。

## 原始证据与环境中断

`ep64-bs256-restoredmeta-preserve-evidence` iteration 1通过。392 个原始文件共 88196189 bytes，包含 64 卡正确性、metadata、trace 验证回执，192 份原始 timer JSON，以及 8 个节点退出回执，已备份到用户指定的绿区 Windows 报告目录：

`C:\Users\l00654177\Desktop\URMA技术报告\megamoe\ep64_bs256_e7e6fd0_restoredmeta_correctness`

全部逐文件 SHA256 校验通过，`evidence-manifest.json` SHA256 为 `5bf61e0fd1dd12019cdf4ab9c83526ea323f556b09b8978f0c0684920a920151`。同目录 `EVIDENCE_SHA256SUMS` 可用于复核；`correctness-evidence.json`、`original-correctness-result.json` 和 `container-boundary.json` 分别记录复核结果、原始退出状态和环境状态。

正确性完成后，ClockAlign 前置检查发现 ep64-57～62 的 `deepep_test` 已停止，退出码 137、OOMKilled=false，结束时间为 2026-12-17 04:21:55～57 UTC；ep64-63、64 仍运行。该信息不能确定停止原因，也不能替代已完成任务的退出码 0。8 台容器均为 host IPC，因而通过主机侧只读访问共享内存中的本次文件完成证据核验和备份，没有启动或重置容器/设备。

ClockAlign 流程在创建采集目录或启动内核之前停止。本报告没有本版本的 ClockAlign AIV_METADATA 均值、P95、最大值或逐卡/逐轮分布，也没有 timer 关闭的正式 profiler 记录。已有 rank-relative trace 仅用于正确性和顺序复核，不能代替 3×64×32 个 ClockAlign 验收样本；历史 d6992f3 耗时也不视作本次新测结果。
