# 按用户补丁恢复 Dispatch metadata 路径

基于 `codex/ep64-dispatch-metadata-20261216` 的 `fdab68985663d38f54b646e2a01ca9b1e7a0e8fa`，按用户提供的补丁恢复设备实现。补丁 SHA256 为 `3071f1e2cc2647b3a2b3679a1c3fd5856d3836fad64544cf5d097a6636148412`。文件名虽包含 d6992f3-vs-fdab689，实际 hunk 方向为 fdab689 到 d6992f3；应用后三个设备头文件与 d6992f3 逐字节一致。

恢复每专家 owner 的来源 prefix、非空来源数、stride 和原 AIV1 行排列/回传分组；发送端恢复远端 inbox packet prefix 发布及相应 fence。删除协作 count 接收、本地 packet offset 重建、跨 M-block 来源游标和合并 packed-count 发布路径。机内全 MTE、跨机前两 packet MTE 后续 URMA、发送先于接收、完整 epoch/data-as-flag 和 URMA Combine 沿用 d6992f3。

| 设备头文件 | SHA256 |
| --- | --- |
| comm/mega_moe.hpp | `7233198af9b0f5334d524215872208b8fe1ba08dbbf286886d2ab614b765339d` |
| layout/mega_moe.hpp | `534a25e456ccf6b96c4666c51394c3c12d14c3970d50a38ead9a3eba8325c6cf` |
| mega_moe.hpp | `a2111a9dd0348db8e283d9145a532e76fafbb83d2e5d9f546deab7e45c9f1e61` |

移除仅针对已删除 count-only 接收和 `dispatch_return_rows` 接口的 `dispatch_recv_count_cpu.cpp` 实验模型。保留原 packet 布局、发送顺序、Combine QP 布局和窗口推进测试，四项均在本地以 g++ C++20/O2 编译运行通过；补丁一致性和 diff whitespace 检查通过。此前 count-only 实验的报告保留作历史证据，不作为当前实现的设备通过记录。

目标环境仍为 EP64、BS256、H5120、I2304、TopK6、384 routed experts、1 shared expert、balanced、V0、low_latency、URMA Combine。目标编译和新一轮设备验证尚待完成；与旧版本字节一致和 CPU 模型通过都不能代替这次设备验证。

验证顺序为隔离构建/包身份核对、timer 开关两种目标编译、64 卡八组输入各两次输出比较、三轮逐 core 发送顺序、每次紧邻内核的 ClockAlign 放行后采集 3×64×32 个 AIV_METADATA。timer 清零在放行之前，读回与导出在三轮完成之后；报告池均值、P95、最大值及逐卡/逐轮分布。原有优化门槛与正式性能的放行条件保留，恢复版本不预设达到门槛。

正式性能若满足放行条件，仍采用 timer 关闭、准备与 JIT/内核加载先完成，AllReduce 后一次同步、20 次 BF16 `[20000,30000]` exp、连续 30 次 MegaMoE，后 25 次原始 profiler kernel/task 记录。连续提交窗口不添加同步、辅助算子、测量 buffer 清零或读回；不将插桩跨度当作正式性能。
