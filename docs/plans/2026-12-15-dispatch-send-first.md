# Dispatch 先发送实现计划

本文件保留 bea15bb 的全对端 URMA 方案。当前简化分支采用 [机内 MTE send 对照](../specs/2026-12-15-dispatch-local-mte-comparison.md)。

用户已确认方案，自身全部 chunk 本地 MTE 写 inbox。基于 bf76131。

1. 修改 csrc/backends/urma.hpp、hccl.hpp 与 csrc/apis/mega_moe.hpp，使 Dispatch 模式创建同机其他卡的通道，保留 Combine 的原 peer 集合。端点 bootstrap 使用实际交换的 descriptor，不假定同机卡有跨机 rank graph link。
2. 修改 comm/urma.hpp 与 combine_qp_layout.hpp 的通道表和设备缓存，区分 Dispatch peer 和 Combine peer，核对 UB/cache 大小。
3. 修改布局 helper 和 mega_moe.hpp。按 packet prefix 选择每对端前两个非空 chunk，全对端 inbox 接收，自身全部 MTE send。每 core 全部 Dispatch send 提交后才进入接收与 epilogue 调度，队列信用回收允许等待本地完成。
4. CPU 验证 packet 路由、唯一归属、空 expert 和部分 chunk、通道表；编译 EP16/EP64 timer 开关版本。审查最终 diff，身份绑定后提交推送独立分支用于绿区验证。
5. 绿区先验证全对端 URMA 通道建立，再正确性与独立 trace 验证发送顺序。性能关闭 timer 诊断，沿用用户的 exp20、MegaMoE30、后25流程。每60秒检查64卡全部空闲后启动。失败先定位并保留阶段证据。
6. 按 kernel 名和 Task Type 核对30条原始采样，导出逐卡与跨卡统计。记录自身MTE例外、通道身份、数据路径与调度同时变化，禁止以未跑的验证宣称完成。
