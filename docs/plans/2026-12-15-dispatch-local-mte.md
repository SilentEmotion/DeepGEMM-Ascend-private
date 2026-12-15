# 机内 MTE send 对照执行计划

1. 比较 bf76131、bea15bb 和运行阶段，记录已证实与未证实的边界。
2. 恢复 bf76131 的 csrc/apis/mega_moe.hpp、csrc/backends/hccl.hpp、csrc/backends/urma.hpp、设备 comm/urma.hpp，移除新增机内 URMA 和 peer mask。保留先发送后接收，机内全部 MTE send，跨机前两组 MTE send、后续 URMA。统一 inbox 接收并保留完整 data-as-flag 检测。
3. 更新实际传输选择 helper 和 CPU 归属测试，跑布局、flags、通道、progress 与 timer 检查。与 bf76131 比较恢复的文件身份，审查最终 diff。提交独立分支用于绿区。
4. 绿区独立编译部署，准备窗口之外验证多个 seed/epoch 的正确性。独立 trace 核验数据路径和顺序。记录 ClockAlign 的校准状态，失败时保存样本和阶段，不静默关闭性能校准。
5. 正确性通过后按批准的 64 卡空闲门槛进行 BS256 性能测试，关闭 timer 诊断，按原始 kernel/task 统计后25次。保留原版本与全对端URMA版本证据，不把对照结果当作 URMA 故障证明。
