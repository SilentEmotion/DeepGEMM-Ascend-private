# 执行计划

1. 在 d6992f3 的独立 worktree 实现 write metadata 数据契约及生产者：保留 count、仅 weight 的到达记录、每来源 return_base 与 epoch，供当前 V0/LL/packed write 路径使用。
2. 修改 ExpertCursor 获取 expert 总行数，替换 write 接收寻址为 count 驱动的顺序拼接，生成本地回传标签；保留现有紧凑 M-block 与其他模式路径。
3. 检查所有生产/消费及UB、GM、pipeline事件配对，验证零计数、尾部、跨block的回传分组。跑必要CPU模型和现有相关测试，完成简化和最终 diff 审查后提交并推送任务分支。
4. 使用会话 CrossZoneScript 固定提交在绿区隔离目录编译并核对8机包/头文件身份；每60秒检查64卡占用、全闲才启动，健康记录不作门槛，不停止其他负载或重置设备。
5. 先正确性和 ClockAlign+timer trace，后按固定性能流程与 d6992f3 对比。保存原始证据与报告，不把诊断耗时当正式性能数据。
