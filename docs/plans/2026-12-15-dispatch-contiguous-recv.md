# 执行计划

已批准设计见 docs/specs/2026-12-15-dispatch-contiguous-recv.md，基线 bea15bb，分支 codex/dispatch-contiguous-recv-ep64。

1. 增加接收行区间/双行批量边界 helper，CPU穷举验证0..256行唯一覆盖、peer/packet/UB尾界及 flags 完整epoch；沿用现有CPU构建方式。
2. inbox接收中接入连续行区间和两行 flags/metadata 消费；扩展已有payload copy支持两个相邻槽的批量DMA，保留发送和其他路径。
3. 检查源码差异、运行CPU检查，提交并push精确候选。
4. 通过会话脚本在/dev/shm独立构建部署，校验源码、扩展和头文件身份。绿色日志不回传批量源码。
5. 64卡空闲后先执行native参考正确性（256/255、多seed，含跨块形状）与诊断trace，失败保留证据后诊断。随后相同无timer性能流程，统计原始每卡30条的后25条，与bea15bb及d6992f3比较；报告实际变化，禁止单轮因果/稳定性结论。
