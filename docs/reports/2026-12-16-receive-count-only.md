# EP64 BS256 接收侧 count 简化

基线为 `d6992f370fd31989fb9dc2de271edc1418dbe4bd`。用户最新要求覆盖此前 count＋weight＋return_base 方案：保留原有发送内容、weight/route、warp 分工与布局，仅简化 write Dispatch 接收侧。所有新提交仅保存在本地，不 push。

目标规格为 EP64、BS256、H5120、I2304、TopK6、384 routed experts、1 shared expert、balanced、V0、low_latency、URMA Combine。机内全MTE send，跨机前两packet MTE、其余URMA；每core先发送后接收；完整epoch/data-as-flag、weight独立arrival和retirement协议保持。新分支为 `codex/dispatch-recv-count-only`。

## 实现

| 部分 | 行为 |
| --- | --- |
| 发送侧metadata | 基线实现逐字保留，仅在函数开头增加编译期接收模式选择；路由分组、count和packet目录发布、weight/route记录及warp分工不变。 |
| 接收count | 保留每来源×本地expert原始count，省去跨来源inclusive prefix、非空来源数和stride计算；warp只reduce得到expert总行数。 |
| GMM总行数 | 复用原有`expert_src_m_end[expert][ranks-1]`总数位置，保留ExpertCursor及block划分，不新增buffer或改动Workspace布局。 |
| 接收寻址 | 每个GMM block/core从来源0开始，按count跳过空来源，以运行中的source游标找到slot；复用原有双bank inbox packet目录及固定source片区。按顺序填充GMM行，省去读取的排列/逆排列。 |
| 回传 | 直接从原有weight/route记录取return row，不新增return_base/epoch通信。最多4行分组限制在同一source及同一GMM block内，保留原有Combine提交与回收。 |
| 适用路径 | 仅packed URMA Combine、write Dispatch、low_latency、V0；read、非LL及POD路径保留原分支。 |

偏移使用packet计数，包含16行packet对齐，不以token总数代替物理packet偏移。源游标只访问已通过expert ready发布的原始count；payload仍须逐一验证全部epoch flag，weight仍须独立arrival，未到达时归还原有pipeline credit并重试同一行。AIV_METADATA起止点不变。

## 本地验证

七个C++20 CPU检查通过：接收count映射模型、packet布局、send-first、Combine QP布局、Combine进度窗口、POD调度、device timer。接收模型覆盖EP8/16/32/64、tokens 1/15/16/17/128/255/256/512，balanced、集中路由和带来源差异的路由；验证每行恰好读取一次、零来源、尾packet、跨block、原route return row及实际Combine分组调度每行恰好回传一次。

原有15个timer Python检查和5个`<15 μs`统计门槛检查通过。静态核对确认基线接收count之前的metadata发送代码一致，Workspace字段与地址布局一致。以上尚不构成目标CANN编译、设备并发正确性或性能证明。

## 设备验收计划与当前状态

先完成CANN 9.3 `dav-3510`目标timer开/关编译及8机包/头文件身份核对，再进行8组输入/路由×2重复的64卡正确性和发送顺序验证。同步协议、零来源、变token与epoch复用均须保留证据。正确性参考为相同输入/权重的native MTE融合路径，不宣称独立数学参考。

补齐d6992f3同口径基线和新版本3轮×64卡×32 AIV0的ClockAlign紧邻放行、timer清零在放行前、采完再导出计时。验收为6144样本池均值严格小于15 μs，另报P95、最大值及逐卡/逐轮分布。阶段插桩版本不用于最终验收。

正式性能timer关闭，按AllReduce→一次同步→20次`[20000,30000]` BF16 exp→连续30次MegaMoE，原始profiler记录逐kernel/task取后25次；连续窗口不增加同步、读回或辅助算子。

当前新版本尚未进行CANN编译及设备验证。已有阶段诊断复测`ep64-bs256-countmeta-phase-resume03`属于此前9c12404版本，结果与本版本分开记录，不重复启动或冒充本版本验证。
