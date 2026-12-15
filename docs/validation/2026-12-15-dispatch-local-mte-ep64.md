# 机内 MTE send 与先发送后接收的 EP64 验证

被测代码为 d6992f370fd31989fb9dc2de271edc1418dbe4bd，分支 codex/dispatch-send-first-local-mte。本文件属于验证记录，被测代码身份以该提交为准。

## 实现和边界

机内8P包含自身全部MTE send至目标inbox，跨机每目标rank前两个非空chunk用MTE send，后续URMA。每个AIV1 core先提交自身全部发送，再处理Dispatch接收和SwiGLU。保留本core的MTE3槽复用等待和URMA队列信用回收，不要求全局接收完成。通道创建、通道表和Jetty状态与bf76131原样一致。

H=5120时，每token的X/SF payload为5280B，编码为11个512B单元，总5632B。接收端完整验证44个uint64 epoch字后才读取payload，保留旧epoch与部分flag到达的拒绝逻辑。CPU模型覆盖每个flag字的部分到达和同bank旧epoch。设备验证包含部分chunk和重复epoch，没有人为控制单个远端flag的到达次序，因此不作完整硬件内存顺序证明。

全对端URMA版本bea15bb仅有通道初始化通过的证据。其完整测试曾在候选内核之前遇到SIGTERM中断和ClockAlign校准失败，不能据此认定机内URMA数据传输故障。当前版本是用户授权的简化对照。

## 配置

8台ep64-57至ep64-64，每台8卡。每卡BS=256，H=5120，I=2304，TopK=6，384 routed expert、1 shared expert，balanced，V0，low-latency，URMA Combine，关闭RMSNorm。PyTorch 2.10.0+cpu，torch_npu 2.10.0.post7，Python路径/usr/local/python3.12.13/bin/python3，CANN路径/usr/local/Ascend/cann-9.3.0。全部64卡空闲后启动，健康信息均为OK，无错误码。未停止其他负载或重置设备，未取得设备独占锁。

## 正确性与顺序

独立验证在64rank全部通过，8台退出码0。用同输入、同权重的native MTE Dispatch + Combine融合路径作参考，非独立数学参考。输入场景依次为(tokens,seed)=(256,0)、(255,1)、(256,2)、(255,0)、(256,0)，每场景重复2次候选调用，另采集3次独立timer trace。

192份trace均通过计数和packet身份检查。每卡每份160个MTE chunk、160次MTE barrier、224个URMA chunk，384个packet身份唯一，当前balanced256每chunk4行。机内48个chunk全部MTE，跨机112个首批MTE、224个后续URMA。

逐core检查最后一次已记录发送结束点不晚于首个已记录接收/SwiGLU事件，允许1ns的浮点舍入误差。flags探测入口的顺序由代码中的发送完成guard约束，trace本身只证明已打点事件顺序。独立trace使用rank-relative时间轴，不用于跨卡绝对时间比较。

## 性能流程和统计

性能运行关闭全部timer诊断，ClockAlign开启。初始化、输入权重、对称buffer、JIT、内核加载、ClockAlign校准与放行、正确性检查均在窗口前完成。AllReduce后一次torch.npu.synchronize()，对预分配[20000,30000] BF16张量执行20次exp，再连续30次MegaMoE。窗口中无额外同步、读回、逐次Event、辅助算子或测量buffer清零。最后一次提交后才停止/导出profiler。

逐rank从原始kernel_details CSV与trace_view.json核对1次AllReduce、20次exp、同一内核名和Task Type共30次调用，按开始时间排序，保留第6至30次。每版1600个样本，Task Type为KERNEL_MIX_AIC。未相加不同内核或重叠任务。标准差ddof=1，P95线性插值。下表单位µs，CV为百分比。

| 版本 | Mean | Median | Min | Max | P95 | 标准差 | CV % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bf76131本次复测 | 342.507611 | 342.744000 | 328.962 | 365.346 | 354.580500 | 6.224154 | 1.817231 |
| d6992f3 | 309.495055 | 309.363500 | 301.228 | 318.261 | 313.301900 | 2.154928 | 0.696272 |

候选均值下降9.6385%。逐轮最慢卡的均值从349.283680变为313.514240。候选最快均值rank37为309.235040，最慢均值rank0为309.660520，差0.425480µs。逐轮跨卡均值在307.381563至312.675344µs之间。

以上是两次独立采集的kernel/task duration，未测端到端时延，不作单项改动归因或多轮稳定性证明。wait单独统计，候选wait mean为0.054916µs，median为0.022，min为0，max为0.267，P95为0.197050，标准差0.068099，CV为124.005%。AIV_METADATA属于独立timer诊断，未计入性能duration。

## 身份与证据

- 源码归档SHA256为533fd184c6af57a173bb54b6f84b6986775a53fa4cc26c716d3954a12eac505e。
- 运行包SHA256为aff92f65978a1878e6d30c851d9a89c63dbb6c96c3f3910063f387031490e24f。
- 扩展SHA256为5267354de9635df0f8e447d4e6e78be864bad79567e108cf285d8a8c0945ad29。
- 50个头文件按manifest逐文件核对，通信库身份与bf76131复测一致。
- libhccl.so SHA256为d17373fb6352dc4f00548f965085c7bc9fd9e75e4327af6c7ac65972b66697a1。
- libhcomm.so SHA256为1196fe8ca99ae72aac3d25de3958f6567b46ab86897a20d36c707b94c85d6212。

绿区报告目录为C:\Users\l00654177\Desktop\URMA技术报告\megamoe\ep64_bs256_d6992f3_localmte_sendfirst，包含report.md、statistics.json、comparison.json、per_rank.csv、per_iteration.csv。完整逐rank样本与metadata保存在绿区会话工作目录localmte-perf01/statistics-full.json。

原始性能采集位于各容器/dev/shm/codex-megamoe-ep64-localmte-bs256-perf01/results/rankNNNN，独立trace位于/dev/shm/codex-megamoe-ep64-localmte-bs256-correctness02/results/rankNNNN。/dev/shm重启后会丢失，下载的持久副本以绿区实际下载回执为准。
