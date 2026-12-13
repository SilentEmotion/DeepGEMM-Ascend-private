# Dispatch持续供给优化：蓝区16P验证

被测代码 `8437522b3f29e1883c97861ee0c14990bb8da20a` 在177.31.21.1、177.31.25.1各8张Ascend950DT上通过本轮验收：timer-off的400条kernel/task记录平均 **727.764 µs <750 µs**；3次timer诊断×16rank的首块kDispatched发布差距全部≤10 µs，最大 **8.163 µs**。两节点退出码均为0。主场景和5个额外路由场景通过相同输入、权重的原生MTE通信路径输出对比。

## 修改及目的

- 普通URMA按local expert优先、跨peer分配，用有界线性index定位expert。原先按全局expert编号步长32推进，会使后部peer的下一计算波比前部peer晚约100 µs才提交。新顺序先为各peer供给靠前expert，所有零行、partial chunk和多chunk仍完整遍历。
- 在受保护的warm MTE/首block阶段结束后，AIV1先尝试接收重排，再推进epilogue和普通发送。packet未到或ring不可复用时返回，epilogue和send仍有推进机会；同一调度轮不重复pull。
- 只对V0、low-latency、URMA Dispatch启用。MTE仍只发送原先两个local expert的chunk0，保留16-token本core MTE3 barrier及tail完成顺序；epoch、kDispatched、packet地址、workspace、Combine协议及Union/原生MTE/非low-latency路径未改。

## 性能结果

规格：每rank BS1024、H5120、I2304、topk6、384 routed expert、1 shared expert，balanced路由，V0，URMA Dispatch+Combine，low-latency，关闭RMSNorm。Python3.11.6、torch2.14.0+cpu、torch_npu2.14.0、CANN9.3.0。

准备输入、权重、对称buffer、JIT和加载后，采集窗口为AllReduce→一次torch.npu.synchronize→预分配[20000,30000]BF16张量20次exp→连续30次MegaMoE，丢弃前5次、保留后25次。窗口内没有新增同步、event计时、辅助算子、读回、buffer清零或profiler step；最后一次调用提交后才停止和导出profiler。3次ClockAlign timer诊断在窗口外，性能调用不启用timer。

每rank原始记录均核对到30次目标kernel、20次exp和1次AllReduce；按kernel名称和task类型分别取后25次，共400条。task类型KERNEL_MIX_AIC，类型缺失时用名称和开始时间与timeline连接；不相加重叠任务。以下单位µs，标准差ddof=1。

| 样本 | mean | median | min | max | P95 | 标准差 | CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 跨卡400条 | 727.764 | 727.791 | 719.860 | 735.265 | 731.011 | 2.157 | 0.296% |
| rank0 | 727.810 | 728.171 | 724.679 | 730.548 | 729.750 | 1.595 | 0.219% |
| rank1 | 727.788 | 727.800 | 724.968 | 731.166 | 730.932 | 1.539 | 0.212% |
| rank2 | 727.833 | 727.594 | 723.805 | 734.716 | 729.729 | 2.097 | 0.288% |
| rank3 | 727.780 | 727.854 | 725.516 | 732.416 | 730.609 | 1.732 | 0.238% |
| rank4 | 727.722 | 727.809 | 725.325 | 730.149 | 729.292 | 1.253 | 0.172% |
| rank5 | 727.779 | 727.456 | 724.472 | 731.261 | 730.630 | 1.778 | 0.244% |
| rank6 | 727.754 | 727.298 | 725.040 | 730.876 | 730.410 | 1.566 | 0.215% |
| rank7 | 727.765 | 727.758 | 724.325 | 732.135 | 730.997 | 1.902 | 0.261% |
| rank8 | 727.716 | 727.784 | 719.860 | 734.410 | 733.176 | 3.110 | 0.427% |
| rank9 | 727.835 | 727.952 | 723.343 | 731.992 | 730.441 | 2.216 | 0.305% |
| rank10 | 727.848 | 727.815 | 723.066 | 735.265 | 730.718 | 2.522 | 0.346% |
| rank11 | 727.820 | 728.340 | 720.211 | 733.384 | 732.287 | 3.150 | 0.433% |
| rank12 | 727.793 | 727.576 | 722.656 | 733.141 | 731.376 | 2.630 | 0.361% |
| rank13 | 727.670 | 728.252 | 722.056 | 730.546 | 730.143 | 2.150 | 0.295% |
| rank14 | 727.592 | 727.867 | 719.955 | 731.883 | 731.339 | 2.509 | 0.345% |
| rank15 | 727.719 | 727.497 | 721.432 | 733.810 | 731.835 | 2.337 | 0.321% |

每卡均值范围727.592–727.848 µs，最快rank14、最慢rank10。逐次跨卡极差最大12.023 µs，每次最慢rank耗时的均值731.257 µs。独立task wait均值0.052007 µs；未采集端到端耗时。AIV_METADATA属于单独timer诊断，不与kernel/task耗时混用。完整逐卡duration和wait统计保存在statistics.json。

## 与已有版本比较

| 版本 | 节点 | mean / µs | P95 / µs | CV |
| --- | --- | ---: | ---: | ---: |
| 914486c首块优化前 | 21/25 | 765.272 | 794.035 | 2.488% |
| e45b20f上一版 | 22/25 | 775.629 | 783.862 | 0.661% |
| 8437522本轮 | 21/25 | 727.764 | 731.011 | 0.296% |

对比上一版平均耗时实测减少47.865 µs（6.17%）。上一版使用22/25，本轮为21/25，不能把全部差异归因于代码。914486c与本轮节点相同，但采集时刻不同且前者仅一次timer诊断；它们采用相同的性能提交窗口。这是已有独立采集的比较，并非同一占用时段交错运行的A/B实验。

## 持续供给证据

sample0的rank0，同core首条GMM1 ISSUE结束到第二条开始的间隔：

| core及消费block | e45b20f / µs | 本轮 / µs |
| --- | ---: | ---: |
| core0，block1→3 | 36.300 | 8.501 |
| core8，block0→2 | 66.360 | 1.143 |

各版本sample0诊断中、16rank×32core的第二条GMM1_WAIT平均从74.857降到4.015 µs；最大从156.789降到21.483 µs。它是timer中的block等待，和profiler的task wait不是同一指标。

发往各目标rank、local expert2首包的8个远端source中最晚WRITE提交结束点：

| 目标rank | e45b20f / µs | 本轮 / µs |
| --- | ---: | ---: |
| 0 | 66.161 | 72.127 |
| 4 | 128.678 | 72.723 |
| 7 | 165.993 | 72.380 |
| 8 | 62.958 | 65.641 |
| 12 | 127.671 | 65.488 |
| 15 | 163.054 | 65.685 |

这些数据支持“发往后部peer的下一计算波较早提交，GMM1后续等待缩短”。WRITE ISSUE结束是doorbell提交完成，不是远端payload到达；GMM1 ISSUE结束也不是FIX/MAD精确完成时间。未根据这些区间推算端到端时延。

## 首block差距与正确性

每组核对32个core各一条首block SYNC，按原始整数cycle的最大结束值减最小结束值，阈值10,000 cycles。每core重排8行，共256行；不筛慢core、不移动打点、不添加人工延时或全局barrier。每rank核对16个MTE、176个URMA packet，warm owner为(peer×2+local expert)%32，bulk owner为(local expert×16+peer)%32。

| rank | sample0 / µs | sample1 / µs | sample2 / µs |
| --- | ---: | ---: | ---: |
| 0 | 6.192 | 5.417 | 5.079 |
| 1 | 4.974 | 5.844 | 5.596 |
| 2 | 5.873 | 6.211 | 5.972 |
| 3 | 5.648 | 7.702 | 4.876 |
| 4 | 6.716 | 7.008 | 5.766 |
| 5 | 6.110 | 5.976 | 7.725 |
| 6 | 8.082 | 7.156 | 5.338 |
| 7 | 7.187 | 7.487 | 6.647 |
| 8 | 6.947 | 5.550 | 6.560 |
| 9 | 5.986 | 6.250 | 6.973 |
| 10 | 6.983 | 5.910 | 6.163 |
| 11 | 6.482 | 8.163 | 6.817 |
| 12 | 7.081 | 7.178 | 5.786 |
| 13 | 6.877 | 6.247 | 6.122 |
| 14 | 6.054 | 6.831 | 5.050 |
| 15 | 6.715 | 6.709 | 6.596 |

主场景及(17,balanced)、(128,skew)、(1024,skew)、(17,hot0)、(17,hot2)均通过输出对比和有限值检查，额外场景各重复3次。hot0覆盖warm expert的chunk1+，hot2覆盖非warm expert及空rank。原生MTE Dispatch+Combine fused kernel是通信路径参考，未使用独立数学实现。所有检查和读回在性能窗口外。

15项timer CPU检查、5项runner CPU检查、packet layout和timer device两个C++ fixture通过，实际dav-3510/CANN9.3编译通过，源码经独立审查。CPU ownership检查覆盖8/16/32/64 rank、零行及partial/multi-chunk；硬件验收限于本轮16P与指定规格，不推广到未测拓扑或形状。

两节点在启动前复查8卡均无进程占用，未停止其他负载或重置设备。编译机23号/tmp inode耗尽，因此使用/home下的任务目录。21号采集完成后退出较慢；提前读取退出回执的操作因回执尚未生成而失败，没有重跑NPU测试，随后两节点均正常退出0。profiler提示保留在原始日志，所需原始记录已全部核对。

## 源码身份与产物

被测扩展SHA256：`4f8f94d918474aae852f32bd7bf6161e3f1e84ee3658c4b85829e08bb45c1207`，16rank一致；各rank记录的头文件逐个与Git提交清单比对通过。

libhccl.so SHA256：`d6f06885917872e3b892e20ee88adea19f3fe994c3a2e2bd3df95c8bce3d12c4`。

libhcomm.so SHA256：`e42456a37524bf59a68e5b3fc37ee33d4d8979aa8aa51d0a36f8a6768a06bb37`。

证据包SHA256：`784adc6083b99de62f753ccef67b145bf6afa51cb077d89c8e1c9c8a0805d29d`；193个导出文件逐个校验通过。

ep16-clock-aligned-native-trace-00.json：91666条事件，12750415字节，SHA256 `8cb32a451906b5912df1d767d9f9716d1c5867572fa5045194e9308d0d041b78`。

ep16-clock-aligned-native-trace-01.json：91667条事件，12749677字节，SHA256 `8052848d4283687ee989f25cf07016bb03cf399b6854943b133d5ecbe94427ea`。

ep16-clock-aligned-native-trace-02.json：91665条事件，12749572字节，SHA256 `ccdbd9546109650fbf69c1751db01b1ce310188505c0f1eaf325c8f068f27888`。

本地完整证据：`artifacts/blue16-dispatch-supply-20261213/wave1`。rank0细粒度trace：`results/rank0000/native-timer-00/rank0000_timer.json`，另有sample01/02。源端原始采集目录：两节点`/home/codex-megamoe-supply-wave1-20261213`。SHA256SUMS、statistics.json、first-block-skew.json和supply-comparison.json用于复核。
