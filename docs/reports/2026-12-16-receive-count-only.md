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

## 构建与离线目标编译：通过

任务`ep64-bs256-recvcount-build` iteration 4完成扩展构建、8机部署及50个头文件身份核对。源码归档SHA256为`746f90d0540b82b5cd7c9d9a5a2675a1d4cdd25cd37a9325dcf748ca6b5b5b8d`，扩展SHA256为`2711f539946f691030e4de414da881016d185a8286b58dc14d7dc2934f686545`。代码身份为本地commit `32cedd0b99f461f9651bfac9a9e66e3c14ab4d83`，未push；绿区从核验过的d6992f3归档在隔离目录应用变更，三个修改头文件均核对蓝区commit的逐文件SHA256，其他运行源码沿用归档。

运行根目录为`/dev/shm/codex-megamoe-ep64-recvcount-bs256-20261216`。CANN 9.3、dav-3510、原JIT编译选项下，完整目标内核timer关闭和开启均编译链接通过，未加载执行。对应object SHA256分别为`173bf55dd3d7f834703a983671068b77ff9e326d94dbaec97f3e14a3b68ac519`和`6e447c61baaee8072f38973e8117843838d74329a303de1b891f966a0210292b`，大小148616和160904 bytes；编译器SHA256为`6c1bfec4cee603b62f1d853651ec96b621d8bce572c4ff8e4063ca2c2ae32b25`。证据在绿区`recvcount-build04/completed.json`与`recvcount-offline-jit01/result.json`。

此前三次准备均在编译前停止：Git工作区检查失败、Windows归档解压长路径限制、扩展路径前缀重复添加。随后从SHA256已核对的原始归档准备，扩展路径转换改为幂等，保留此前失败目录。没有把这些准备失败算作内核正确性失败。

`ep64-bs256-recvcount-correctness` iteration 2通过：64卡、每卡8组用例×2重复，共1024次候选输出对比，192份rank-relative trace、6144项逐core发送顺序检查全部通过。参考为native MTE融合路径，不是独立数学参考。第二次占用检查全64卡空闲后启动；原始回执在绿区`recvcount-correctness01/result.json`，汇总在`recvcount-validation02/result.json`，运行目录`/dev/shm/codex-megamoe-ep64-recvcount-bs256-correctness01`。首次依赖任务因构建前置失败停止，未启动NPU工作。

八组用例为`(tokens, seed, routing)`：`(256,0,balanced)`、`(255,1,balanced)`、`(128,2,balanced)`、`(256,1,uniform)`、`(255,2,uniform)`、`(128,0,concentrated)`、`(255,0,balanced)`、`(256,0,balanced)`。集中路由发往全局expert 0–5，覆盖其他expert和来源的零count；连续变化tokens及重复调用覆盖epoch和bank复用。每份balanced trace核对160个MTE packet、224个URMA packet、160个MTE barrier，384个packet身份唯一且每packet 4行；同机每peer 6个MTE，跨机每peer 2个MTE和4个URMA。所有core的已记录接收/SwiGLU起点不早于自身最后发送点。

正确性通过不代表耗时达标。已启动依赖正确性通过的`ep64-bs256-recvcount-aligned-comparison`，串行采集d6992f3和32cedd0同口径的独立ClockAlign+timer诊断；两者均逐次清零在放行前、采完3轮后再读回。尚待计时结果。

## d6992f3同口径基线：已完成

基线独立ClockAlign+timer采集及分析已完成，每卡3轮、32个AIV0，共6144个metadata样本。该数据对应实际开发基线d6992f3，替代此前引用其他通信策略版本bea15bb的22.033 μs作为本次比较依据。

| 指标 | Count | Mean μs | Median μs | Min μs | Max μs | P95 μs | 标准差 μs | CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AIV_METADATA | 6144 | 22.859805 | 22.632000 | 12.579000 | 36.652000 | 31.833100 | 4.986223 | 21.812185% |
| 插桩kernel span | 192 | 371.462370 | 371.220500 | 362.620000 | 384.234000 | 377.337400 | 3.493755 | 0.940541% |

三轮metadata均值分别为22.148647、25.908537、20.522229 μs，每轮2048个样本；存在轮间波动。拟合模型下放行偏差均为1 cycle，三轮最大校准误差界2.651、2.669、3.010 μs，不能忽略误差界。kernel span为timer诊断跨度，不是正式profiler task时延或端到端耗时。

192份JSON已下载至绿区`C:\Users\l00654177\Desktop\URMA技术报告\megamoe\ep64_bs256_d6992f3_localmtebaseline_clockalign_timer`，共86665530 bytes，全部SHA256核对，manifest SHA256为`528368ac0f6a68ae6e95725264ffa4c1026ffdd7cc8eb4655085042c56204ad6`。逐卡、逐轮与逐card/core原始统计保存在该目录及绿区`localmtebaseline-alignedtimer01/aligned-timer-statistics.json`。

截至进度回执`ep64-bs256-recvcount-baseline-progress` iteration 1，新版本计时调度PID42988经查询仍存活，16次占用检查均未满足全64卡空闲条件，尚未启动候选采集。不能把等待状态视作目标达标或失败；不重复启动、不干预其他负载。

## 32cedd0计时结果：未达标

后续采集完成，64卡退出0，三轮输出正确性与发送顺序检查全部通过；分析阶段仅因`<15 μs`均值门槛未满足退出1。6144个唯一metadata样本的均值22.181587 μs、median 21.667000 μs、min 11.755000 μs、max 35.575000 μs、P95 30.361950 μs、标准差4.711678 μs、CV 21.241393%。三轮均值为22.194721、24.699643、19.650396 μs；最大校准误差界2.685、2.675、2.677 μs。

与上述同口径基线相比，本次样本池均值下降0.678218 μs（2.966859%）。两次独立采集存在轮间波动，未作重复实验显著性或单项因果判断。候选插桩kernel span均值401.578516 μs、P95 410.071700 μs、最大416.324000 μs，高于基线371.462370 μs；尚未做正式timer关闭性能采集，不以这些诊断span冒充正式task时延。接收侧顺序寻址的scalar扫描和访存成本需要后续核查。

192份JSON共86668417 bytes，已下载绿区`C:\Users\l00654177\Desktop\URMA技术报告\megamoe\ep64_bs256_32cedd0_recvcount_clockalign_timer`，全部SHA256核对；manifest SHA256为`61fb5fb4384ff29f6882ab123390e84033812a74c0aa66d714ea771e62dad7f7`。逐卡、逐轮和逐卡逐轮分布及6144个core样本见该目录统计和CSV。绿区对比回执为`recvcount-aligned-comparison01/result.json`；采集PASS保存在`recvcount-alignedtimer01/result.json`，门槛未通过标记单列。正式性能仍受严格15 μs前置门槛约束。

## 后续实验：按来源协作接收count

仅改接收count的线程分工，发送代码、原weight/route和缓冲区布局保持32cedd0。EP64且每卡不超过8个本地expert时，core 0的512个SIMT线程按64个source×8个lane分组，6个有效expert lane连续读取并清零同一source count cache line，空lane参与warp归约但不访问GM。16个warp分别归约4个source，UB保存16×6个partial，所有writer fence与全block barrier后，各expert owner汇总16项、写回原总行数槽，按原ready/packed-block-count协议发布。其他形状使用32cedd0接收路径。

目的为减少6个接收core重复访问、清零同一来源cache line，且同时接收全部64个来源；这是待测假设。新增UB为384 bytes，不改变Workspace、wire format、sender warp分工或AIV_METADATA计时边界。CPU模型增加按来源warp归约与独立expert总数oracle对比，包含零count和来源不均匀路由，通过。目标CANN编译与设备并发/计时尚待验证；不得据CPU模型宣称目标已达成。

协作接收版代码提交`31cd1b13b523f0933655caaa236b4b29254e901c`，仅本地commit，未push。任务`ep64-bs256-recvcount2-build` iteration 1已完成扩展构建、8机部署和50个头文件核对；源码归档SHA256为`b2465c02653927d0fc3ee5f867e649e9aa8e5a0bb15514b3a254df1fe64cf3c2`，扩展为`7b4d36d0e35c1128f9f31b360ce1f3512d7b1f777160db3d20d6c0352adc1410`。运行根目录为`/dev/shm/codex-megamoe-ep64-recvcount2-bs256-20261216`。

CANN 9.3/dav-3510完整目标内核离线编译、链接通过：timer关闭object为149360 bytes、SHA256 `17ab5aa02d5d283e006d97741eb9a44ac9be50b8bcdb6051f38c10a437606afd`；timer开启161648 bytes、SHA256 `3bf2b50a38336dc8cc5cb849017331d1ff8f8b56523159cc4007b6607c5668b1`。均未加载执行；实际设备正确性和6144样本计时由独立的`ep64-bs256-recvcount2-validation`完成，尚待结果。

## 旧版阶段诊断：仅作优化线索

已完成的阶段诊断复测属于此前`9c12404`版本，不是本接收侧简化版。64卡、每卡3个输出及192份发送顺序trace通过。快照原校验错误地要求有符号clock64绝对值为正，3810个core样本被误判；实际无零快照、无每warp逆序。任务`ep64-bs256-phase03-recovered-analysis`从原始文件重新核对身份、完整性与顺序并恢复统计，没有重跑内核，原采集FAIL回执保留。

6144个诊断AIV_METADATA样本均值28.805263 μs、P95 32.694950 μs、最大36.992000 μs；该分支有额外阶段写入，不用于最终验收。count owner core 0–5的首warp在count接收/规约区间占其VF span均值55.50%，其余core在global-ready等待区间占58.56%。weight发布通常早于global-ready完成。区间包含通信等待、规约和诊断记录，不能解释成纯算术耗时，也不把不同core/warp的并行区间相加；原始SIMT clock64仅报周期，不转换成系统时间μs。

192份阶段JSON共18555619 bytes，已下载绿区`C:\Users\l00654177\Desktop\URMA技术报告\megamoe\ep64_bs256_9c12404_metadata_phases_retry03`，全部SHA256核对；manifest SHA256为`f2aa5a64416c981200fdef23731470a8d1922b33374353b43fce18361cee9c2a`。

## 31cd1b1设备正确性与中断恢复

原任务`ep64-bs256-recvcount2-validation`在rank-relative诊断导出阶段退出，64卡的8组×2重复输出检查均已写出PASS，但只有8卡写出全部三轮trace验证回执，因此原采集仍记FAIL，不作为6144样本验收。8台启动器均记录SIGTERM，sender PID为0；该记录不足以确定信号发起者。后续只读检查确认自身worker全部退出，各机`/dev/shm`空闲均大于842 GB，已查worker日志未发现异常。没有停止其他负载或重置设备。

任务`ep64-bs256-recvcount2-recovered-traces`从已有文件恢复独立证据：核对扩展和全部runtime manifest文件SHA256，复核64卡全部1024次输出回执及每卡第0、1轮共128份trace的SHA256、packet数量、来源分配和4096项逐core发送先于已记录接收/SwiGLU检查，全部通过。每trace仍为160个MTE、224个URMA、160个MTE barrier，384个唯一4行packet；同机每peer 6个MTE、跨机每peer 2个MTE加4个URMA。第三轮不完整导出不计入此次恢复检查；未重跑NPU，也不将rank-relative计时用于ClockAlign验收。

独立恢复回执保存在绿区`recvcount2-correctness-recovered01/result.json`，与原`recvcount2-correctness01/result.json`的FAIL状态分开保存。后续ClockAlign采集仍须新收齐192份trace、64卡三轮输出及6144个唯一AIV_METADATA样本，并重新验证发送顺序；严格均值<15 μs门槛和正式性能前置条件不变。

## 后续接收寻址实验：保留来源游标

在31cd1b1固定身份的独立ClockAlign任务执行期间，继续准备单独的AIV1寻址优化：同一expert visit跨M-block保留当前来源、来源起始行和count，只有切换expert visit或目标行回退到当前来源之前时才重新从来源0开始；行仍在已缓存区间内时不再读取count。缓存局限于本次内核的AIV1局部状态，未改变Workspace或发送metadata。payload flag未完整到达时仍退还原pipeline credit，同一行重试复用来源区间；全部epoch/data-as-flag检查和weight arrival不变。

`ExpertCursor::advance_to`在本模式按专家顺序处理连续M-block；零token专家被跳过，visit变化触发重新初始化。每个有效行小于该专家已发布总行数，扫描零来源后必然在rank范围内找到非空来源。CPU模型对EP8/16/32/64、tokens 1/15/16/17/128/255/256/512、balanced/集中/不均匀来源，逐行对比独立prefix oracle，包含跨M-block及同一行三次模拟flag重试，通过；同一专家每core累计count加载不超过来源数。未通过目标编译或设备验证，不宣称已消除整核跨度增加，也不将其混入31cd1b1计时身份。

## 31cd1b1完整ClockAlign验收：未达标

`ep64-bs256-recvcount2-aligned-resume`已完成独立采集，64卡三轮输出及192份trace的发送顺序检查通过、全部节点退出0。分析和下载成功，最终仅严格15 μs门槛失败。6144个唯一AIV_METADATA样本均值23.296419 μs、median 22.933500 μs、min 11.977000 μs、max 35.490000 μs、P95 32.095550 μs、标准差5.138598 μs、CV 22.057458%。三轮均值22.991971、26.887719、20.009566 μs，每轮2048样本。

拟合模型放行偏差每轮1 cycle，最大校准误差界3.327、3.323、2.652 μs。插桩kernel span均值398.827672 μs、P95 405.395450 μs、最大409.339000 μs，仍不能代替正式timer关闭profiler task时延。此次协作接收count未显示metadata均值改善，不据单次实验声称显著劣化或把轮间波动归因于某个算术操作。

192份JSON共86663625 bytes，已下载绿区`C:\Users\l00654177\Desktop\URMA技术报告\megamoe\ep64_bs256_31cd1b1_recvcount2_clockalign_timer`，全部SHA256核对，manifest SHA256为`e19855716f400f069b596ca010ff698b13409dfcb6bce7c291ca2754b7267640`。逐卡、逐轮、逐卡逐轮分布及6144个原始core样本保存在该目录的statistics.json和CSV。采集PASS与均值验收FAIL分别保存在`recvcount2-alignedtimer01/result.json`和`recvcount2-aligned-resume01/result.json`，未启动正式性能测试。

AIV1来源游标复用已单独本地提交`334d07580f297150faef4c408d306966b06b44df`，未push。初次构建请求在查找匹配离线脚本时停止，未创建构建目录、未编译或启动NPU；确认旧成功脚本使用Windows扩展路径表达式后，核对原始脚本哈希并规范化，再匹配本地已提交目标脚本哈希，重试准备。构建后仍须通过独立设备正确性和计时，不复用31cd1b1计时结论。

## 334d075目标构建：通过

`ep64-bs256-recvcount3-build` iteration 2完成隔离构建、8机部署、50个头文件核验及timer开/关目标编译链接。源码归档SHA256为`3bb02e7fca7f170300e3719b15cfb65e0d9c061ae2645ae15ae70a66e37df28a`，扩展SHA256为`010df2d503178bae914bd3e8b668a7f3c3b48636e7cb1b3a594a729728106150`，运行根目录`/dev/shm/codex-megamoe-ep64-recvcount3-bs256-20261216`。修改后主内核头SHA256为`81320470da5422ff84423ea6f0f3a6c96bed5380822ce4234251f2a9ae8a67e3`，comm/layout头保持31cd1b1身份。

CANN 9.3/dav-3510，编译器SHA256仍为`6c1bfec4cee603b62f1d853651ec96b621d8bce572c4ff8e4063ca2c2ae32b25`。timer关闭object 149360 bytes、SHA256 `c5da34bbe70bb5e07717a5bdb0223b685a722cc6055cfb49b0f00165007e8eda`，timer开启161648 bytes、SHA256 `77d5875197f6e71f4300792841bb543757c324f51491363411084e80c2f7d982`。离线object未加载设备，构建阶段未启动NPU工作。独立设备验证由`ep64-bs256-recvcount3-validation`执行，不能据构建PASS宣称正确性或15 μs达标。

## 已有trace的包络分析与本地offset重建实验

任务`ep64-bs256-recvcount-envelope-analysis`只读核对三版192份ClockAlign JSON各自的manifest和逐文件SHA256，未新增NPU运行。基线/32cedd0/31cd1b1的每卡32核metadata开始跨度均值分别为2.267151/2.193000/2.205052 μs，结束跨度均值2.657240/3.357120/2.418531 μs。核间启动错位不足以单独解释相对15 μs的全部差距；这些包络仍不能拆分轮询、传输或算术耗时，也不证明某项修改的因果效果。逐核与逐轮分布保存在绿区`recvcount-saved-envelope-analysis01/report.json`。

下一实验在334d075上仅改变packet prefix的发布位置。EP64协作接收模式已有同一来源全部本地专家count，可在每个8-lane来源组内对`ceil(count/16)`作exclusive prefix，得到与原发送端完全一致的packet offset。接收端写入原`dispatch_inbox_packet_prefix`的对应epoch bank/来源/expert槽；所有写入仍经过既有每线程fence、全block barrier及专家ready发布。发送端省去远端prefix写入和其后专用fence，仍按原count地址、arrival bit和bank发送count。其他模式维持原远端发布路径。

原发送端本地`dispatch_source_packet_prefix`、rows、source epoch、weight/route内容、packet地址和枚举顺序均保留，跨机前两packet MTE后续URMA、机内全MTE以及完整epoch/data-as-flag检查未改。没有增加GM buffer，也没有改变AIV_METADATA计时边界。接收ready之前不得读取重建offset，payload仍单独等待全部flag；同一epoch的count和offset不跨bank复用。

CPU模型新增32-lane、4个来源组的分段scan，与原发送端逐专家求和oracle逐项比较，涵盖零来源/零专家、非16行整除和不均匀路由；原count归约、来源寻址和Combine分组检查继续通过。该实验尚未通过目标编译或设备验证，不宣称达到15 μs。

## 9fa1019本地packet offset重建构建与334d075状态

本地offset重建提交`9fa1019ab821fa50921c923c8280260fcf7e4ee5`目标构建、8机部署和50头文件核验通过。源码归档SHA256 `7f9bdf45d99014cd7b60619020642e2748c8b64924ce0f1f3694d03c7ad8874f`，扩展SHA256 `674ce152d913442e34200ec63b6fe2e757c56efdcbeadc82628df912d2f14296`。timer关闭object SHA256 `08e762dd431a02cd715f44b4e17aa4380e92733df57b4c89f2d9f0d4c9f8c8f5`、149360 bytes；timer开启 `f42472e019e426414c6c4cfee8f8033a263ae71fa29f1873b86a25be92498b70`、161648 bytes。未加载执行离线object，未宣称15 μs达标。

334d075设备任务在正确性阶段返回非零退出，后续只读审计确认64卡全部8组×2输出回执和三轮trace回执均PASS，192份trace均存在；启动器均记录SIGTERM，现自身worker为0，已查日志无异常。原FAIL保留，先复核文件、另建恢复证据，不将其解释成数值或发送顺序失败。用户要求优先打点路由扫描，故下一设备采集为独立诊断提交486a69f，报告见该诊断分支`docs/reports/2026-12-16-route-scan-profile.md`；334d075和9fa1019未插桩版本的6144样本验收仍待完成。

## 基于细分诊断的下一实验：合并全局packed-count发布

细分诊断bec505b已通过64卡×3轮输出、阶段工作量和6144项发送顺序检查。其原始周期均值显示：count到达轮询5706.950 cycles，接收block barrier 9494.590，expert total fence 618.734，发出packed-count更新后receiver global-ready等待7418.182；其他core的global-ready等待23908.206。packet-prefix计算87.212、source count partial归约92.010。区间跨warp/core重叠，block barrier包含等待较慢warp，不视为纯barrier指令成本；原子发射40.818也不是完成延迟。这些结果支持优先验证packed-count发布方式，不能直接证明因果。

在未插桩9fa1019基础上，coalesced EP64接收分支把6个expert lane分别更新同一packed-count地址，改为首warp汇总各expert的routed M-block数，由thread 0一次原子增加`6*arrival_bit + block_sum`。保留每expert total写入至ready之前的fence，再由首warp所有lane在ready之后fence、参与完整32-lane归约，最后仅一个lane发布packed count。接收count、offset写入之后原有全block barrier保持；未删除epoch、payload flag、weight arrival或ready条件，没有新增GM buffer或改变wire format/计时边界。

CPU模型核对各expert独立oracle算出的M-block数和原6次packed增量之和，与新一次发布的高位arrival及低位blocks完全一致，包含零专家/零来源、尾块和不同tokens/routing，通过。还须目标编译及完整8组×2重复设备正确性、发送顺序和未插桩6144样本验收；不据诊断数据宣称达到15 μs。

## 46173d6目标构建与验证脚本

合并packed-count发布代码已本地提交`46173d60681f913ca10c46e54cb57178e779203d`，未push。构建、8机部署、50头文件核对和CANN 9.3/dav-3510 timer开/关完整目标编译链接通过。源码归档SHA256 `9320f723f2fd0c860c11239d049e77ac1b23c25425381a6601cac4a387bea139`，扩展SHA256 `60bacecd824e30f6decb0d8158ba9e34d2a6c37fb78aabc968ba8d0ffa531b96`。运行根目录`/dev/shm/codex-megamoe-ep64-recvcount5-bs256-20261216`，comm头SHA256 `0c3e075010377842e3695abe1a5263f71a211f804b9f062cd1eed9b6be99b0f4`，main/layout头保持9fa1019身份。

timer关闭object 149360 bytes、SHA256 `377e4d68becd06bcb272c80dbb79c373785369bfcbbb3c7221aacd4b08aed22e`；timer开启161648 bytes、SHA256 `2f32becc8fcb699e9eb4ed652ba2e9086786d4854bee5182977944495ba0d9d9`。离线object未加载设备，构建阶段未启动NPU工作。

测试脚本本地提交`adbd32d`，未push。先运行完整8组×2重复，随后只读核对版本、包/全部运行文件、worker源码SHA256、每卡16次输出回执、192份原始trace的packet与发送顺序，并确认自身worker为0，建立独立`recvcount5-correctness-certified01/result.json`。原始`recvcount5-correctness01/result.json`及节点进程退出码保留；如果检查完成后启动器非零退出，不能改写为原进程PASS。缺失或失败的任何输出/trace、未退出的worker均使后续停止，不重跑已完成用例。

未插桩版本的3轮ClockAlign采集与15 μs门槛保持不变。正式性能脚本的20次exp/30次MegaMoE循环AST与此前脚本一致：BF16[20000,30000]、AllReduce后一次同步、无窗口内辅助算子/同步/读回，timer关闭，按原始profiler每内核名/Task Type取后25条。只有真实6144样本池均值<15 μs且正确性和发送顺序证据通过才放行；各阶段原始进程状态单列。

## 46173d6重复调用失败：等待计数，尚未闭合根因

最初完整验证请求没有Bridge任务目录、运行状态目录或对应Python进程；只读任务`ep64-bs256-recvcount5-delivery-boundary`确认后，实际由`ep64-bs256-recvcount5-correctness` iteration 1启动测试。该次8台节点均退出1，8组测试未完成，没有最终正确性、trace或metadata回执，不是已完成数据导出时的SIGTERM。没有启动ClockAlign验收或正式性能。

后续只读审计确认64卡首个balanced用例repeat 0均有内核完成和输出比较PASS记录；repeat 1提交后发生507015/AICore exception。首个plog错误是AIX_S_ERROR，设备扩展信息为timeout or trap；已保存stdout显示若干卡的`metadata count timeout`读到packed_count=0，rank58还有等待来源count的超时。所有8机comm头实际SHA256均与46173d6相符，自身worker均已退出。原FAIL保留，首轮64条通过记录不能替代全部1024次输出与6144项顺序验证。

首轮内核完成时间在1797405270.699附近，快卡在5270.738附近输出比较通过并提交repeat 1，部分慢卡直到5330.779附近才完成首轮本地输出比较；相差约60秒。输出比较代码只含本地NPU计算与item读回，没有跨卡collective。该时间线支持检查跨卡提交错位与计数等待的相互影响，尚不证明原子归约错误或具体内存顺序缺陷。下一项对照采用未改变内核的9fa1019，保持相同8组×2重复、输出检查和trace流程，只改变已核对的版本及隔离目录/端口，以区分旧路径已有问题与新聚合发布改动。此对照不属于性能验收，不据此更改15 μs门槛。

## 对照通过与发布屏障修复草案

`ep64-bs256-recvcount4-control-correctness` iteration 1返回PASS：未改变内核的9fa1019在相同8组×2重复及三轮trace流程下，64卡正确性与trace回执均PASS，所有节点退出0。该对照把排查重点缩小到46173d6的合并发布改动，但单次对照仍不足以证明具体硬件内存顺序根因。

当前修复将ready之后的threadfence移到全block路径，增加512线程共同参与的syncthreads，再由首warp归约、thread 0发布唯一packed-count更新。这样在把发布职责交给thread 0之前，显式汇合各专家owner的ready-store fence；warp数值归约本身不承担跨线程发布的内存顺序证明。原count/offset写入后的fence与barrier、总数写入至ready之前的fence、epoch、完整payload flag和发送顺序不变。

提交前重新运行接收count、分段packet offset、来源游标及packed-count算术CPU模型，通过。此草案尚未完成CANN目标编译和设备验证；不声称已经修复重复调用超时，也没有未插桩6144样本或正式性能结论。用户要求先将当前代码提交并推送到远端新分支，故以明确保留该验证缺口的实验分支交付，随后继续验证。
