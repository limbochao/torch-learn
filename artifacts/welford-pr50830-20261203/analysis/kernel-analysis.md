---
published: false
---

快照生成时间：2026-12-03 14:39:07+08。源码按2026-12-03 11:55+08锁定，版本hash见正文。
card6两版主75项均完成：master34性能PASS/41性能FAIL，perf42PASS/33性能FAIL，75对采样有效。
4个fullgraph均成功编译/执行；master2性能PASS/2性能FAIL，perf全部性能PASS。
代表准确性仍为partial：master固定10项含tail已通过，已知qcvdual/热点2192集成FAIL；其余结果仍在回收。
同卡原case/default-autotune复测由11项扩为12项，使用v3队列；未执行共同fixed-config优化实验。
本文件是当前分析快照，部分章节保留较早快照的结构证据；进展以接力状态文件为准。

`<task>/...`明确表示项目外证据，不是仓库内文件链接；全量JSON、日志、trace、生成代码/IR均留在项目外。
`<master-run>`/`<perf-run>`对应本文源码pin下card6正式run；`<diagnostic-run-card2>`仅为旧环境诊断。
源码别名M/P分别指`<task>/master-pr50830/torch_npu/_inductor`与
`<task>/perf-welford-dev/torch_npu/_inductor`；生成物N/M数字指相应正式run的case序号。
I/J获胜IR别名分别位于`<task>/evidence/runs/<perf-run>/triton_cache`与
`<task>/evidence/runs/<master-run>/triton_cache`，必要获胜hash按正文保留。
这些引用只标证据身份；尚未隔离验证的优化候选不记为已实现收益。

# 2026-12-03 11:55锁定源码的kernel分析

源码截至2026-12-03 11:55+08锁定为master86b017ed+PR head3b9d2c4，
fresh merge c8e136c96e2de5c7ce798f6fd169178552d9040e；不声称报告完成时远端refs仍是这些值。
PR于2026-12-03 11:42:58+08更新，删除旧canonical模块并修正centered helper。
本地已按fresh merge复核源码，机制见source-analysis.md。
正式性能使用新授权卡6两版串行75项；卡1/2所有性能仅诊断。
两版正式75项均已完成、75对时间有效；master34性能PASS/41性能FAIL，perf42PASS/33性能FAIL。
没有compile/runtime/sampling error；部分长任务与基线漂移保留raw结果，12项同卡默认autotune复测待完成。
4个fullgraph case两版均编译/执行成功；perf4项性能PASS，master2项性能PASS/2项性能FAIL。
新head34项代表准确性仍在跑；性能PASS不等于精度PASS，不能把e142 DSL或61c失败转记当前版本。
最新partial为master固定10项含tail通过，qcvdual/热点2192两个FP16集成FAIL，dtype边界候选见source-analysis.md第6节。

## 保留的旧诊断证据

完整旧分析移到kernel-analysis-intermediate-e142.md，各旧生成物明确对应当时source。
perf仍aae6b075，结构可解释该分支，但卡6具体tile应看本次best_config。
卡2perf首20证据`<task>/evidence/runs/<diagnostic-run-card2>`，
41份profile、680条真实kernel/task精确匹配，82条SQE排除、issues为空。
BNlarge/GN/GNlarge/INlarge四项Max/Min>=10，保留原值，不能用长尾比值声称收益。
详见pmu-analysis.md、pmu-perf-device2-first20.json；正式卡6当前分析见pmu-perf6-analysis.md。

| case | 卡2perf诊断结构；不保证卡6同配置 |
| --- | --- |
| LN/LNlarge | 单kernel，Rtile512/rows8/block152，两pass各16轮 |
| tail R8191 | 单kernel，Rtile512/rows8/block152，各16轮，前511lane count16/末lane15 |
| full R8192 | partial两个R4096 programs+R2 combine，两次launch |
| GN | 单kernel融合统计、归一化和仿射，grid48 |
| ModelA bs286/143 | 连续R8192，Rtile128/rows64，各64轮，取消显式clone |
| ModelA bs18/36/72 | Rtile256/512/1024，各32/16/8轮，outer/grid不同 |
| E1各bs | fullR1024*8、逐channel scalar loop、两遍跨距输入，一个fused kernel |

E1旧perf生成目录为
`<task>/evidence/runs/<diagnostic-run-card2>/`
torch_compile_debug/<debug-trace>/torchinductor；
model__15_inference_15.15/output_code.py:119/155读取r4+8*x1+640*r3+655360*y0，
每channel每r3仅8个连续FP16元素、r3跨度640；:171输出连续r4+8*r3+8192*x1+655360*y0。
这是索引事实，真实DMA合并、HBM读取次数与片上reuse需IR，不能从DSL文本直接推出。

## 新head必须重新核对的结构

1. metadata不再有looped_welford_axes；核vectorized_welford_axis与普通SplitTiling/IndexAnalysis。
   多个静态R/outer的纯Welford可选SIMD row tile，mixed/dynamic须保普通policy。
2. E1/BN多轴核相邻channel向量化、连续物理块、两pass公共golden basis与store alias/重排正确性。
3. 命中full_tiles分支的整除tile应共享scalar count、centered合并和静态总count；
   查低层scalar除法/reciprocal及count=1冗余是否消除，不按DSL统计机器指令。
4. tail非整除仍须逐lane count/首次有效样本初始化，最终centered helper；
   不能套旧raw-moment失败，也不能删除mask或改为全局count。
5. 新heuristics普通搜索对齐row BLOCK，优先有界整除tile但允许fallback；
   不再套旧rows≤8/单R轴loop/stages3。记录卡6grid、Block Num与最佳配置。
6. IR split/GN分解本次head前进未变，但最新master wrapper、kernel数量、统计buffer与融合须重查。
7. 两遍x或loop内rsqrt仅是DSL表达；低层IR确认CSE、hoist、buffer与实际DMA后再归因。

## 精度只对实际source生效

中间61c旧PR的tail在<diagnostic-accuracy-run>失败：
seed0、物理1/逻辑0，对eager不匹配62,924,523/67,100,672、非有限23,450,833，
双方有限元素对max_abs=1676.8354135751724；对CPU FP64不匹配62,924,431。
同输入eager对CPU FP64通过，max_abs=0.0005602433758780112。
旧790eae与其同值；这些是旧数学路径实测，不能标作最新c8e136失败。

新helper已改centered weighted merge，本次新head固定10项已包含同标准10000.0+randn tail并通过。
CPU FP64先.detach().cpu()后.double()，不在NPU上做double；非有限另计数，max_abs仅有限元素对。
perf固定10 seed0已过，tail相对eager max_abs约8.26e-4/CPU FP64约6.21e-4，rtol1e-3/atol5e-3，
但不覆盖65项集成或所有分布。ModelA标准第一tensor直接empty_strided，性能PASS不构成精度。
正式性能解释附新source准确性状态，区分SAMPLING_ERROR、性能FAIL与ACCURACY_FAIL。

## 卡6本次perf：连续LN、双归约和独立多LN的结构

本节先记录aae6b075本次compiled与各case的eager；两分支完整75项对照见报告后面的freshmaster与完整汇总段。
2026-12-03T0502完整perf6快照已有75个采样对，42 PASS/33 PERFORMANCE_FAIL，没有sampling issues。
perf四个fullgraph均实际编译并性能PASS；master最终均成功编译、2性能PASS/2性能FAIL。
标准耗时为op_statistic的Total Time(us)/10，不包含编译、host开销。
PMU管线可重叠，下列Vec/Scalar/MTE2/MTE3不相加，也不能直接当作独占时间。

生成物统一前缀P为：

```text
<task>/evidence/runs/<perf-run>/
torch_compile_debug/<debug-trace>/torchinductor/
```

表中Mi指`P/model__i_inference_i.i/output_code.py`，引用行号已按本次文件复核。
最佳配置来自同run的inductor_cache，绑定实际block符号与PMU grid；不能只按2字符目录取第一个配置。
例如yd目录的qcv第二LN配置为919b0d78开头、YBLOCK16，另一个YBLOCK4属于E1，见配置JSON。

### 同为R8192，固定LN与Welford286选择了不同row/R tile

| case | eager us | compiled us | gap us | rows/Rtile | grid | 每row tile的R循环/每pass |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| layernorm | 374.0788 | 386.4533 | +12.3745 | 2/4096 | 56 | 2 |
| layernorm_large | 373.5254 | 389.5872 | +16.0618 | 2/4096 | 54 | 2 |
| welford_286x64x1024 | 832.3828 | 1193.2013 | +360.8185 | 64/128 | 48 | 64 |

Welford286标签的1024不是实际R。M23:50、85-87明确FP32连续输入(286,64,8192)，M=18304、R=8192。
best_config为YBLOCK6/Ysub1/Xsub64/Rsub128、multibuffer=True、1warp/2stages，grid=ceil(286/6)=48。
M23:90每program六个Y tile，:98-100每tile分配64×128的mean/M2及一个scalar int32 count，
:101-110进行64轮统计更新与centered combine，:115-130再进行64轮归一化/仿射输出。
输入load分别为:104和:118；gamma/beta为:119-120。DSL的rsqrt位于:123-126输出loop内部，
但获胜TTIR已将它移出R loop，不能把hoist rsqrt列为待做优化；详见后面的IR核验。
真实GM事务、UB压力与DMA合并仍没有native证据。

固定LN的M0:99-112、117-132用Xsub2/Rsub4096，统计和输出各两轮，XBLOCK152意味着每program76个row tile。
LN0实际4×2048行，LNlarge2×4096行；两者M=8192，小于Welford286的M=18304。
row tile、program数和总工作量同时变化，不能把43.35%差距只归因于64/2轮数。

| case/side | Duration | AIV | Vec | Scalar | MTE2 | MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LN eager | 374.0788 | 373.6460 | 114.7303 | 62.3382 | 357.8301 | 327.9871 |
| LN compiled | 386.4533 | 386.1080 | 202.4638 | 49.5214 | 241.5352 | 66.2421 |
| Welford286 eager | 832.3828 | 832.0320 | 254.4950 | 135.9927 | 793.2271 | 721.6021 |
| Welford286 compiled | 1193.2013 | 1192.8580 | 354.2757 | 126.3509 | 1152.3602 | 311.6351 |

Welford286的eager Min/Max=830.597/834.969us、compiled=1187.023/1201.207us，本窗口没有极端长尾。
MTE2在compiled约1152us，与总Duration接近，Vec也较eager增加，支持优先检查读取/排布与更新工作。
这不能单凭管线比例确定唯一瓶颈。可验证候选是联合调整外层rows与Rtile，减少64轮递推依赖，
同时核对连续块的DMA、multibuffer与UB使用；每个候选保留centered精度并比完整forward。
ModelA286也采用64/128 tile，但eager有额外TensorMove；其融合收益不能当作纯LN更快的证据。

### qcv双归约的1453us增量同时涉及LN1输出和跨距LN2

标准forward见test_welford_norm_ori.py:561-569：两次Add、LN1、view/permute/reshape、LN2，返回LN2和LN1统计。
实际FP16张量共有512×80×8192=335544320元素，单张约640MiB；不是标签512×80×640。
compiled为三kernel，总8400.4605us；eager总6947.4086us，增量1453.0519us（+20.915%）。

| compiled阶段 | us | 占compiled | 实际操作与结构 |
| --- | ---: | ---: | --- |
| red_add_native_layer_norm_permute_0 | 1410.2217 | 16.79% | 重算Add输入，计算LN1统计，128轮R |
| poi_add_clone_native_layer_norm_pe_1 | 3508.9285 | 41.77% | 再读输入并Add，LN1归一化/仿射，写中间张量 |
| red_unsafe_view_add_clone_native_2 | 3481.3103 | 41.44% | 跨距LN2；获胜TTIR的统计/输出共用一次input load |

三kernel均Block32。eager每forward两Add共3510.6355us、两LN共1843.2854us、Transpose1593.4877us。
eager同OP Type的Count20表示两次调用，按Total/10算forward贡献，不能把Avg当forward总耗时。

第一kernel的M20:111-113读取x、bmm和bias，:114-115 Add，:120更新统计，:123合并。
best_config YBLOCK16/Ysub1/Xsub80/Rsub64/multibuffer=True，因此每program16个Y tile、每tile128轮R。
仅输出两个(512,80,1) FP32统计buffer（M20:394-399），没有输出归一化后的640MiB张量。
第二kernel因此在:211-213重新读取三个输入，在:218-220重新Add，:221-226完成LN1归一化和仿射。
它不是纯Add；gamma/beta与mean/rstd读取在:214-217，总计7条load表达及1条store。
best_config是SIMT_ONLY、num_warps32、ZBLOCK16/Zsub1/Ysub512/Xsub8，每program16×160个tile。

`clone`这个kernel名也不能证明已经物化为LN2所需连续排布。wrapper M20:402分配的buf4实际为
shape(512,80,1024,8)、stride(655360,8,640,1)，:228按线性`x2+8*y1+655360*z0`写入。
第二LN的:317/:353按`r4+8*x1+640*r3+655360*y0`跨距读同一buf4，
每r3仅8个FP16元素连续，r3跨度640元素；:369输出才是`r4+8*r3+8192*x1+655360*y0`连续排布。
其best为YBLOCK16、R3sub1024×R4sub8、multibuffer=False；M20:305-306每program串行16×80个row，
DSL每row统计和输出各一次full R，但获胜TTIR已CSE为一次input load，两个R loop也已折叠。
adapter显示跨距input复制到连续local tensor后由统计与输出共用；native spills/reloads仍未知。
不能从元素跨度或MLIR local tensor直接计算带宽、实际DMA事务或物理UB占用。

| compiled阶段 | Duration | Vec | Scalar | MTE2 | MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LN1统计 | 1410.2217 | 1168.9048 | 750.2343 | 1384.0024 | 7.1457 |
| LN1输出 | 3508.9285 | 3507.7237 | 1.0186 | 0.0040 | 0.0010 |
| LN2 | 3481.3103 | 1625.9532 | 169.0396 | 2537.6372 | 329.2950 |

SIMT_ONLY的LN1输出管线字段几乎全为Vec，但DSL明确仍load/store大张量；
在没有确认SIMT访存如何计入这些字段前，不能把MTE近零解释成无内存成本或纯算术瓶颈。
LN2的MTE2和Vec都较高，而LN1输出与LN2各约42%；这支持先核对两阶段布局与kernel type组合。
候选一是物化LN1输出为LN2连续布局，比较“重排store成本+连续LN2”的总时间与当前6990.2388us；
候选二是验证LN1输出的SIMD/SIMT选型与tile，保持真实读写和FP16转换语义；
候选三是调整LN1统计tile或LN2相邻channel向量化，不能只优化统计公式就预期覆盖整个20.9%差距。
上述都未改kernel或运行验证，精度必须覆盖LN2和返回的LN1 mean/rstd。

### 独立双LN代表：4854×8×8192，两个launch各自都有64轮统计

zj_v316fr_multi2ln_64_4854x8x64本次eager1794.7403us、compiled2268.9011us，增量474.1608us（+26.42%）。
标准forward为test_welford_norm_ori.py:1351-1356，分别对view_265/view_266做LN后返回两个结果，
两个LN之间没有数据依赖。M53:172和:183复用同一个triton kernel、不同input和output、同raw_stream0，
按wrapper顺序launch；不能把这里解释成前一LN输出喂给后一LN，也没有可消除的Transpose/Add。
eager与compiled均每forward两次LN，因此不能把差距归因“多了一个kernel”。

M53:50输入实际FP16(4854,8,8192)，每个LN有38832行；:92-94固定Xsub8、R8192。
best_config dj/aa88feaa开头为YBLOCK88/Ysub8/Xsub8/Rsub128、multibuffer=True、1warp/2stages，
grid=ceil(4854/88)=56，每program11个Y tile，每tile64行。
M53:87的runtime DeviceProperties.multi_processor_count=56是生成metadata，不能代替硬件物理核心查询；
本文的Block Num/grid均为launch维度，不把它们直接等同物理核心数或实际占用。
M53:105-107分配8×8×128的FP32 mean/M2与scalar int32 count；:108-119统计64轮后合并，
:124-143输出64轮。:111/:127均连续读取对应row的R，:128-129加载affine。
DSL输出循环内:133-136出现variance/rsqrt，获胜TTIR已移到该R loop之前。

OP Type相同导致op_statistic聚合20调用：eager每call均值897.37015us、compiled1134.45055us。
对应Min/Max为892.891/901.765与1112.535/1166.348us，两侧Block56。
本次20条kernel_details均与count/Total相符，pipeline每call均值如下：

| side | Duration | AIV | Vec | Scalar | MTE2 | MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| eager LN | 897.3702 | 897.0610 | 614.0661 | 99.3927 | 854.9332 | 782.7187 |
| compiled LN | 1134.4506 | 1134.1550 | 807.3324 | 263.8183 | 991.3565 | 246.7979 |

此case两侧均Block56仍慢，所以只用launch数量解释不足；统计递推、tile布局与输出工作值得优先测。
本次kernel没有逐lane weight，rsqrt也已hoist，这两项从候选中删除。
Xsub8固定，rows1/R8192不在现有kernel的搜索空间；应先核对no_loop/行轴策略与现有候选覆盖，
再确定额外row/R配置是否可达，保留two-output精度。
两个LN可并行的图事实不等于应立刻跨stream执行；它们各有56program，先优化单LN tile更直接。

### 首58项的阶段排序：按绝对增量排，而非只看百分比

| 顺序 | case | compiled-eager us | 已支持的工作类型 |
| --- | --- | ---: | --- |
| 1 | qcv dual | +1453.0519 | LN1统计/归一化仿射、输入Add、LN2跨距归约；三阶段混合 |
| 2 | v316fr dual LN 4854×8 | +474.1608 | 两个独立LN，连续输入、每pass64轮；没有重排或其他算子 |
| 3 | v306 dual LN 2461×8 | +372.3933 | 标准forward为两个独立LN；具体配置须看该case生成物 |
| 4 | Welford286 | +360.8185 | 单连续LN，统计与归一化仿射融合；每pass64轮 |
| 5 | v316fr dual LN 5184×1 | +211.9103 | 两个LN，具体tile与低层工作尚待核对 |
| 9 | tail R8191 | +90.0210 | masked统计/归一化仿射；外层与Rtile取舍 |
| 较后 | full R8192 | +0.3156 | partial+combine两launch；可优化但当前绝对差距小 |

完整75项排序与两种Max/Min flag的分组解释见文末；本表保留首58的阶段证据。
其他case窗口Max/Min正常不代表跨任务环境绝无漂移。

## 本次获胜配置的TTIR/adapter核验

证据来自同一正式perf6 run的`triton_cache/<hash>/`，通过best_config的triton_cache_hash选中，
selection及34份文本SHA256见`<task>/evidence/winning-ir-perf6-selection.json`；本地复核34/34匹配、缺失0。
`.source`是较早前端MLIR、`.ttir`是优化后的Triton IR、`.ttadapter`为buffer/layout lowering。
本次没有native ISA/机器码；以下结论限定为相应IR层级，不能证明无spill/reload或实际UB占用。
JSON的shared=1、required_ub_bits=0不作为物理UB数值，memref.alloc尺寸也不是实物占用结果。

为缩短引用，I0/I9/I20a/I20b/I20c/I23/I53分别表示以下cache目录：

```text
I0   3DHAWV3VGSOIOJ5LGJWWQ3U2PEJSANM5OEEK25IILCCL2RLOKAZQ
I9   YPVMSFUCVEP4RP26ENLRXSZ22CHI5MZYGJBC5BYBGNC2PMP2UUYA
I20a NUEO2CKQ4IU27OXSF6YV2LNRL4V3754CNEB76STUEAMLDUYO7ZNA
I20b PZTPIN7FHDITFDYBTG2QO3DEF3J4OUB7BDPZG2Q6F2PLOLLWP3KQ
I20c BDIL23YGHVUXKQQLNQDLRATBPL6JCTWWHXTHBF4OODRK3DFALIDA
I23  MNYGOC6T23ZU3XVYP2J2ZXTBXIAGGJUTDQK35MEAESIPJ4SBIXIQ
I53  QJQILUUTXOSLBYMUEGMJOONE47FF3ZTBSW264IB6WR2TK73EVEIQ
```

I0/I9/I23/I53文件名前缀为triton_red_fused_native_layer_norm_0；
I20a为triton_red_fused_add_native_layer_norm_permute_0，
I20b为triton_poi_fused_add_clone_native_layer_norm_pe_1，
I20c为triton_red_fused__unsafe_view_add_clone_native__2。

### 已完成的优化与仍保留的循环

| IR | 统计R loop | carried state | rsqrt位置 | input load事实 |
| --- | --- | --- | --- | --- |
| I0.ttir | :77，2轮 | mean/M2/i32 count | :130-134，输出R loop之前 | :85/:142，两遍 |
| I23.ttir | :60，64轮 | mean/M2/i32 count | :112-116，输出R loop之前 | :68/:124，两遍 |
| I53.ttir | :71，64轮 | mean/M2/i32 count | :125-129，输出R loop之前 | :80/:138，两遍 |
| I9.ttir | :81，8轮 | mean/M2/i32 count | :136-140，输出R loop之前 | :93/:152，两遍且保留mask |
| I20a.ttir | :65，128轮 | mean/M2/i32 count | :131-135，统计之后 | :73/:79/:82，三input |
| I20c.ttir | fullR循环已折叠 | 无Welford loop state | :91-93，每row一次 | :65，一次并由输出复用 |

这里“两遍”表示优化IR保留两条遍历的load，不直接等同两遍HBM事务。
I23.adapter:32与:106保留64轮统计和输出；:51/:125各有输入memref.copy，:100-106先算rsqrt再进输出loop。
I53.adapter:36与:109保留64轮，:53/:126为输入copy，:103-109先算rsqrt再输出；
I0.adapter:44/:125保留两轮，:70/:151为input copy，:119-125 rsqrt也在输出loop前。
scalar reciprocal也已先算再广播：I23.ttir:71-74、I53.ttir:84-87、I0.ttir:88-91，
不能再把“先算scalar reciprocal”当作perf分支尚未做的优化。

I20c是最明显的DSL与优化IR区别。M20 DSL有weight初始化、count更新与两条input load，
获胜TTIR:54/:57只剩Y/X loop；:65 load一次、:66转FP32，:67-84直接centered sum/平方差规约，
输出:89-95复用同一输入值，:104 store；没有carried weight或count递推。
adapter:28-33把stride[640,1]的1024×8输入copy到连续memref并转FP32；:36-60求统计，
:73直接复用先前的%14做归一化，:90-92写连续FP16输出。
这证明本IR层已有full-tile state DCE与load CSE；native是否spill/reload没有证据。
BN/GN未取获胜cache，不能把I20c的DCE结论直接转记所有BN/GN；它们的候选仍需各自IR确认。

I9.ttir:51-58构造静态lane权重，前1023 lane为8、末lane为7；:112-118使用静态总8191求mean，
:121-129以centered delta²合并M2，只有两个reduce，没有额外weight reduce。
mask与首次样本select仍在:104-109，不可删尾mask或把每lane权重都换8。
这将tail优化重心限定到row/R/layout与尚存的update工作，不再重复提出known_count省weight规约。

### 剩余可核对的算术与搜索边界

perf仍保留first-sample select：I23.ttir:79-82、I53.ttir:92-95、I0.ttir:96-99，
对应aae6b075的`<task>/perf-welford-dev/torch_npu/_inductor/runtime/triton_helpers.py:131-136`。
最新master+PR的c8e136的`<task>/master-pr50830/torch_npu/_inductor/codegen/triton.py:4333-4342`明确在full tile省首样本select，
但:4746-4751在有outer mask时要求多R轴且连续/unpacked，所以singleR LN/M53/DJW不走这个分支。
这不能算成这些singleR case的源码收益；多R实际命中仍须获胜IR，tail masked路径单独保持正确性。

M53的Xsub不是现有autotune的自由变量：生成函数:91没有X1BLOCK_SUB参数，:93固定8。
perf `<task>/perf-welford-dev/torch_npu/_inductor/codegen/triton.py:2146-2149`跳过static no_loop参数，:2628-2643写整轴长度；
`<task>/perf-welford-dev/torch_npu/_inductor/codegen/split_tiling.py:299-310`仅按outer轴小于4KiB估算选no_loop，不把整个R工作量计入这个条件。
`<task>/perf-welford-dev/torch_npu/_inductor/runtime/tile_generator.py:157-158`、:445-446、:561-562跳过no_loop轴下降搜索，
所以Ysub最低1时仍为8行；Welford286固定Xsub64时最低仍64行，不能直接建议rows1/R8192。
候选应先让Welford-aware的行轴选择策略保留可调Xsub，再比较连续读取/递推轮数/状态大小的取舍。

按perf `<task>/perf-welford-dev/torch_npu/_inductor/config.py:43-45`的A5配置UB估算256KiB、metadata split_axis_dtype=FP32与3个input pointer，
`<task>/perf-welford-dev/torch_npu/_inductor/runtime/tile_generator.py:134-135`的tile上限约21845元素。这是候选过滤估算，不是测到的物理UB占用。
即使Ysub降到1，M53的固定8行×R8192=65536仍超该估算，Rsub4096也超限；
Welford286固定64行时，Rsub512也超限。因此“把当前Rsub直接调大到8192”不是可达候选。
M53和Welford286的输入outer维连续，合并成(M,R)可保留相同物理元素和统计语义，
同时解除固定X轴并进入2轴balanced outer策略；这是可用同一输入验证的政策假设。
需要比较原shape与outer-flatten后的生成物、合法配置和准确性，再决定通用outer合并/行轴策略；
不能改标准case名字/shape后把新时间充当原标准成绩，也不能预设full-R就一定更快。

即使Rsub可调，现有搜索也不是全row×R组合枚举：`<task>/perf-welford-dev/torch_npu/_inductor/runtime/tile_generator.py:134-136`按配置UB估算上限，
:220-222/:280-290拒绝超限或过小tile，:306-347与:544-580按下降路径产生候选；
:477-484已经给非SIMT_ONLY候选成对尝试multibuffer=True/False。
_add_balanced_outer_reduction_configs:502-508要求总轴数2，本次M53/I23有3轴，未覆盖该补充策略。
这些只是生成范围；实际哪些候选编译/测过还须autotune记录，不宣称已有全组合穷尽。
最新c8e136的非persistent selector在`<task>/master-pr50830/torch_npu/_inductor/codegen/triton.py:1624-1625`对单R直接return，
因此M53单R并不会自动套用新多R向量row选择；新master实际kernel与获胜IR已核对，见后面的M53段。

I20b的优化TTIR:54/:65保留Z/Y两层loop，:78/:87/:90/:95/:97/:99/:102保留7条load，
:104-111为FP32 add/sub/mul，:113 truncFP16、:114线性store。
它的JSON确认compile_mode=simt_only、parallel_mode=simt、is_pure_simt=true、num_warps32。
没有ttadapter/ISA，不能确认SIMT访存究竟计入哪条硬件pipe；PMU MTE近0只作为原始字段现象。
mean/rstd地址y//1024重复，是否在物理scalar/broadcast层复用未知，不能把512个lane写成512次GM读。

## 完整perf6的75项结果与两个粗Max/Min标记

正式perf6 source仍aae6b075，75/75采样对、75条CSV，42 PASS/33 PERFORMANCE_FAIL。
性能FAIL是标准5%阈值断言，均保留有效时间；四个fullgraph全PASS，本次没有编译/运行/采样错误。
CSV按标准格式保留3位小数，前面的细分时间采用op_statistic Total/10，舍入差不作性能变化解释。
完整75项的绝对增量前列为qcv+1453.052us、DJW6505+609.492us、v316fr双LN+474.161us、
v306双LN+372.393us、Welford286+360.819us、v316fr双LN5184×1+211.910us。
master c8e136正在同6卡串行运行，当前只能分析perf对各自eager。

Max/Min≥10的粗标记保留在summary，不自动剔除数据或改变均值；
该统计按OP Type聚合，必须按kernel Name+Input Shapes+dtype+Block Num细分后判断含义。
完整分组数据见perf6-duration-groups.json（含每次原始Duration）。

| profile/组 | Count | Min us | Max us | Max/Min | 解释 |
| --- | ---: | ---: | ---: | ---: | --- |
| v306三LN：61×64×8192 | 10 | 128.109 | 2429.835 | 18.967 | 同shape有长尾 |
| v306三LN：61×300×8192 | 10 | 573.644 | 6183.283 | 10.779 | 同shape有长尾 |
| v306三LN：61×56×8192 | 10 | 85.651 | 5663.489 | 66.123 | 同shape有长尾 |
| DJW6505 Add：8192;753664 | 30 | 6.038 | 8.369 | 1.386 | 三分支共用形状类型，组内无极端长尾 |
| DJW6505 Add：48234496;753664 | 10 | 163.407 | 167.155 | 1.023 | 大张量Add固有成本 |
| DJW6505 Add：226099200;753664 | 10 | 674.909 | 682.444 | 1.011 | 大张量Add固有成本 |
| DJW6505 Add：42205184;753664 | 10 | 128.370 | 132.153 | 1.029 | 大张量Add固有成本 |
| DJW6505 Add：6505;598460 | 10 | 7.433 | 8.538 | 1.149 | 另一形状 |
| DJW6505 Add：598460;598460 | 10 | 3.680 | 4.560 | 1.239 | 另一形状 |

v306三个LN虽然shape不同，但各组仍存在10倍以上长尾，需要同卡复测确认稳定均值。
DJW Add总Count80的粗Max/Min=185.447完全由上述六种shape组的尺度差异构成，
各组仅1.011–1.386，不能称其随机停顿、采样异常或真实同shape长尾。
DJW保留粗flag与原始时间，因其真实+609us性能差距复测；不利用flag把差距自动排除。

### DJW6505：大Add+LN分支占compiled的82.72%

标准forward为test_welford_norm_ori.py:1660-1686，三个独立Add+LN分支和一个tanh混合分支，
bmm/mm均为传入tensor，不能把kernel名或变量名中的mm/bmm当成本轮执行MatMul。
实际三个LN输入分别为(92,64,8192)、(92,300,8192)、(92,56,8192)，第四分支是(92,6505)。
generated M59 wrapper:510/:525/:540/:553顺序launch四个kernel，分别返回四个独立结果。

| compiled kernel | us | 占总compiled | DSL工作 |
| --- | ---: | ---: | --- |
| red_add_native_layer_norm_unsqueez_0 | 231.2568 | 9.25% | 两个Add+LN，Xsub64/Rsub64，每pass128轮 |
| red_add_native_layer_norm_unsqueez_1 | 2068.0622 | 82.72% | 两个Add+LN，固定Xsub300/Rsub32，每pass256轮 |
| red_add_native_layer_norm_unsqueez_2 | 191.6500 | 7.67% | 两个Add+LN，Xsub56/Rsub128，每pass64轮 |
| poi_add_div_mul_tanh_3 | 9.1465 | 0.37% | 两tanh与Add/乘除融合，无归约 |

总compiled2500.1155us、eager1890.6237us，增量609.4918us。
eager OP Type贡献为Add1007.3764us、LN834.0341us，其余Muls/Cast/Tanh/Mul共49.2132us。
其中大shape Add677.8616us、对应(92,300,8192) LN629.8012us，另有小broadcast Add，
与compiled大分支2068.0622us相比已显示主要成本集中在该Add+LN分支；
不能把全部差值归Welford统计公式，也不能把9.1465us的小pointwise分支当主瓶颈。

M59:219明确X1BLOCK_SUB=300且函数:217没有Xsub参数；best_config中的Xsub304为配置字段，
不能替换实际固定300的DSL维度。该best为YBLOCK2/Ysub1/Rsub32/multibuffer=False，grid46。
M59:234与:254各遍历R256轮，:237-239读取三个input、:257-261再读并重算Add/affine，
:277 store输出；补取的获胜IR确认两个pass的读取与Add并未被CSE消除，证据如下。
三input重复与256轮是DSL及优化IR事实，与no_loop锁定300个outer lane后的row/R取舍相符。
可优先核通用outer轴/row策略和合法候选覆盖，待最新master同case的tile与获胜IR再定分支差异。

### DJW6505获胜IR：两遍Add仍存在，rsqrt和scalar count已经优化

DJW的大分支获胜cache为JXV3XSMKPB2VBNDIG5XEZBYGEZBB5O2ORDR5PVUGPERDPG3O25GA，
记为I59，位置仍为P/triton_cache/<hash>/，stem为triton_red_fused_add_native_layer_norm_unsqueez_1。
selection为`<task>/evidence/winning-ir-perf6-djw6505-selection.json`，5个文本文件的SHA256全部核验一致。
该补充是同一次正式perf6测量的获胜配置，不能和早期卡1/2生成物混用。

I59.ttir:40-41保留300个outer lane与32个R lane，:72及:142各保留256轮R loop。
第一遍:80/:83/:87读取三个FP16 input，:89/:91以FP32完成两个Add后进入Welford update；
第二遍:150/:153/:157再次读取同三个input，:165/:167再次计算Add，
:160/:163额外读取gamma/beta，:168-173归一化与仿射，:175-176转FP16并store。
这说明重复读取和重算Add是优化TTIR仍保留的语义，不能只依据DSL声称它会被后端全部消除。

I59.ttadapter:36/:132同样保留256轮，:55/:60/:72与:151/:156/:168对应两个pass的三input copy；
:40/:136的原大input是stride[1,8192,1]、tile[1,300,32]，
即每行连续32个FP16（64B）、相邻行间隔8192个FP16；每tile处理300行。
它表达输入到局部buffer的布局变换，不能把IR的memref.alloc直接当物理UB占用或native spill次数。
JSON的shared=1/required_ub_bits=0仍是占位metadata，不提供实际UB资源使用。

I59.ttir:72的loop state只有mean、M2与scalar int32 count；:94-96先scalar reciprocal再broadcast。
:138-141已在第二个R loop之前计算variance/rsqrt，adapter:126-132亦确认hoist。
因此不再提出“删除per-lane weight”“hoist rsqrt”或“scalar reciprocal”作为本kernel的新优化。
first-sample select仍存在TTIR:102-107及adapter:89-100；c8e带outer mask的singleR不走省select分支。

固定300个outer lane不是Rsub32必然最优的证明：`<task>/perf-welford-dev/torch_npu/_inductor/runtime/tile_generator.py:132`将input_ptr_num上限设为3，
:134-135按配置UB与FP32估算约21845元素，即不能按5个pointer误算为约13107。
300×64=19200尚未超过该上限，仅凭这个条件不能宣称Rsub64被过滤；
是否已生成、编译和测过该配置须查autotune记录，不能重复建议已测失败的候选。
更小outer tile与更大R tile需要解除当前no_loop锁定，目标是减少递推轮数并改善行内读取，
但仍须同时检查合法配置、实际pipe/duration与准确性，不预设减少loop一定获益。

DJW主分支的PMU原始均值还显示，不应把其慢点直接称为纯访存问题：

| DJW (92,300,8192)相关task | Duration us | Vec us | Scalar us | MTE2 us | MTE3 us |
| --- | ---: | ---: | ---: | ---: | ---: |
| eager大Add | 677.8616 | 326.0451 | 244.8224 | 669.5811 | 238.4262 |
| eager对应LN | 629.8012 | 436.1472 | 71.0555 | 600.1130 | 550.7659 |
| compiled融合Add+LN | 2068.0622 | 1117.9622 | 226.3560 | 847.8378 | 491.5572 |

eager表中还不含该分支的小broadcast Add；这些pipe可重叠，不能求和为Duration或作为独占比例。
融合kernel的Vec与Duration较大，而MTE2/MTE3相对eager两task的总原始指标并非同向增加，
需联合检查256轮update、重复FP32 Add、布局copy与后端调度，不能把所有609us gap归到HBM。
compiled该kernel Max/Min仅1.009，eager大Add与LN组内也稳定，粗Add flag并不排除这项真实差距。

## freshmaster c8e卡6固定10项：先核实际路径，再解释差距

2026-12-03T0522快照已包含首10个固定case采样对；当时整轮与准确性未完成，现主75已齐、固定10精度已通过。
生成前缀N为`<task>/evidence/runs/<master-run>/`，
debug后缀为torch_compile_debug/<debug-trace>/torchinductor/；
N0/N1分别为model__0_inference_0.0与model__1_inference_1.1/output_code.py。
只用这些当前c8e生成物比较结构；旧卡2的master DSL不作为当前版本证据。

LN的best为YBLOCK1/XBLOCK152/Ysub1/Xsub2/Rsub8192、multibuffer=False、1warp/2stages，grid56；
LNlarge为XBLOCK192，其余相同，grid44。两者均每tile处理2行完整R8192，R loop只有1轮。
对应perf6 LN/LNlarge为Rsub4096、multibuffer=True，R两轮，grid56/54。
N0:88/:91按Y/X tile循环，N0每program最多76个2行tile，N1最多96个；
N0/N1:103/:118虽写统计/输出两个R loop，但fullR只有1轮；获胜IR已确认R loop和重复input语义读消除。

N0/N1:100-114仍初始化mean/M2/tensor weight，更新后使用首样本where与mask select；
源码c8e `<task>/master-pr50830/torch_npu/_inductor/codegen/triton.py:4746-4751`对带outer mask的singleR不启用scalar/full_tiles分支。
所以不能因新PR包含满tilescalar优化就声称这个LN测到了它；
也不能按未优化DSL的tensor weight与rsqrt位置计机器开销，fullR下实际发生DCE/CSE，细节如下。
当前LN compiled386.3491us/eager374.2695us，perf LN386.4533us/eager374.0788us，
只能看到该case两版时间接近；两版完整75现已齐，固定10精度已通过，整体仍受集成准确性与复测约束。

首5项的GN已经确认master分成统计与归一化/仿射两核，耗时5.8787+8.2619=14.1406us，
其自身eager7.0695us；perf同shape为融合单核7.0659us，其eager7.4128us。
该结构差异与最新master仍无perf GN专用decomposition一致，准确DSL/PMU由首5分析补充；
此处两kernel duration可按顺序launch求总时间，不能把重叠的pipe字段也相加。

### master LN获胜IR：R循环/首次update已消除，row weight reduce仍存在

获胜IR记为J0=2UCWI5BTZU2XFLC57QVOBTYPX6X7YUQYJ4XCBOMZMEIFT3HLAWBA，
J1=T2LGTKYCKITE2KRVC6CWLDPFN6LCX7LBF4HKWSICXLLDW6JUTHUA，位置为N/triton_cache/<hash>/。
stem均为triton_red_fused_native_layer_norm_0；selection= `<task>/evidence/winning-ir-master6-ln-selection.json`，
两份5文件共10个SHA256全部核验。J0/J1以下TTIR和adapter机制与行号相同，仅shape/stride常量不同。

TTIR:51/:57只有Y/X outer loop，无R loop及iter_args；原Welford首次update及count==0的初始化where已折叠。
:70只load一次主input，:104输出直接复用这个%tmp0_33；:101/:102的affine load仍在X loop内部。
adapter:65只copy一次主input，:109输出复用%40；:101/:105的gamma/beta copy亦仍在X loop内。
这是本IR层的input CSE和R/update DCE；native可能spill/reload未知，不能直接写“HBM只读一次”。

weight/select没有全部DCE：TTIR:71是mean的outer mask select，:72为1×2×1 row weight的0/1 select，
:73 broadcast成1×2×8192；:75/:80/:94分别reduce加权sum、total_weight和centered M2。
:85-87是total_weight==0的安全mean select，不是已折叠的first-sample初始化select。
adapter:69-72有row weight slice/insert/broadcast，:74/:79/:92仍三个linalg.reduce，:84-86为zero-count select。
因此实际剩余状态比DSL小，仍保留weight的广播/规约与outer mask，不能写成完全无weight。

perf I0的R4096获胜IR保留两次R迭代和统计/输出两个pass，以scalar count和known_count8192求centered统计，
没有上述total_weight reduce；master J0 R8192则直接centered全R统计并复用主input。
两版采用不同multibuffer和工作tile，尽管master减少R递推与语义input读取，整体LN时间仍几乎相同。

| LN compiled配置 | Duration us | Vec us | Scalar us | MTE2 us | MTE3 us | grid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| master R8192/MBFalse | 386.3491 | 144.9549 | 21.3035 | 256.2292 | 78.7189 | 56 |
| perf R4096/MBTrue | 386.4533 | 202.4638 | 49.5214 | 241.5352 | 66.2421 | 56 |
| master LNlarge R8192/MBFalse | 393.2618 | 181.3817 | 26.1226 | 231.3002 | 53.5777 | 44 |
| perf LNlarge R4096/MBTrue | 389.5872 | 200.2813 | 49.2056 | 248.3222 | 69.9141 | 54 |

管线重叠，Vec/Scalar减少并不按同样数值换成Duration减少，不能求和或据此推物理带宽。
可核对的剩余算术候选是fullR/whole-row outer mask能否使用静态count，省row weight broadcast/reduce，
同时保持无效row统计与最终store mask；这是当前IR真实保留的工作，需要通用proof和准确性验证。
R loop DCE、first-update DCE、input CSE及每row一次rsqrt已经完成，不再列作待做优化。
仅调整Rsub/MB需固定共同配置才能分离其影响，不用两版不同winner直接声称某个算法收益。

### 固定full与tail：同卡数据限制源码解释

full实际R8192，master N8:83/:87使用Rsub1024，共8轮递推；:98调用新centered helper，
wrapper:133一次launch、grid1。perf为两个R4096 partial programs加单program combine，共2次launch。
master单核3.2063us/eager2.9375us，perf两核3.2288us/eager2.9132us，compiled整体仅差0.0225us。
所以避免combine kernel并未兑现其1.3591us全部收益；单核自身工作与并行分配同时变化，
不能把第二launch的整个Duration当作可直接回收的优化空间。它的绝对差距很小，优先级低于多LN/qcv。

tail两版best恰好相同：Y1/X152/Ysub1/Xsub7/Rsub1024、MBTrue、1warp/2stages、grid54。
它们是原case各自默认autotune选出的相同winner；本次未做手工固定共同配置或outer-flatten优化实验。
每pass8轮R；X152/Xsub7产生22轮，每program tile有两行超出本program边界，需要保留mask。
master N9:100-114仍逐laneweight、首有效样本与mask-select，最终helper:138-144为centered merge；
perf M9用静态lane counts 8/7与known_count8191。新master获胜IR已确认保留逐laneweight等结构，见下。

| tail task | Duration us | Vec us | Scalar us | MTE2 us | MTE3 us |
| --- | ---: | ---: | ---: | ---: | ---: |
| master compiled | 499.7289 | 307.6995 | 63.5428 | 292.4026 | 132.2975 |
| perf compiled | 465.3963 | 219.5695 | 66.8269 | 302.1865 | 144.6790 |
| master eager | 374.7277 | 104.8500 | 62.6978 | 365.7034 | 266.6010 |
| perf eager | 375.3753 | 105.1195 | 62.6110 | 365.6679 | 263.9708 |

共同tile下master多34.3326us且Vec指标更大，这是当前同卡局部差异；新c8e标准tail精度已复核通过。
master获胜IR已确认weight update/reduce与vector div存在，是可继续验证的优化工作；
不能删mask、改大均值输入或直接以旧61c FAIL排除当前结果，也不能把Vec差值当独占Duration。

### master tail获胜IR：逐laneweight/div与额外规约没有DCE

记J9=K54W4XSAHH4FOBWSV2AFYJXSCK3LDMUDMGXDWUOIB4GFLC4PYXUQ，位置N/triton_cache/<hash>/，
stem仍triton_red_fused_native_layer_norm_0；`<task>/evidence/winning-ir-master6-tail-selection.json`的5个SHA全部核验。
J9.ttir:73统计8轮iter_args明确携带mean/M2/weight三个1×7×1024 FP32 tensor；
:87逐laneweight+1，:88为tensor div，:93-95按旧weight==0做首次样本select，
:96-98再按R/outer mask select，:99 yield三个tensor state，没有scalar count替换。
adapter:46同样三个tensor iter_args，:88-103仍vectorweight/div/first-select及mask slice/insert。
这证明本IR层存在这些工作，不代表native真的为全部tensor各分配独立物理UB。

J9.ttir:102/:107/:121有三个reduce，其中:107是total_weight；:112-114做zero-count安全select，
:115-121按mean-new_mean差值平方求centered M2。adapter:106/:111/:124对应三规约，
:120-124亦为centered delta²合并。该获胜IR已包含新head数值修复，不能当成旧raw-moment路径。
TTIR:134的rsqrt在输出R loop:136之前，adapter:136也先算rsqrt再进入:139的输出8轮。
TTIR:85/:148与adapter:85/:178保留两pass主input load/copy，没有LN fullR的输入CSE。

perf I9在相同winner下只有mean/M2/scalar int32 count，最后静态lane weights前1023个8、末个7，
并以known_count8191求centered mean/M2；保留必要R/outer mask和首次select，但没有carried weight和weight reduce。
因此master的候选是通用静态R采样计数proof，分离有效lane count与outer row mask，
减少逐laneweight维护与div/total_weight规约，保持最后一lane仅7个样本和无效row语义。
这类结构perf已经实现，不能再列作perf尚待做的优化；freshmaster可评估迁移/统一，需同输入精度和性能验证。
rsqrt hoist已完成，mask不能删除；本次没有运行该优化kernel，34项新head准确性仍待。

## freshmaster首20项：E1已实测命中unified向量row路径

2026-12-03T0538快照已有master首20对性能采样；M15-M19的5个E1均性能PASS。
bs24 compiled90.9480us比自身eager90.1421us略慢，但符合5%阈值；不能把五项PASS都称为比eager快。
以下描述首20快照的同card6局部对照；完整master75现已完成，新head集成准确性仍待。
源码与generated code仍按当前c8e；N15-N19指N/debug前缀下model__15到model__19/output_code.py。

| E1 batch | master eager us | master compiled us | perf eager us | perf compiled us | perf-master us |
| --- | ---: | ---: | ---: | ---: | ---: |
| 381 | 1885.0831 | 1478.2700 | 1887.9101 | 1612.3172 | 134.0472 |
| 24 | 90.1421 | 90.9480 | 89.5737 | 95.8785 | 4.9305 |
| 48 | 238.5706 | 172.3851 | 240.9391 | 217.0226 | 44.6375 |
| 96 | 478.2029 | 419.9529 | 479.0061 | 474.0363 | 54.0834 |
| 190 | 948.3122 | 833.3243 | 949.7013 | 918.4485 | 85.1242 |

N15:54/:59-64输入为FP16 (381,80,8192)，view成(381,1024,80,8)后permute为(381,80,1024,8)，
逻辑R=(1024,8)，clone/view/LN被融合为一个kernel；两版eager都有TensorMove与LN。
M15-M19的master metadata:96均vectorized_welford_axis=1、numof_reduction_axis=2、dual_reduction=True，
axis_names=[y0,x1,r3,r4]、tiling_axis=[1,2,3]、no_loop_axis=[]、npu_kernel_type=simd。
perf对应metadata只tiling=[2,3]，无vectorized_welford_axis，npu_kernel_type=simt_template。
这是新head的普通IndexAnalysis/unpacked Welford路径实证，不借用旧canonical元数据。

| batch | master YBLOCK/XBLOCK | master Xsub/R3sub/R4sub | master grid | perf YBLOCK/XBLOCK | perf grid |
| --- | --- | --- | ---: | --- | ---: |
| 381 | 7/无XBLOCK | 16/64/8 | 55 | 7/无XBLOCK | 55 |
| 24 | 1/40 | 8/128/8 | 48 | 6/6 | 56 |
| 48 | 1/80 | 16/64/8 | 48 | 24/3 | 54 |
| 96 | 2/无XBLOCK | 16/64/8 | 48 | 2/无XBLOCK | 48 |
| 190 | 4/无XBLOCK | 16/64/8 | 48 | 4/无XBLOCK | 48 |

master全部mode=simd、MBTrue、1warp/2stages；perf全部simd_simt_template、1warp/2stages，
MB按batch381/24/48/96/190为False/True/False/True/False，Rsub总为1024×8完整R。
master batch381/48/96/190每pass16轮R3，batch24为8轮；perf每row统计/输出R loop语义只有1轮。
grid是launch program数；不能当作实际设备核心占用。batch381/96/190两版grid相同，不能解释为grid增加。

N15:108/110按scalar batch遍历并以Xsub16向量处理相邻channel；:127输入address为
r4+8*x1+640*r3+655360*y0，输出:194为r4+8*r3+8192*x1+655360*y0。
N16/17的split X program按对齐后的XBLOCK边界遍历Xsub8/16，仍使用同一物理输入与逻辑输出索引。
对同一个r3，master处理8/16个相邻channel×8个FP16，即连续64/128元素；perf逐scalar channel仅8元素。
master tile为16×64×8=8192元素（bs24为8×128×8同样8192），perf为1×1024×8也8192元素。
差异是row/R的分配和布局，不是简单缩小总tile。真实copy layout、DMA事务和input reuse须获胜IR。

N15:117-147命中满tile scalar float count递推，无首样本select；:156-159 flatten相邻R维后centered sum/M2，
写静态总8192。N15:178-194在同一golden basis读取、affine并store，表明两pass布局一致。
这是之前singleR LN未触发的full_tiles优化在多R E1中实际触发，不能转记给singleR case。
但DSL中的第二input load、rsqrt位置与scalar div不直接等于机器工作，获胜IR才能核DCE/CSE/hoist。

PMU的bs381 master Vec890.7244/MTE2 1410.6498us，反而高于perf Vec717.6355/MTE2 1204.9653us，
但master总Duration更短。pipe可重叠且配置/mode不同，不能据单字段声称master更少访存或算术工作。
当前只证明同case总时间改善与向量row/R策略同时出现；要给因果量化仍需隔离配置/策略实验。
当前未做fixed common-config或outer-flatten实验；获胜IR已回收，真实copy布局与剩余算术工作见下。

### E1两版获胜IR：master向量row仍两pass，perf完整R复用输入

`<task>/evidence/winning-ir-e1-both6-selection.json`的10个文本SHA全部核验；stem均为
triton_red_fused_clone_native_layer_norm_permut_0。记JE1为N/triton_cache下
QQ24R76DSMOL4OQWCWEVWR3UWSPUW77XOQ3MJBLORUKU652VVQIA，IE1为perf run/triton_cache下
3MNCPTWXZ2P5OQ3JUFCRI6FPEHVSB2ADR5Z7QQZY73ULI3Z5BX3Q，分别对应bs381/190共用的获胜kernel。

JE1.ttir:60/:65保留scalar Y/X循环，:72统计循环16轮，iter_args为mean/M2两个16×64×8 FP32 tensor
和scalar float count。:81读取FP16主input，:82转FP32，:83更新scalar count，
但:85先把count splat到完整tensor，:86仍tensor div。adapter:51/:52同样是fill后tensor div。
无逐laneweight、首样本select；:94/:108只有mean与centered M2两规约，没有total_weight规约。
TTIR:121已算rsqrt，再进入:124的16轮输出R loop；:133保留第二主input load，:139/:142读取affine。
因此rsqrt hoist、carriedweight删除已经完成；scalar reciprocal再broadcast是master E1仍可验证的候选，
不能把perf已完成的reciprocal优化再列作perf待做工作，也不能据IR直接断言native div指令数量。

JE1.adapter:42把输入解释为16×64×8、stride[8,640,1]，:44复制到默认连续tile；
:95/:97输出pass再做同样input copy。:121输出tile的stride是[8192,8,1]，:123执行store。
这证实IR有strided输入到局部compact tile的layout转换和两pass复制，并非只根据DSL猜测。
affine的:103/:108两个1×64×8 FP16 copy仍在输出R loop内。
这里的memref布局不提供native DMA事务数、物理UB占用、spill或真实HBM读取次数。

IE1.source:129/:162的统计R loops及:303/:336的输出R loops在优化后消失。
IE1.ttir:54/:57只剩scalar Y/X循环，无R循环、count state、weight/select或weight规约；
:65主input一次load，:90输出复用同一FP32值。:68/:79为mean与centered M2两规约，分母8192为常量。
IE1.adapter:28/:30显式将FP16的1024×8、stride[640,1]输入复制到compact tile，
:73输出复用该FP32 tile，:90/:92按[8,1]连续R布局写回；没有第二主input copy。
affine的TTIR:85/:87与adapter:61-68仍在scalar X loop内。
这层CSE证明语义IR复用，不排除更低层reload/spill，不能换算成native访存量减少一半。

两者tile总元素都8192，但master向量16channel×64×8、每pass16轮，perf单channel×1024×8、完整R。
master在当前同card6 E1数据更快，说明仅数R loop或主load条数不足以解释Duration；
需一并评估输入跨距转换、row/R分配、SIMD/template与multibuffer，当前没有隔离这些变量的实验。
master scalar reciprocal候选需保留centered公式并重新核同输入精度、获胜IR和性能，尚未实施。

## freshmaster首27项局部：qcv三阶段互相抵消，优先减少实际大张量工作

最新T0545快照实际created_at为2026-12-03T05:44:26UTC，已有27项call。
此节补M20热点；完整master75现已完成，34项准确性仍在跑；N20是当前master model__20/output_code.py。
qcv实际主input为FP16 (512,80,8192)，335,544,320元素；不能按tag640估算工作量。
两版都3个串行kernel，eager为2 Add+2 LN+1 Transpose，不能把整个差距只归为Welford递推。

| stage | master us | perf us | master-perf us | master Vec/MTE2 us | perf Vec/MTE2 us |
| --- | ---: | ---: | ---: | --- | --- |
| Add+LN1统计 | 1767.7227 | 1410.2217 | +357.5010 | 1754.6854/1497.8905 | 1168.9048/1384.0024 |
| LN1输出+affine | 3503.4817 | 3508.9285 | -5.4468 | 3502.1061/0.0040 | 3507.7237/0.0040 |
| 跨距LN2+affine | 3047.6800 | 3481.3103 | -433.6303 | 2028.9502/2884.5816 | 1625.9532/2537.6372 |

总master8318.8844us/eager6953.7645us，perf8400.4605us/eager6947.4086us；
master统计更慢而LN2更快，compiled净差仅81.5761us约0.97%。各stage Count10且Max/Min均小于1.04，
本窗口无采样缺失；不能把pipe差值相加或按Vec/MTE2趋势替代总Duration判断。

统计N20:88仍singleR且no_loop_axis=[1]，:93固定Xsub80；双方winner完全同tile
Y16/Ysub1/X80/R64、MBTrue、template、1warp/2stages、grid32，每row128轮R。
N20:105-107三个tensor初始化，:111-115读取x/bmm/bias并重算Add，:119-124仍weight/firstselect/mask，
:125新centered helper合并；仅:129/:135写两个(512,80,1) FP32统计buffer。
master获胜hash为EBK6WOSZXPCDR5T33AGXGH5UE5RMLCIQDBGAOBFKICB6TUL2VR6Q，优化IR已回收并核验，见下。

pointwise N20:212-218有7个输入load，:219-227重算Add、归一化与affine，:229存FP16。
双方获胜hash均PZTPIN7FHDITFDYBTG2QO3DEF3J4OUB7BDPZG2Q6F2PLOLLWP3KQ，配置SIMT_ONLY32warps、
Z16/Zsub1/Ysub512/X8、grid32；相同编译产物与相近Duration表明该stage分支变化很小。
PMU MTE2/MTE3接近零不能称无内存或纯点算术；它混合大张量读写、两个Add、LN1输出与affine。
这些Add已经融合但在统计与输出两pass重新计算；是否物化复用应比较写/再读大buffer与重算成本，尚未验证。

N20:426实际buf4 stride为[655360,8,640,1]，:229线性store x2+8*y1+655360*z0，
没有物化LN2连续R；不能因kernel名clone就称独立Transpose已消失且没有剩余重排成本。
LN2 :326/:377读取address=r4+8*x1+640*r3+655360*y0，:393连续输出R。
master :295命中vectorized_welford_axis=1、no_loop=[]、SIMD，winner
Y16/Xsub16/R3sub64/R4sub8、MBTrue、grid32；每pass16轮R，和E1向量row路径一致。
perf为scalar X完整R1024×8、MBFalse/template；获胜IR已证明完整R主input CSE与strided compact copy。
master LN2获胜hash为FYU73IPUMTPKQSEN22QDLJZSFHEJGD72NRW5MMAINWOJNDJ3LZFQ，优化IR确认见下。
后续优化应先核LN1统计状态和跨距LN2的合法row/R tiling、layout转换，
同时评估pointwise重复Add/affine与buf4布局；3.5ms pointwise并不等于3.5ms纯加法可直接回收。

### 新qcv获胜IR确认统计weight工作与LN2向量copy

`<task>/evidence/winning-ir-master6-qcv-selection.json`的10个文本SHA全部核验；记J20a/J20c为上述两个hash，
stem分别triton_red_fused_add_native_layer_norm_permute_0与triton_red_fused__unsafe_view_add_clone_native__2。
J20a.ttir:58统计128轮携带mean/M2/weight三个1×80×64 FP32 tensor；
:66/:72/:75三input load，:77-78两个Add，:80 vectorweight+1、:81 tensor div，
:86-88首次select、:89-91 outer mask-select均保留；:95/:100/:114三个规约含total_weight。
:110-114是新centered M2，旧raw-moment相减已不存在；:129统计后rsqrt仅一次。
adapter:37同三tensor loop，:56/:67/:72三input copy，:78-92weight/div/select/slice保留，
:96/:101/:114三规约，:110-114centered。不是仅DSL看起来有weight，优化IR也确有该工作。
perf I20a同tile为mean/M2/scalar int32count，scalar reciprocal先算后broadcast；
统一静态R计数与outermask proof可减少master该stage工作，需保持零有效row及精度，尚未实验。
357.5010us差与这些IR结构同时出现，但不能把其全部当weight独占成本或native UB流量。

J20c.ttir:72携带mean/M2两个16×64×8 FP32 tensor和scalar floatcount，统计16轮；
:85-86仍count splat后tensor div，没有首次select/逐laneweight；:94/:108仅两规约。
:120-121先算rsqrt再进入:124输出16轮，:81/:133两pass主input load保留。
adapter:42/:44与:95/:97各把stride[8,640,1]的16×64×8输入复制到compact tile，
:51-52仍tensor div，:86 rsqrt在:89输出loop前；:103/:108读取affine，:121/:123按[8192,8,1]输出。
这与E1获胜IR同样命中向量row路径，确认剩余scalar reciprocal候选，也排除重复建议rsqrt hoist。
perf I20c完整R优化IR仅一次主input load/copy并复用，但当前master LN2 Duration更短；
不能以载入条数推简单memory-free或已省一半HBM，也不能声称native无reload/spill。

## freshmaster M23/CVR：singleR状态与no_loop搜索边界

局部原始PMU/四字段分组/configs见pmu-master6-m23-cvr-local.json，完整生成行引用见同名.md。
16个profile均Count10、kernel_details/task_time精确一致，另有2个SQE/profile排除；没有采样缺失。
四项实际R全8192，Welford标签1024和CVR标签1536都不能当本次R。

| case | master eager/compiled us | perf eager/compiled us | master Rtile | perf Rtile | grid |
| --- | --- | --- | ---: | ---: | ---: |
| Welford286×64 | 833.5460/1299.2612 | 832.3828/1193.2013 | 64 | 128 | 48 |
| CVR61×40 | 37.4949/71.6988 | 123.5355/60.9493 | 8192 | 8192 | 45 |
| CVR54×40 | 33.4854/52.2836 | 33.8308/35.9254 | 8192 | 8192 | 54 |
| CVR92×40 | 55.1528/110.5897 | 54.8341/81.6060 | 128 | 128 | 46 |

Welford286两版Y6/Ysub1/fixedX64/MBTrue，仅Rtile64对128不同，每pass128对64轮R。
N23:81 no_loop_axis=[1]，:85-86固定Xsub64，:84签名没有可调Xsub；:104/:119两pass主input load。
master:98-112仍三个tensor state/firstselect/mask；perf为mean/M2/scalar count。
master Vec608.3106/Scalar216.4579/MTE2 1231.2822us，perf354.2757/126.3509/1152.3602us；
两项eager接近，compiled差106.0599us，但tile也不同，不能把差值全计为weight算术成本。
当前master hash为3HNPVI3QOAJ4PQ7HJEM4KGYNW5VFD42B6CZ6N5CT6SHIYUXT4EOQ，最新获胜IR见下。

CVR61/54双方no_loop=[]、split=[0,1]，N24/25:88的XBLOCK/Xsub均参数，:101有Xloop。
winner分别Y7/X8/Ysub1/Xsub2/MBTrue、Y1/X40/Ysub1/Xsub2/MBFalse，R8192整tile；
DSL首次state/input、输出input和mean reload仍需获胜IR确认DCE/CSE，不能按原DSL推机器双load。
两者没有affine输入，输出mean/rstd/normalized tensor；不要把所有CVR成本称为gamma/beta仿射。
CVR92两版N26:85 no_loop=[1]，:89-90固定Xsub40，Y2/R128/MBTrue、每pass64轮R；
相同winner下master多28.9837us，但没有获胜IR就不能断言weight全部保留或把它定为唯一根因。
三项master winner hash依次为2D5MKJ54MYAT6IDGHUOMJ5J7HAX6B7OH3U2QWSMKLQ756SR2TGNQ、
RDO4JJZHGPIZZO4RVQ3RZEHEPS3MKGBM2CBHMQJBGTUYRCJVNRAA、
LAPJ6BWNAGAFQ34KUGNPAIOPY3F4JE4M4NERDB3HCDQH37GZH3AQ，stem均triton_red_fused_native_layer_norm_0。

no_loop对Welford286/CVR92实际固定X搜索，两分支都有该限制；不能当作分支新增差异。
c8 `<task>/master-pr50830/torch_npu/_inductor/codegen/triton.py:2676-2693`把no_loop轴BLOCK_SUB写成静态整轴；
`<task>/master-pr50830/torch_npu/_inductor/runtime/tile_generator.py:155-161/:190-196`排除其候选下降，:445-446缩块和:74-76容量回退也跳过。
所以更小Xsub/row-R联合分配需要改变no_loop/split选择并再生成，不能只塞当前best_config。
R仍在搜索，不能把已有Rtile候选当新优化；具体容量规则与可达性见前文，不是实测物理UB。

CVR61 perf eager同Name/shape/dtype/Block Num10次为377.056、143.034、约107×4、约72×4us，
Max/Min5.2695虽未达粗阈值10，却与master36.977-38.192us明显不一致。
因此其perf PASS与master性能FAIL不能代表稳定分支收益，需要原case/default autotune同卡复测。
保留原均值/状态，不以粗阈值未触发排除真实漂移；其余三项eager跨窗口接近。
本段为首27局部证据，完整master75现已完成，freshhead集成精度与复测仍待。

### Welford286获胜IR：singleR逐lane状态与128R循环均真实保留

`<task>/evidence/winning-ir-master6-welford286-selection.json`的5个文本SHA全部核验；记J23为上述master hash，
stem为triton_red_fused_native_layer_norm_0。J23.ttir:50统计128轮携带三个1×64×64 FP32 tensor，
:60逐laneweight+1、:61 tensor div、:66-68首次select、:69-71 outer mask-select全部保留，
:75/:80/:94三规约含weight，:90-94新centered M2。adapter:31同样三tensor iter_args、
:51-59 vectorweight/div/首次select，:69/:74/:87三个reduce；没有uniform scalarcount DCE。

J23.ttir:107已把rsqrt提到:109的输出128轮R之前；:58/:117保留两pass主input load，
:119/:121输出R loop内gamma/beta load。adapter:35/:106主input tile为1×64×64、
stride[1,8192,1]，:48/:119复制到compact tile；:99先算rsqrt再进:102输出loop，
:123/:127仍在该loop里copy gamma/beta。本IR可证明语义两pass和剩余affine copy，
不能从memref.alloc、shared sentinel或这个层次的copy给出native UB占用与DMA事务。

perf I23.ttir统计64轮、mean/M2/scalar int32count，:71-74 scalar reciprocal后广播，
adapter:32/:106两个64轮R loop、:51/:125主input copy；rsqrt同样已hoist。
master每tile4096元素而perf8192元素，计数与Rtile同时不同；本轮106.0599us分支差不是隔离变量结果。
优化优先看通用静态count/outermask proof与no_loop固定X64的row/R搜索边界；
不能再次提rsqrt hoist，不能把已有Rtile候选当作全新方案，也不能把双pass直接称确定带宽饱和。

## freshmaster大双LN M53：原PASS受同shape基线漂移影响

T0606快照实际created_at为2026-12-03T06:05:45UTC，已包含M53；不重复统计全部58项。
M53为两个独立FP16 (4854,8,8192) input，N53:169/:180分配两个输出，
:173/:184顺序复用同一个kernel，各读不同input/gamma/beta，二者没有数据依赖。
name/tag中的64不是本次实际R。原master eager4401.4607/compiled2678.2682us判性能PASS，
perf eager1794.7403/compiled2268.9011us为性能FAIL；不能用该PASS称master更好或量化相对eager收益。

4份profile均20个真实kernel/20个task、2个SQE排除，Count/Total/task Duration完全一致，采样无缺失。
按Name/InputShapes/dtype/BlockNum分组，每profile恰一组，排除不同shape/kernel混合造成比值差异。
master eager单调用Min948.779/Max5202.161/Avg2200.73035us，Max/Min5.4830，
其中约5196/5202us是真实同shape长任务；perf892.891-901.765/Avg897.37015us，Max/Min1.00994。
两版eager forward均值相差2.45242倍，粗阈值10未触发也不能排除明显漂移；
保留原均值/状态，该case已列同card6原case/default-autotune复测。
最慢同组Task503832的Duration5202.161us，但aiv_time936.25、Vec903.048、MTE2 649.158、Wait0.221us；
最快Task503831为Duration948.779/aiv_time948.4us。20调用aiv_time均值973.981us，
范围901.76-1079.28us，未随Duration数倍增长。不能称Welford向量计算变慢或推定具体停顿根因。
compiled单调用master1322.895-1352.921/Avg1339.1341us，perf1112.535-1166.348/Avg1134.45055us。
compiled本窗口差409.3671us/forward是实测，但准确性与复测仍待，不因eager异常虚构编译错误或删值。

master winner Y88/Ysub2/fixedX8/R256、MBTrue、grid56、template、1warp/2stages；
perf Y88/Ysub8/X8/R128，其余相同。master tile4096元素、每pass32R循环、44outer tiles/program，
perf tile8192元素、每pass64R循环、11outer tiles/program；R循环较少并不意味着总循环/Duration较少。
N53:88 no_loop=[1]，:93写死Xsub8，X不在函数参数，约束实际row/R联合搜索；
:105-121三个vector state/firstselect/mask和centered helper，:111/:128两pass主input load，
:129-130 gamma/beta在output Rloop内。不能按未优化DSL断言这些工作全部机器保留。
master获胜hash KDKNVOPEROW4FSKLM2BQGGS5V63UYA22QM32WACOHVZZBVSPICEQ，
stem triton_red_fused_native_layer_norm_0，获胜IR已核验，见下；perf I53优化IR已核。
具体四字段raw分组、PMU与configs见pmu-master6-m53-local.json及同名.md，pipe不相加作Duration。

### M53获胜IR：更小tile仍保留逐laneweight，RSqrt已提到输出循环外

`<task>/evidence/winning-ir-master6-m53-20261203T062121Z-selection.json`的5个文本SHA全部核验，记J53为该hash。
J53.ttir:55保留outer Y loop，winner Y88/Ysub2使每program44轮；:64统计32轮R，
iter_args是mean/M2/weight三个2×8×256 FP32 tensor。:73读取主input，:76-77逐laneweight与tensor div，
:82-84首次select、:85-87 mask-select、:88 yield仍三个tensor；没有scalarcount替换或首次select DCE。
:91/:96/:110三个reduce包含weight，:106-110用centered差值平方合并，已包含新head数值修复。
:123先算rsqrt，再进入:125的输出32轮R；:134/:137/:140保留主input/gamma/beta读取。
不能再将rsqrt hoist当剩余候选，也不能按R循环已减半称Welford总工作减半。

J53.adapter:34同样三个tensor迭代state，:55-63仍vectorweight/div/首次select，:73/:78/:91三规约。
:38/:110输入tile2×8×256、stride[65536,8192,1]，:51/:123两passcopy到compact tile；
:103在:106输出R loop之前算rsqrt，:128/:133在该loop中copy gamma/beta。
perf I53为mean/M2/scalar int32count、scalar reciprocal先广播；tile8×8×128，adapter两pass各64R轮。
两者shape相同但row/R tile、outer轮数、状态与tile元素数都变化，无法仅用当前时间量化weight收益。

本窗口compiled每调用的Duration/Vec/Scalar/MTE2/MTE3(us)：
master1339.1341/1295.86215/372.56355/1097.5938/312.6712，
perf1134.45055/807.3324/263.81825/991.3565/246.7979。
这些字段说明当前compiled本身也有差距，与长eager Duration应分别描述；pipe可能重叠，不能相加。
可优先验证通用静态count proof、no_loop固定X8的row/R分配和已搜索配置的容量边界；
gamma/beta复用须按输出R块和合法生命周期评估。真实UB占用、native DMA数或spill均没有本IR证据。
当前仍保留raw PASS/均值并待同卡原case/default-autotune复测及新head准确性，不能宣称master已优于eager。

## 完整75项中的DJW6505：主要差距在Add+LN大分支，非小tanh

两版主性能完整汇总在`<task>/analysis/summary.json`和`<task>/analysis/comparison.csv`，75个cross pairs均无采样问题。
DJW6505的eager master1895.9442/perf1890.6237us接近；compiled master3833.7649/perf2500.1155us。
master对自身eager多1937.8207us，perf多609.4918us；准确性和同卡定向复测仍待。
M59实际3个独立Add+LN分支分别(92,64,8192)、(92,300,8192)、(92,56,8192)，另有(92,6505)小tanh分支。
四个kernel独立顺序执行，没有这三条LN之间的数据依赖；bmm/mm为输入，实际没有MatMul kernel。

| stage | master us | perf us | master-perf us |
| --- | ---: | ---: | ---: |
| Add+LN X64 | 282.7075 | 231.2568 | +51.4507 |
| Add+LN X300 | 3292.9045 | 2068.0622 | +1224.8423 |
| Add+LN X56 | 249.8131 | 191.6500 | +58.1631 |
| 小tanh/pointwise | 8.3399 | 9.1465 | -0.8066 |

约91.84%的compiled分支差在X300 kernel；小tanh不是主要绝对成本。
该kernel单调用master Duration3292.9045/Vec2979.8292/Scalar472.9505/MTE2 1409.9265/MTE3 714.2610us，
perf2068.0622/1117.9622/226.3560/847.8378/491.5572us；PMU可重叠，不按字段相加给算术/访存成本分摊。
两版各stage Max/Min均低于1.08，本窗口有效；eager Add粗Max/Min190/185来自6种shape，
master同Name/shape/dtype/Block Num各组仅1.00961-1.31093，不是同shape随机长停顿。
保留粗flag和原均值，不能把Add聚合ratio当采样失败，也不能据字段直接推HBM带宽、频率或UB spills。

N59:215 no_loop=[1]，:220固定Xsub300，best_config存档Xsub304不能改变DSL的300。
master winner Y2/Ysub1/R16、MBTrue、grid46，每pass512R轮；perfY2/Ysub1/R32、MBFalse、grid46，256轮。
仅Rtile/MB及统计状态就有变化，不能把两个kernel的时间差当共同固定配置的计数优化收益。
master X300获胜hash WVHMFO7RV2TTEPM6CGLMKVCKN3WL6DTKBRXRCPNUSTGQXVQ6KQTQ，
stem triton_red_fused_add_native_layer_norm_unsqueez_1；
`<task>/evidence/winning-ir-master6-djw6505-20261203T062655Z-selection.json`的5个文本SHA全部核验。

记J59为该master hash。J59.ttir:65统计512R轮携带mean/M2/weight三个1×300×16 FP32 tensor，
:73/:76/:80分别load主input、bias和每Y广播input；:82/:84做Add，
:86-87 vectorweight+1/tensor div、:92-94首次select、:95-97 mask-select均没有DCE。
:101/:106/:120三个reduce含weight，:116-120为新centered M2，已修复旧raw-moment合并。
:136先算rsqrt再进:138输出512R轮；:146/:149/:153重新读取同3input，:161/:163再次Add，
:156/:159 gamma/beta load亦在输出R loop内。两pass重算Add是真实优化IR，rsqrt hoist则已完成。

J59.adapter:36同三个tensor state/512轮R，:55/:60/:72统计3copy，:75/:78 Add，
:80-95 vectorweight/div/首次select/slice保留；:98/:103/:116三个reduce，含centered合并。
:128先rsqrt，再入:131的输出512轮；:150/:155/:167重新copy3input，:180/:183重新Add，
:172/:177 copy affine。主input1×300×16、stride[1,8192,1]，再copy到compact tile。
perf I59为256R轮、mean/M2/scalar int32count/scalar reciprocal，仍两passload/Add，rsqrt同样已hoist。
这些是优化IR的实际工作，无法据memref.alloc或metadata sentinel推真实物理UB/spill，
也不能猜R32/R64配置因UB被过滤；已有候选是否测过/不可达需具体搜索日志和规则。

优先验证singleR通用count/outer mask proof、当前no_loop固定X300的row/R分配和两passAdd/affine数据路径。
减少Add重算要比较物化后写/再读大FP32/FP16 tensor成本，不能把重算的全部Vec当可直接回收时间。
本次没有共同fixed-config、outer flatten或修改kernel优化实验；这些仍是未来隔离验证候选。
