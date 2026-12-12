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

# 2026-12-03 11:55锁定 master + PR50830 与 perf/welford-dev 源码对照

2026-12-03 GitCode API确认PR在11:42:58+08更新，head从e1423ecd前进到3b9d2c4。
这是unified codegen实质变更，涉及centered合并、普通indexing与tiling；旧head分析不能代替新版本。
父任务按2026-12-03 11:55+08锁定的master重新建立无冲突合并，本报告逐项读取fresh merge复核行号。
源码版本指该时间的锁定refs，不声称报告完成时远端分支仍没有前进。
用户已授权卡6，正式性能为卡6两版串行75项，各用自身eager；此前卡1/2所有性能均仅诊断。
两版正式75项已完整，master34性能PASS/41性能FAIL，perf42PASS/33性能FAIL；75对有效且无编译/执行/采样错误。
4个fullgraph case均编译成功；perf全部性能PASS，master2PASS/2性能FAIL，性能失败不是编译失败。
旧61c tail精度FAIL仅为中间快照，新head34项准确性及12项同卡默认autotune复测仍待；raw时间/状态保留。
最新准确性partial：master固定10项含大均值tail已PASS；两个FP16集成case已FAIL，完整34项与perf同输入对照待完成。

| 对象 | 精确版本 |
| --- | --- |
| 最新Ascend/pytorch master | 86b017ed2826dcff24c1ddfec855fa9f9d8b41ce |
| GitCode PR50830最新head | 3b9d2c4effa4f054dfaa17bdd8f0c7a1485d6812 |
| 最新master fresh merge PR测试提交 | c8e136c96e2de5c7ce798f6fd169178552d9040e |
| fresh merge tree | 60d6271b5cae9d637c3d70cc7e6d47bc027e0b19 |
| perf/welford-dev | aae6b0753df1070c5d5ec432ca533ba3322bfbab |
| 已被替代的PR head | e1423ecd034a55d1f26a0db6274f7ae79ab9738a |
| 中间master+旧PR合并 | 61c7518ca7cd9f5b9424b2d5b53fa8528ec769f8 |

以下M=本目录`<task>/master-pr50830/torch_npu/_inductor`当前c8e136，P=`<task>/perf-welford-dev/torch_npu/_inductor`当前aae6b075。
PR head前进修改9文件，+242/-453；fresh merge相对最新master修改8文件，+671/-98。
旧记录保留在source-analysis-intermediate-e142.md和kernel-analysis-intermediate-e142.md；
其中旧源码行号需用旧commit:path核对，不能直接指向当前工作树。
两个完整分支仍有master基线差异；集成图中matmul、copy和融合耗时不能全归到Welford公式。

## 1. 新head已改变旧tail相关的合并公式

`<task>/master-pr50830/torch_npu/_inductor/runtime/triton_helpers.py:131-144`仍分成三个单操作数规约，:138-141先求weighted mean与total_weight，
:142-143改为delta=mean-new_mean、reduce(m2+weight*delta*delta)。
旧sum_x2-total_weight*new_mean*new_mean已删除。
这是实质数学变更，去掉大均值、小方差下两个大数相减的表达；
不能仅凭源码把新head标精度PASS，需相同输入、tol和CPU FP64 reference复核。

`<task>/master-pr50830/torch_npu/_inductor/codegen/triton.py:4185-4205`仅在optimize_mask开启、非persistent、静态正R轴为tiling且非split时，
构造每个R轴整除BLOCK_SUB的constexpr条件。
:4741-4754还限制实际启用范围：有outer mask时只接受无permute的连续/unpacked多R轴Welford；
singleR LN/独立多LN/DJW即使整除Rtile，仍不走这个full_tiles分支。freshmaster6的LN DSL已确认。
:4318-4342满tile用scalar float weight=0/+1和inline Welford更新，省逐lane count与首样本where；
:4403-4413通过centered差值平方合并并写静态总count。
非整除/不能证明full tile时，:4346-4369仍逐lane维护weight，
按weight==0初始化首个有效样本，mask-select保持无效lane原状态，:4416-4429用新centered helper。
不能用全局loop count代替不等长tail lane的count。

`<task>/perf-welford-dev/torch_npu/_inductor/runtime/triton_helpers.py:150`支持known_count省weight规约，`<task>/master-pr50830/torch_npu/_inductor/runtime/triton_helpers.py:140`仍规约weight；
`<task>/perf-welford-dev/torch_npu/_inductor/codegen/triton.py:4255-4365`会分析单轴tail静态lane count并更积极省状态。
`<task>/perf-welford-dev/torch_npu/_inductor/runtime/triton_helpers.py:131`先算scalar reciprocal再广播，M满tile目前写mean_delta/scalar_weight。
这些仍是源码差异；低层是否产生vector div、是否折叠count=1或消除weight，要看IR。
master E1获胜TTIR:85-86及adapter:51-52已确认scalar count先广播后tensor div，
因此scalar reciprocal再广播是master真实剩余候选；E1 rsqrt已hoist，不能重复列为尚待优化。
freshmaster6 LN获胜IR已确认R8192时首次update和R loop折叠、主input CSE，
但仍保留outer row weight broadcast/total_weight reduce和zero-count select；完整证据见kernel-analysis.md。
freshmaster6 tail与perf默认autotune恰好同winner，获胜IR仍三tensor carried state、vector div及weight reduce，
perf获胜IR为scalar count/静态8或7 lane weight/known8191。master的稳定centered合并已在IR确认；
可评估统一静态计数proof，不能把perf已做的状态优化列作其待做工作，也不能删R/outer mask。

标准tail输入test_welford_norm_ori.py:494为10000.0+FP32标准正态扰动，shape(2,4096,8191)。
中间61c在seed0/物理1失败：62,924,523/67,100,672不匹配、23,450,833非有限，
双方有限元素对max_abs=1676.8354135751724；不能转记c8e136。
perf旧固定10项通过，tail相对eager max_abs约8.26e-4、CPU FP64约6.21e-4。
CPU reference先.detach().cpu()再.double()；新head标准固定tail已通过，完整集成精度尚待，失败输出不能计有效优化。

## 2. 旧canonical模块改为普通indexing上的向量row tile

新head删除旧PR的`<task>/old-pr/torch_npu/_inductor/codegen/looped_welford.py`、capture_reduction_indexing和_canonicalize_looped_welford_indexing，
metadata不再包含looped_welford_axes。
`<task>/master-pr50830/torch_npu/_inductor/codegen/triton.py:1591-1611`使用普通SplitTiling/IndexAnalysis；
非persistent先选择向量outer轴，再普通no-loop判定，persistent仍在后面选择。

`<task>/master-pr50830/torch_npu/_inductor/codegen/triton.py:1613-1647`对非persistent要求A5、纯Welford、多R轴、静态正outer/R长度；
mixed reduction或动态outer保持原policy，不再使用旧canonical的专用FP32/layout资格检查。
:1651选择SIMD，:1653-1665选最接近R的非no-loop outer轴，例如E1的x1。
:1670-1686把它加入tiling并重选golden_var_list，R slots置于公共轴顺序前部，
两个pass共用同一golden basis，物理load/store重排通过普通IndexAnalysis完成。
这与旧模块分别按物理load/逻辑store顺序并绕过IndexAnalysis不同。

`<task>/master-pr50830/torch_npu/_inductor/codegen/triton.py:4085-4105`、:4375-4425的unpacked布局保留各R维度和向量outer，
逐R维centered合并，或把相邻R维flatten后sum。
`<task>/master-pr50830/torch_npu/_inductor/codegen/split_tiling.py:301`排除axis.is_vectorized_split，防止普通no-loop估算吞并向量row轴；
不表示所有Welford都关闭no-loop优化。
新生成物须核vectorized_welford_axis、axis、split/tiling、kernel type与真实load/store layout；
不能用缺少looped_welford_axes判定未命中新优化。
当前master6的5个E1已实测命中vectorized_welford_axis=1、numR=2、SIMD、tiling=[1,2,3]；
Xsub8/16与R3sub128/64、R4sub8组成unpacked row/R tile，替代perf逐scalar channel的完整Rtile。
两版同card6 compiled均值E1分别1478.2700/1612.3172us，master更快134.0472us，
但tile/mode/multibuffer同时变化，未做隔离算法实验，源差异不能全部算成某一个策略的因果收益。

fresh merge相对裸3b9仍保留最新master的get_axis_dtype：
`<task>/master-pr50830/torch_npu/_inductor/codegen/triton.py:1968-2015`汇集相关node dtype，取最大非8字节dtype，默认FP32。
该处导致后续行号相对裸PR偏移，本报告按c8e136核对。

## 3. 新heuristics回普通TileGenerator，整除候选为优先项

旧_looped_welford_configs及dispatch已删除。
`<task>/master-pr50830/torch_npu/_inductor/runtime/triton_heuristics.py:4049`起保留legacy TileGenerator/FastA搜索；
:4122-4136把向量program BLOCK向上对齐到BLOCK_SUB整数倍，program与row tile共用边界。
:4140-4150优先rows∈{1,2,4,8,16}、Rtile128..4096、rows*Rtile<=16384且各R轴整除tile。
关键configs=bounded or configs：没有bounded候选时保留普通搜索，不能说仅允许整除tile。
不再强制一个物理R轴loop，也未要求vector长度整除rows；
旧专用rows≤8、SIMD/stages3与divisor搜索不能套到最新版本。
真实compile_mode、multibuffer、stages、BLOCK/SUB和grid应从卡6best_config/PMU核对。

`<task>/perf-welford-dev/torch_npu/_inductor/runtime/tile_generator.py:502/581`的balanced outer仍限两轴/完整连续R等条件，
不能推广所有三轴LN/多轴BN/E1；共同tile实验才可隔离row/program分配作用。

freshmaster Welford286/CVR92真实R8192，metadata no_loop固定X64/X40；两分支均如此。
`<task>/master-pr50830/torch_npu/_inductor/codegen/triton.py:2676-2693`写死no_loop BLOCK_SUB，`<task>/master-pr50830/torch_npu/_inductor/runtime/tile_generator.py:155-161/:190-196`
不把该轴放入候选下降，:445-446缩块及:74-76容量回退仍跳过。
因此更小row/R联合tile需调整no_loop/split选择后再生成；当前kernel无可调Xsub形参。
Rtile仍在搜索，master Welford286实际R64/perfR128说明不能说no_loop禁止了全部R循环或搜索。
CVR61/54则no_loop=[]，XBLOCK/Xsub均可调；fullR winner是否DCE权重和主load须各自获胜IR。

## 4. Full split、GN分解和旧模板的差异边界

新head前进未改`<task>/master-pr50830/torch_npu/_inductor/ir.py`、M/decomposition.py、M/runtime/tile_generator.py。
`<task>/master-pr50830/torch_npu/_inductor/ir.py:48-55`仍排除Welford split；`<task>/perf-welford-dev/torch_npu/_inductor/ir.py:22-34`按原shape最小非1因子取split，
:123-144放行静态M1 Welford、:60禁止combine继续拆分。
本轮full实际(2,4096)、R8192；正式perf6为2个R4096部分program+R2 combine、两次launch。
正式perf6 partial1.8697+combine1.3591=3.2288us，eager2.9132us，增量0.3156us；不能套历史R8,388,608。
当前master6同case单kernel以Rsub1024循环8轮，3.2063us/eager2.9375us，compiled与perf仅差0.0225us。
避免第二kernel未回收其整个1.3591us成本，不能把单核策略预设为性能优势。
候选规则应看总R、有效program并行度和combine成本，并用等语义(8192) reshape验证shape因子影响。

`<task>/perf-welford-dev/torch_npu/_inductor/decomposition.py:72-103/:384`有contiguous GN分解和batch/group仿射轴，M没有。
freshmaster6 GN已复核两kernel，分别统计写mean/M2和归一化/affine，5.8787+8.2619=14.1406us；
perf6同case融合单kernel7.0659us。两版均有两处主input load，差异涉及统计buffer和kernel边界，
不能说主input访存减半或把整个差值归因launch；本次固定GN精度已通过，集成准确性仍待。
旧wide LN DMA/BN专用模板已由perf提交62d58c1838删除，两版最新均无；
不能归因于启用旧模板。
最新master TMA安装检查仍在`<task>/master-pr50830/torch_npu/_inductor/runtime/triton_heuristics.py:1975/:3223`，
`<task>/master-pr50830/torch_npu/_inductor/runtime/npu_tma_allocator.py:27-48`注册callback、:11-24实际分配，并非默认Welford DMA路径。

## 5. 本轮shape与分析顺序

M为独立规约行/组数，R为每行/组的元素数；标准脚本保持原样。

| case | 实际输入shape | M | R |
| --- | --- | ---: | ---: |
| layernorm | (4,2048,8192) | 8192 | 8192 |
| layernorm_large | (2,4096,8192) | 8192 | 8192 |
| batchnorm | (32,64,16,16) | 64 | 8192 |
| batchnorm_large | (16,256,24,24) | 256 | 9216 |
| groupnorm | (16,128,24,24), groups8 | 128 | 9216 |
| groupnorm_large | (8,256,16,16), groups8 | 64 | 8192 |
| instancenorm | (8,64,80,80) | 512 | 6400 |
| instancenorm_large | (4,32,96,96) | 128 | 9216 |
| full_reduction | (2,4096) | 1 | 8192 |
| tail_block | (2,4096,8191) | 8192 | 8191 |
| ModelA各bs | (bs,512,64,16), FP32 | bs*64 | 8192 |
| ModelE1各bs | (bs,80,8192), FP16 | bs*80 | 8192 |

A标签1024/E1标签640为旧名，不能当R。A stride=(524288,16,8192,1)，
标准脚本:657-658第一tensor未初始化，性能PASS不等于精度；跨窗口变化不宜全归环境。
E1 view/permute后R=(1024,8)，新向量row tile须核是否扩大连续物理读块。

先检查新head同seed输出/statistics，tail保10000+randn和CPU FP64参考；
再用卡6各自eager、完整OP Total/10与Count正10倍数统计。
SAMPLING_ERROR/INVALID_COUNT不进正式时间，性能断言FAIL保留有效时间，编译/执行失败不填0。
Min/Max>=10只标复测不删值；PMU vec/scalar/MTE可重叠，不能相加当Duration或用ratio直接推带宽/频率。
对LN/tail/E1核新metadata、tile、count/state、load/store重排和kernel数量。
本轮定向复测仍使用原case/default autotune；共同配置或outer-flatten仅为之后可选的隔离变量实验，尚未执行。
新PR tests涵盖mixed/dynamic、offset/outlier、odd rows、普通codegen及阻断no-linear fallback；
测试源码覆盖不等于本轮已运行PASS。

当前两版全部75项raw按绝对增量：master DJW6505约1938us、qcv约1365us、独立多LN约561us、
Welford286约466us；perf qcv约1453us、DJW6505约609us、独立多LN约474/372us、Welford286约361us。
M53 raw master eager有真实同shape长Duration，不能以性能PASS称master优于eager；该case与其他异常待复测。
具体归约、归一化仿射、输入Add、跨距排布与其他算子的边界见kernel-analysis.md；
kernel内部融合阶段没有独立Duration时不能虚构分摊时间；优先级须同时受准确性与同卡复测约束。

## 6. 新head代表精度partial：两个FP16集成FAIL与中间cast边界

本次master固定10项包含标准10000+randn尾块均PASS；旧61c数值失败不能转记新c8e。
master34项代表精度尚未全部结束，当前qcvdual与qcvhotspot2192已经FAIL，nonfinite均0，不修改容差。
qcvdual输出12,452,199/335,544,320不匹配、max_abs0.03125；mean FP32 1801/40960不匹配，
max_abs约2.324e-5，rstd通过。hotspot2192只第二LN的FP16输出787/17,956,864不匹配，
max_abs0.0078125，第一LN FP16通过。以下是具体dtype路径候选，不是已隔离确认的唯一根因。

当前master性能生成N20/output_code.py:57/:59的graph fragment写两个Add输出均FP16，
然后:60转换为FP32做统计。实际DSL:111-115先把三个FP16 input都升FP32，再连续Add，
未在两个Add之间/统计前显式转回FP16。获胜J20a.ttir:66-78也保留extf后的两个FP32 Add，
没有中间truncf；J20b pointwise亦以FP32算直到最终trunc/store。
因此融合前后FP16中间舍入边界的差异有代码证据，不仅是笼统Welford规约误差推测。
它可能影响统计及最终输出；尚未用相同input逐stage比较，也未量化其他FP32规约/仿射误差份额。

当前master N22/output_code.py:69-71的graph明确第一LN输出转FP16，再升FP32送第二var_mean。
DSL:157-161却tmp25/26均to(float32)，直接将第一LN未舍入的FP32值用于第二Welford统计；
:167才把同值store到FP16 out_ptr2，:175第三pass又从该FP16 buffer读回做第二归一化。
该生成路径中第二统计与第二归一化读值的FP16舍入边界不一致，可解释为何只第二LN出现误差的候选机制。
此处只有当前generated DSL证据；是否所有获胜低层cast保持一致、对错误贡献多少，仍需IR和同stage隔离。
第一LN通过不自动证明第二LN统计输入与eager相同；也不能因误差较小就放宽tol或将FAIL记为PASS。
perf同input代表精度正在后续执行，完成后才能说明这两处差异是否共享或属于当前分支特有影响。
