---
title: Welford PR50830 性能与精度测试接力记录
published: false
---

# Welford PR50830 性能与精度测试接力记录

2026-12-03 15:14（Asia/Shanghai）快照：物理6号卡上的两版75项性能测试均已完成。
master + PR 为34项性能通过、41项超阈值；perf/welford-dev 为42项通过、33项超阈值。
两版均有75个有效 eager/compiled 配对，无编译、运行或采样错误。
两版34项精度均已完成，各25 PASS、9数值FAIL；重点复测仍在执行，稳定性结论尚未收尾。

完整结果为 [75项对比表](../../../../artifacts/welford-pr50830-20261203/comparison.csv)，
机器可读进度为 [status.json](../../../../artifacts/welford-pr50830-20261203/status.json)。
此页面不加入公开索引。

## 使用的源码与环境

源码截至2026-12-03 11:55确认并固定，运行中不追随后续提交。

| 对象 | 提交 |
| --- | --- |
| Ascend/pytorch master | `86b017ed2826dcff24c1ddfec855fa9f9d8b41ce` |
| PR50830 head | `3b9d2c4effa4f054dfaa17bdd8f0c7a1485d6812` |
| master + PR 无冲突合并 | `c8e136c96e2de5c7ce798f6fd169178552d9040e` |
| perf/welford-dev | `aae6b0753df1070c5d5ec432ca533ba3322bfbab` |
| 原用例提交 | `59666b9daa383f5dd12e1fa7b6849f3825271daf` |
| 原脚本 SHA256 | `9fd694577eca150b06250d7a07e7f3301550be3beb65541c8c8e7ea186cd7c4a` |

测试在 NPU_A5 的目标 Docker、`pta_213_case` 中执行，用户已明确追加授权使用物理6号卡。
设置可见设备后逻辑0映射到物理6，两版串行运行。Python3.11.15、Torch2.13.0+cpu、
torch_npu2.13.0.dev20261129、Triton3.6.0、CANN9.1.0。
两版分别覆盖302/301个 compiler Python 文件，使用相同已安装 native wheel；未重新构建 native wheel。
因此结果对应这套 compiler overlay 与共同底层环境。

原脚本为仓库已有的 `scripts/tests/welford/test_welford_norm_ori.py`，原样运行全部75项。
10项固定场景、65项集成场景；名义 FP32 16项、FP16 59项，无 BF16。
历史标签中的512/640/1024/1536不代表实际规约宽度，绝大多数实际 R=8192。
配置为 Welford=1、LayerNorm V4=0、default backend、split reductions=1，四个原 fullgraph 约束保留。

## 性能结果与测量口径

设备时间为各 OP `Total Time(us)` 求和除以10次有效 forward；预热3次，采集边界同步。
使用连续采样解决原 schedule 缺调用问题，逐 OP 检查 Count 为10的正整数倍，
并对照 kernel/task 的 Duration、Count 和 Total。编译和 CPU 时间不计入。
通过条件为 `compiled <= eager * 1.05`，性能 FAIL 表示超过该阈值。

| 版本 | 有效配对 | 性能 PASS | 性能 FAIL | 编译/运行/采样错误 |
| --- | ---: | ---: | ---: | ---: |
| master + PR | 75 | 34 | 41 | 0 |
| perf/welford-dev | 75 | 42 | 33 | 0 |

以下保留每版自身 eager，单位µs，取各 OP Total/10 后四舍五入。

| 场景 | master eager | master compiled | perf eager | perf compiled |
| --- | ---: | ---: | ---: | ---: |
| qcv3 dual | 6953.764 | 8318.884 | 6947.409 | 8400.461 |
| DJW6505 三 LN | 1895.944 | 3833.765 | 1890.624 | 2500.115 |
| Welford286 | 833.546 | 1299.261 | 832.383 | 1193.201 |
| 大双 LN，4854×8行 | 4401.461 | 2678.268 | 1794.740 | 2268.901 |
| tail，R8191 | 374.728 | 499.729 | 375.375 | 465.396 |
| GroupNorm | 7.070 | 14.141 | 7.413 | 7.066 |

原始 compiled 耗时中 perf 在64项更低、master在11项更低，稳定性还需重点复测。
大双 LN 的 master eager 明显偏高，不能把该行原 PASS 解释为稳定收益。
四个 fullgraph 用例在两版全部编译和运行成功；master性能2 PASS/2 FAIL，perf性能4 PASS。

## 已核验的差距与优化候选

Welford在处理输入时累积均值和离均差平方和，最后得到方差；其状态通常包括mean、M2和count。
这里R指每组归一化所规约的元素数，M指彼此独立的组数。R tile是单轮处理的规约片段：
R=8192、tile=16时需要512轮，tile=32时需要256轮。
行tile决定一轮同时处理多少组；它会与R tile共同改变中间状态大小，不能只比较循环次数。
`no_loop` 表示某些轴在生成逻辑中不再拆成子块循环，会限制行/R候选组合。
PMU记录硬件流水线活动时间，适合对照生成物，单个字段不能替代完整kernel耗时。

详见 [源码对照](../../../../artifacts/welford-pr50830-20261203/analysis/source-analysis.md)、
[获胜 kernel 分析](../../../../artifacts/welford-pr50830-20261203/analysis/kernel-analysis.md)、
[master PMU](../../../../artifacts/welford-pr50830-20261203/analysis/pmu-master6-complete75-analysis.md)
和 [perf PMU](../../../../artifacts/welford-pr50830-20261203/analysis/pmu-perf6-analysis.md)。
这些文字的源码、DSL和IR引用对应项目外固定快照，完整路径见下文接力入口。

- DJW6505 的主 Add+LN kernel 是绝对差距最大的重点之一。master实际R tile16，每遍512轮；
  perf为R32、256轮。两版均重复读取三个输入并重新计算 Add；master还保留逐lane weight、
  vector除法和首次样本选择。需要联合检查行分块、R分块和缓冲策略，不能只按循环数断定收益。
- qcv3 dual 两版均为三个kernel，点算子约3.5ms；中间数据布局影响第二LN的规约访问。
  master的第二LN比perf更快，但统计kernel更慢，净差距较小。应联合评估点算子kernel选择和输出布局。
- Welford286 与大双LN的固定 outer 分块、`no_loop` 条件限制候选空间。
  应先证明连续输入能否合并outer轴，再扩展行/R联合搜索；本轮未做该实验。
- 对已知静态计数的满tile/tail，可评估省逐lane count规约、先求标量 reciprocal 再广播。
  新PR的 centered 合并已在获胜IR确认。多个kernel的 `rsqrt` 已移到输出循环外，
  部分R循环和重复输入load已被编译器消除，不能再次列为尚未完成的优化。
- GroupNorm 的perf路径融合统计与归一化，master为两个kernel并写出统计量。
  两版都有两处主输入load，不能声称输入访存减半，也不能把所有差距都归为launch成本。
- 小全规约只有约3µs，两版一个或两个kernel的总耗时接近，优先级低于上述毫秒级热点。

PMU各流水线时间可以重叠，不能相加成总Duration；MTE时间也不能单独证明HBM带宽、UB溢出或频率问题。
`shared=1`、`required_ub_bits=0` 是缓存占位，不能作为实际UB或占用率结论。
本轮没有共同 fixed-config 隔离实验，以上是有代码和获胜IR证据的候选，尚未实现或验证其优化收益。

## 精度与波动：当前覆盖有限

原75项性能脚本不检查输出精度。独立补测每版34项，覆盖固定10项和集成代表场景。
两版各34项精度均已完整检查，各25 PASS、9数值FAIL，失败用例集合相同；无编译或执行异常。
原75项中其余41项没有纳入这组精度代表集；当前两版均未通过整组34项精度验收。
逐项结果见 [精度表](../../../../artifacts/welford-pr50830-20261203/accuracy.csv)，
输出路径及容差说明见 [精度记录](../../../../artifacts/welford-pr50830-20261203/accuracy.md)。

两版固定10项全部PASS，tail还对完整67,100,672元素计算分块CPU FP64参考：
compiled/eager最大绝对误差约`8.24e-4`，compiled/CPU参考约`5.82e-4`，
两者不匹配数和非有限值均为0。旧PR快照的tail失败不能代入当前合并提交。
FP32非tail容差`1e-4/1e-5`，FP16按实际输出dtype默认`1e-3/1e-5`，tail为`1e-3/5e-3`。
整数/bool在原dtype上精确比较，两侧tensor dtype必须一致，非有限值必须为0。
ModelA精度输入进行seed0确定性初始化并保原stride；主性能保留原输入。
zj输入使用各构造函数的专用seed42，不统称为seed0。

当前数值失败包括qcv3 dual、hotspot2192、union LN+MM、union residual LN1/LN2，以及zj_v306_ln512_512、zj_djw_multi2ln_64_1、zj_djw_multi2ln_512_512、zj_djw_multi3ln_64_64_1。
qcv3 dual返回的FP32 mean/rstd属于第一LN，最终FP16输出属于第二LN；hotspot第一LN输出通过、
第二LN输出失败。两版该类失败均已实测；生成代码中有FP16中间舍入边界差异，尚未隔离唯一原因。
DJW64_1独立cat复制路径master有6个、perf有24个失配元素；两版该项LN和整数输出均通过。
这条cat路径没有输入值浮点算术，不能将失败笼统归为Welford或数值舍入。

原始波动保留，重点复测每版12项：大双LN、CVR61、v306三LN的eager跨轮漂移，
以及DJW multi3ln_64_64相同shape下的compiled长尾都在覆盖内。
同OP Type下多种shape造成的Add Max/Min跨度不会直接判为随机停顿。
复测结果单独列出，不删除原始离群样本或覆盖主75项均值。

## 后续 agent 接力入口

项目外任务目录为 `<workspace>/tmp/welford/compare-pr50830-20261203`。
先读取该目录 `HANDOFF.private.md`，其中保留实际远程工作目录、正在运行的驱动、明确run名、
证据压缩包SHA和下一步命令。公开归档去除了个人路径、容器标识、进程和trace标识。

1. 先读远程 `accuracy-series-device6.json`，等待两版各34个唯一结果/call完整，收取最终精度证据。
2. 用任务内 `summarize_accuracy.py` 汇总实际dtype、逐输出误差、精度失败与执行异常。
3. 复测驱动已排队，只读 `retest-series-device6-v3.json`；等各12行完整后收证，避免重复启动任务争用6卡。
4. 将复测与原均值并列，核实基线漂移，再更新本页、结果表和机器可读状态到最终状态。

全量原始数据、profiler、生成代码/IR、源码快照和压缩包保存在项目外，不写入本仓库。
当前保存操作未提交或推送，也未修改原测试用例。
