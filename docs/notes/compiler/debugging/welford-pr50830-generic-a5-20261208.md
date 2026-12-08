---
title: Welford PR50830 的通用优化与 A5 全量实测
published: false
---

# Welford PR50830 的通用优化与 A5 全量实测

2026-12-08，`perf/welford-pr50830-generic` 在 A5 上执行了最终 NPU 套件的 86 项用例。
劣化不超过 5% 的用例由 **71 项增至 77 项**。基线的 15 项超阈值用例中有 9 项达标。
QCV3 双规约的 Inductor 前向由 7.635 ms 降至 5.548 ms，相对同轮 eager 从慢 30.70% 变为快 4.86%。
[86 项完整对照][results] · [定向整图复测][rechecks] · [固定配置实验][diagnostics]

| 编译器版本 | 有效配对 | 劣化 ≤5% | 劣化 >5% | 编译、运行或采样错误 |
| --- | ---: | ---: | ---: | ---: |
| 基线 `8076ffa499` | 86 | 71 | 15 | 0 |
| 最终 `b451d15614` | 86 | 77 | 9 | 0 |

## 优化清单与优先级

`perf/welford-generic-analysis` 的归档已合入 `torch-learn/main`。现有实现对应编译器分支
`perf/welford-pr50830-generic` 的 `bd62877069` 至 `b451d15614`，共 9 个提交。
86 项对照的基线 `8076ffa499` 已包含前 6 个提交。全量达标数和整图耗时反映取模拆分、行网格分配和
设备计时三项叠加后的结果。前置改动的估计引用早期五用例原型 `48d81c5666` 至 `384733b6be`、
当前分支的固定配置重放，或按生成代码计算的工作量。早期原型使用另一版 wheel 和物理卡 6。
[编译器起点][compiler-base] · [五用例原型][five-case] · [86 项完整对照][results]

| 优先级 | 评定标准 |
| --- | --- |
| **P1** | 热点耗时有明确改善，生产改动小，正确性风险低，触发条件清楚，优化理由可由索引或并行方式直接解释 |
| **P2** | 局部实测或工作量支持收益预测。改动可独立评估，风险和影响范围取决于数值、资源或调优边界 |
| **P3** | 单项耗时收益待确认，或实现改动、影响范围、回归风险较大。基础能力按依赖关系评估 |

收益百分比以优化前的 Inductor 耗时为分母。相对 eager 的劣化单独标明。工作量估计只计代码中省下的
循环、状态或运算。优先级按已有依赖的目标分支评定，P1 的行网格分配依赖原生外轴向量化和行分组对齐。

### P1 已有热点收益的局部改动

#### 1. 静态取模索引的无进位拆分

`codegen/ir.py` 的 `analyze_modular_expression` 原先会把带 `free_symbols` 属性的 SymPy 整数
送入符号分支。QCV3 中 `(x2 + 8*y1) % 8192` 的各项余数上界之和是 8191，原分支仍拒绝拆分，
导致归一化的逐元素 kernel 保留多维索引和循环结构。

对除数为 1、模数和轴长为正静态整数、各项为非负系数乘轴符号的表达式，先比较数值上界。
例如 `x2 ∈ [0, 7]` 时，`8*y1 % 8192` 最大为 8184，两项相加最多 8191，拆分等价。
若 `x2` 可以取 8，和值可到 8192，需要原取模。边界测试覆盖这两种情况。 [提交 `f37e93c4c2`][modulo]

QCV3 的生成代码由 `Z0BLOCK` 控制的多维循环改用 `xindex` 一维索引。
仿射权重的地址从 `(x2 + 8*y1) % 8192` 化为 `x3 % 8192`，输出以 `x3` 直接寻址。
同卡单项对照中，逐元素 kernel 从 3728.36 µs 降到 3066.79 µs（**−17.74%**），整图从
7664.49 µs 降到 7005.28 µs（**−8.60%**）。两版均获选 `simt_only`，三个输出逐元素一致。
生产代码新增 20 行。规则作用于共享的索引分析，触发由正静态长度和余数无进位证明约束，
行为覆盖范围比 Welford 广，数值风险主要在取模边界。

#### 2. 多轴 Welford 并行分配相邻行

`codegen/triton.py` 的 `_select_vectorized_welford_axis` 选择最靠近规约轴的可向量化外轴。
对静态、非 persistent 的 Welford，取消向网格添加该轴时的单规约轴限制。
非 persistent 路径仍要求 Welford 启用、Ascend950、各轴静态且调度中的规约类型均为 Welford。
行轴尚未用于网格且现有网格轴少于 3 个时，将该轴加入切分。
`BLOCK` 是一个 program 分到的范围，`BLOCK_SUB` 是其中一次向量计算处理的 tile。
把行轴加入网格后，同一外轴的数据可由多个 program 分担。 [提交 `3f753afcba`][grid]

QCV3 的中间张量由 `(512, 1024, 80, 8)` 换轴成 `(512, 80, 1024, 8)`，第二次 LayerNorm
沿最后两个轴规约，宽度为 8192。旧获选配置仅在 `Y0` 上切分，`Y0BLOCK=16`，`X1` 在 program 内循环。
加入网格后获选 `Y0BLOCK=1, X1BLOCK=8, X1BLOCK_SUB=2`，单个规约 tile 为 `1024×8`。
取模优化后，旧网格的第二段规约为 3031.55 µs，单加行网格的定向结果为 1600.77 µs，
在两张同型号 A5 卡上估计降幅约 **47%**，与下文同卡全量对照中该段的降幅相近。
ModelE1 381 的最终 Inductor 前向由 1480.96 µs 降到 1196.89 µs（−19.18%，组合结果）。
生产改动共 6 行，复用已有的网格和布局逻辑。新 tile 可能改变浮点规约顺序，13 项 Welford codegen
测试通过，QCV3 的输出差异和统计量一致性见下文。

### P2 收益集中在特定布局或候选集

#### 3. 用设备 kernel 耗时给调优候选排序

生成代码为向量化 Welford 发出 `prefer_device_timing=True`。
`runtime/triton_heuristics.py` 的 `_benchmark_kernel_funcs_batch` 复用批量计时路径。
已预加载 `libmspti.so` 时优先用 MSPTI，其余情况走 NPU profiler。候选数与计时条数不匹配时按
fallback 路径继续，在调用方已开启 profiler 时使用原有计时器。 [提交 `b451d15614`][timing]

设备计时让完整规约 tile 和不同 program 分组按实际 kernel 时间比较。提交前后同卡定向复测中，
`DJW multi5` 从 327.45 µs 降到 261.44 µs（**−20.16%**），CVR N5272 为 6.1261→6.1478 µs，
收益接近零。新增触发范围是向量化 Welford。MSPTI 预加载判断也供原有 aggressive autotune 调用。
改动集中在元数据和现有计时入口，风险主要是重调优耗时和候选选型波动。

全量组合对照中，V316 单路 5184 从相对 eager 慢 16.61% 变为慢 2.43%，双路 5184 从 +9.36% 降到 −0.62%，
DJW 三路从 +9.85% 降到 −5.00%，DJW 四路从 +6.86% 降到 +0.31%，CVR stack 54 从 +15.09% 降到 −11.10%。
现有前向数据已预热，冷调优成本待测。
[逐项时间][results] · [提交前后定向复测][rechecks]

#### 4. 跨静态 view 融合 Welford 的逐元素输出

`choices.py` 在原纵向融合检查拒绝后，选择同设备且读取 Welford 结果的消费者。消费者的正静态迭代域
可以等元素数重索引时，对齐到统计端的迭代域，刷新依赖后重新走原有合法性检查，拒绝时恢复快照。
两个 GroupNorm 在原型中由 2 个 kernel 合为 1 个，内部统计量可以在同一个 kernel 内消费。
普通 GroupNorm 从早期基线 12.12 µs 到仅融合阶段 10.35 µs，量级约 **15%**。该改动集中于融合入口，
调度状态、跨统计组的依赖和融合后资源压力仍需要覆盖。view 重索引所需的 tuple/list 乘积语义由
`bd62877069` 已有的 `group_fn` 提供。
[提交 `9558fa464c`][epilogue] · [范围分组修复][tuple-groups] · [五用例原型][five-case]

#### 5. 对齐 program 行边界并搜索更短的行分组

向量化 Welford 将 program 的行 `BLOCK` 向上对齐到行 `BLOCK_SUB` 的整数倍，并同步更新
`split_blocks`，为移除整行 mask 提供边界条件。单 R 路径尝试每 program 处理 1、2、4 个行 tile，
完整 R 候选也尝试 1、4 个。同一 `BLOCK_SUB` 的运行时分组可共用编译变体。固定 GroupNorm 的
`1×16×576` tile，把每 program 的行数从 4 改为 1，耗时从 6.3871 µs 降到 5.6967 µs（**−10.81%**），
改为 2 行则是 6.4929 µs。策略局限于有行向量化的非 persistent 规约。收益来自调整 program 并行分工，
需要计时决定，分组变小也可能增加调度开销。 [提交 `3f1a64311d`][tiles]

#### 6. 补充对齐的完整 R tile

从一个配置种子补充取整和无需 padding 的完整 R（规约域），每个 R 轴的原长度需为 32 元素的整数倍
或二次幂才加入原长度候选。一次 legacy 候选生成最多新增 8 个调优配置、4 个编译变体，行 tile 与
R tile 乘积限 16384。原型 GroupNorm 在已融合基础上从 10.35 µs 降到 6.81 µs（**−34%**）。
InstanceNorm 从带 padding 的 8192 完整块约 14.33 µs 到最终精确 6400 块 8.09 µs（**约 −44%**，
含同期 codegen 改动）。完整 R 可以减少循环并给统计和输出共享输入的机会。
候选只补给行轴参与网格、各 R 轴可分块且末个 R 轴属于 `low_dims` 的非 persistent 行向量化 Welford。
元素上限仍需配合合法性和资源检查。原型固定 DSL 的冷编译对照中，GroupNorm 大形状增加 2 个
编译变体，两轮均值为 19.61→24.33 s。普通 GroupNorm 的 `1×16×1024` padding 配置编译失败。
[提交 `3f1a64311d`][tiles] · [原型收益和编译成本][five-case]

#### 7. 将静态 R 长度和标量单 program 边界写入生成代码

`codegen_static_numels` 暴露 Welford 静态长度。仅有一条已切分 R 轴、无输出轴的静态 Welford，
顶层 program 将 R 偏移写成 0，R 的运行时 `BLOCK` 等于轴长。该局部改动给常量折叠提供确定边界。
原型 R8192 全归约在选中完整块后由 8 轮变为 1 轮，耗时从 3.1363 µs 降到 2.2080 µs（**−29.60%**，
静态边界和完整 R 候选的组合）。单 program 判断影响范围小，须按实际 launch 和 combo 子 kernel
边界验证。 [提交 `3f1a64311d`][tiles] · [原型基线][five-before] · [原型结果][five-after]

#### 8. 消除可证明的整块 mask，并简化完整块计数

`_welford_full_tiles_condition` 为 `optimize_mask` 路径的正静态 R 生成整除判定，要求各 R 轴均参与
tiling 且未按网格切分。实际 `BLOCK_SUB` 整除轴长时可消除 R 边界谓词，满足条件的外轴谓词移到
统计结果处，尾块和语义掩码保留。
启用 Welford two-pass 且各 R lane 有相同有效次数时，用一个计数器和静态总长度代替逐 lane
计数。以单行 `16×576` 整块为例，计数状态从 9216 个逻辑元素变为 1 个标量，并省掉 count 的
规约。耗时没有单项对照。变更涉及索引、掩码和归约后合并，按 R 不整除、外轴行尾和掩码布局控制
正确性风险。 [提交 `21b46b12f8`][masks]

#### 9. 单 R 分块计算中心矩并按有效元素数合并

对符合上述静态条件且连续、行向量化的单 R two-pass 路径，每个 tile 先求均值和中心平方和，
用 `min(R - loop * Rtile, Rtile)` 统计尾块，首块单独初始化，后续按有效元素数合并。
以 7 行、R2048 的 tile 为例，循环携带的状态由 `3×7×2048` 个逻辑元素缩为 `2×7+1`，
该计算衡量逻辑状态，实际片上占用由后端决定。原型 R8191 tail 从 500.31 µs 到 473.88 µs
（**−5.28%**，多项组合）。这项改动改变浮点合并顺序，中心矩适合大偏置小波动的输入，
其中尾块准确计数和大偏置精度是主要验证点。 [提交 `21b46b12f8`][masks] · [五用例原型][five-case]

### P3 基础实现和待确认单项收益的改动

- **10. 非 persistent Welford 原生循环和外轴向量化。** 在 Ascend950 的静态 Welford 规约中，让相邻行
  共享向量 tile，沿用通用的索引排列，修正规约结果和 store alias 的作用域。单 R 路径检查连续寻址，
  混合规约保留原策略。这是后续外轴网格和分块统计的基础，暂无单项耗时。生产 diff 涉及 281 行，
  覆盖多轴循环、布局和结果生命周期，拆分验证成本较高。 [提交 `8ce056d733`][native]
- **11. 优先保留有界的整除候选。** 行向量化后优先保留 R tile 128–4096、各 R 轴整除且行与 R
  乘积不超过 16384 的候选，无合格配置时沿用原集。筛选可减少调优比较，也会排除其他可能更快的 tile。
  固定阈值缺少资源和成本判断，耗时暂无单项对照。 [提交 `3f1a64311d`][tiles]
- **12. 广义单轴全归约补完整 R 候选。** 非 persistent 单轴全归约额外试一个二次幂完整 tile。
  Welford 的 R8192 组合收益见第 7 项。现有触发使用 size hint，覆盖普通归约，新增候选在原资源过滤和
  部分 fallback 参数重映射之后，可能超过相应模式的资源限制或引入不匹配的参数。生产改动小，
  触发范围和回归风险较大。 [提交 `3f1a64311d`][tiles] · [候选边界审查][five-case]
- **13. 有界展开短 R 循环。** 静态单 R 向量路径最多按四轮展开，为前后两遍的公共加载消除
  提供机会。原型 tail 首块已复用，后续块仍有读回。改动局部，单项耗时收益待测，展开会增加
  编译工作和活跃数据。 [提交 `21b46b12f8`][masks] · [五用例原型][five-case]
- **14. 多轴 Welford 复用 mask 谓词。** 有 mask 的非 persistent 多 R 路径，构造一次 reshape、
  broadcast 和 permute 后的谓词，供 mean、M2 和 count 更新使用。生成代码变动局部，掩码值沿用
  原表达式，风险在布局和作用域。后端可能已合并重复计算，暂无可确认的耗时收益。 [提交 `8e29048851`][predicate]
- **15. 将逐行不变量移出输出循环。** 单 R 向量化的输出阶段，只提升由统计量和常量派生的纯算术，
  如 `rsqrt`。四个输出 tile 的每行计算由四次减为一次，输入加载和仿射仍在循环内。白名单限定
  触发范围，改动较小，需核对依赖和作用域。当前实现暂无单项耗时，RMSNorm 的扩展试验未观察到收益。
  [提交 `9558fa464c`][epilogue] · [固定配置实验][diagnostics]

`FAST_RUN_WITH_MAX_TILING_NUM` 可截掉列表前部，确定性规约可能直接选择最大 tile。
候选增加会影响这两条路径，审查完整 R 和行分组时需要一并考虑。 [候选边界与冷编译审查][five-case]

### 配套正确性

- 原生循环提交也支持 persistent `welford_combine` 合并分块的 mean、M2 和 count，并按 two-pass
  设置选择合并 helper。这是规约覆盖能力，统计频次和耗时未单独测量。 [提交 `8ce056d733`][native]
- A5 MIX 逐元素 kernel 遇到临时 mask 和未对齐的静态行步长时改用 SIMT，例如 FP16 cat 步长 410。
  该改动防止带 mask 的部分行截断，基线已包含，用途为正确性回退。 [提交 `8076ffa499`][simt]

## 最终同卡结果

QCV3 的三个 kernel 可分别对应第一段统计、重算归一化的逐元素阶段、第二段规约。
前后完整运行的设备耗时如下，单位为 µs。合计减少 2086.49 µs，其中第二段规约节省约 69%，
逐元素阶段节省约 30%，两个比例均以组合对照的总节省为分母。

| QCV3 阶段 | 基线 | 最终 |
| --- | ---: | ---: |
| 第一段统计 | 903.62 | 872.33 |
| 逐元素重算与重排 | 3701.91 | 3077.48 |
| 第二段规约 | 3029.43 | 1598.67 |
| Inductor 前向合计 | 7634.97 | 5548.48 |
| 同轮 eager | 5841.63 | 5831.62 |

最终提交和基线用相同输入比较 QCV3 的三份编译输出，容差外元素均为 0。
FP16 输出采用 `rtol=1e-3, atol=1e-5`，最大绝对差为 0.0078125。
FP32 的 `mean` 和 `rstd` 逐元素一致。此前与 eager 的定向检查中，基线和优化版均有部分 FP16 输出和
`mean` 超出严格容差。
上述数值验证和静态取模边界测试独立于 86 项性能断言。

### 全量超阈值项与定向复测

| 用例 | 最终 eager / Inductor（µs） | 劣化 | 生成代码与定向证据 |
| --- | ---: | ---: | --- |
| 千川 M374 N5036 | 7.3845 / 12.5688 | +70.21% | R2048 的三个分块，合并统计量后重新加载输入。相同配置对齐物理行步长后仍约 12.28 µs，片内保留整行的原型为 11.61 µs |
| 千川 M384 N5036 | 7.3675 / 12.3680 | +67.87% | 同样使用多个 R2048 分块，尾块需要掩码 |
| 千川 M361 N4924 | 7.0101 / 12.1701 | +73.61% | 调优试过对齐整行候选，仍选择 R2048 的统计循环和读回路径 |
| CVR M199 N4226 | 5.2722 / 7.7926 | +47.81% | 对齐行步长使固定配置从 7.7920 变到 7.8454 µs。保留整行的原型最快 8.2202 µs，同轮 eager 为 5.2813 µs |
| `tail_block`，R8191 | 374.1981 / 459.3446 | +22.75% | FP32 输入偏置为 10000，统计和输出各扫一次。保留两块输入并合并中心矩的实验为 403.98 µs，同轮 eager 为 375.30 µs，仍劣化 7.64% |
| RMSNorm M320 N11704 | 8.2974 / 10.2932 | +24.05% | 平方和及归一化分两次扫描。仅提取 `rsqrt` 和行不变量耗时 10.4294 µs，同配置重放为 10.4112 µs。更大的 R tile 和片内输入复用也未达标 |
| CVR M199 N5272 | 5.5602 / 5.9054 | +6.21% | 已用完整 R。定向复测 +9.12%，固定每 tile 两行、每 program 四行后最佳配对结果为 +5.16%，保留输入的变体更慢 |
| `zj_djw_multi5ln_32_32` | 255.7624 / 272.7081 | +6.63% | 两个主要 kernel 从 `Y0BLOCK=8, R2BLOCK_SUB=4096` 变为 `Y0BLOCK=1, R2BLOCK_SUB=8192`。固定旧分组配完整 R 为 +2.46%，最终提交定向复测 +3.14%，额外扩充分组候选的试验 +6.73% |
| `union_residual_ln1_23x1x768` | 2719.9062 / 7425.2901 | +173.00% | 全量出现毫秒级尖峰。最终提交定向为 9.9955 / 4.1927 µs（−58.05%），9 个窗口均达标 |

短 LayerNorm 的生成 kernel 在 `_welford_phase` 内按有效列数计算每块均值与中心平方和，随后合并。
独立的输出循环再读输入并乘 `rstd`、仿射权重。N4544 对照可用完整 R，最终千川 M374 N4544 为 +1.23%。
持久化候选放宽会改变可选的行分组，本轮还观察到 V316 退化到 +37.54%。对于带尾块的规约，后续可以在
资源足够时分别生成完整块和带掩码的尾块，并减少统计到输出之间的额外读回；FP32 大偏置输入仍需保留中心矩计算。
[最终结果][results] · [固定配置实验][diagnostics]

DJW 的固定重放在同一生成代码上更换分组和 R tile。使用新分组和旧 R tile 时为 283.00 µs，
使用旧分组和完整 R 时为 261.55 µs，同轮 eager 为 255.27 µs。
适用范围更广的做法是对耗时接近的调优候选重新计时，并对照完整 forward 的候选收益。
全量表保留原测量窗口，定向复测分别记录这两项达标结果和 N5272 的持续差距。 [定向整图复测][rechecks] · [固定配置实验][diagnostics]

## 环境与测量口径

- 基线 `8076ffa4993e965bb4d39e4c83135f21758b72b1`，最终 `b451d156140e417c50193f6b1b69836fb7e392c5`。
  两版分别加载对应提交的 234 个 compiler Python 文件，复用同一套已安装 native wheel。
  [编译器分支](https://gitcode.com/luqichao/pytorch_new/tree/perf%2Fwelford-pr50830-generic)
- A5 `Ascend950PR_9579`，`pta_213`，CANN 9.3.0-beta.1，Python 3.11.15，PyTorch 2.13.0+cpu，
  torch_npu 2.13.0+git38817dc，Triton-Ascend 3.6.0。全量及最终定向复测用物理卡 2，取模拆分
  对照用物理卡 3，多轴行网格定向用物理卡 1，均在容器内重映射为逻辑卡 0。
- 测试来自 `torch-learn` 的 `c4519d0dce4213385cfa2411360c6a6ca84b3ebc`，SHA256 为
  `b9ae85fa6ec04a1aa5fc123e52f575ecd7a952829da9d8249b4cedd871053eea`。
  开启 Welford，关闭 Inductor 的 LayerNorm V4 lowering，使用 default backend 与 split reductions。
  每个用例按用例名派生随机种子，复用相同的输入和 `fullgraph` 设置。 [NPU 用例源码][suite]

用例入口可在已加载目标版本源码的 A5 环境中执行。在仓库外的工作目录运行，输出写到当地 `result_*`。
QCV3 的主要 FP16 输入为 `(512, 80, 8192)`，步长为 `(655360, 8192, 1)`。
`tail_block` 的主输入为 FP32 `(2, 4096, 8191)`，N5272 为 FP16 `(199, 5272)`，二者均为连续布局。
全量执行时去掉 `-k` 过滤。

```bash
export TORCHINDUCTOR_NPU_BACKEND=default TORCHINDUCTOR_SPLIT_REDUCTIONS=1
python -m pytest -q -s "<repo>/scripts/tests/welford/test_welford_norm_perf_npu.py" \
    -k 'qcv3_dual_reduction or tail_block or M199_N5272'
```

直接运行用例会走原 profiler。预跑观察到 `LayerNormV4` 的 `Count=11`，而汇总分母为 10。
归档数据由外部配对采样器获得。eager 和 `torch.compile` 各预热 3 次，随后交替两条路径的先后顺序。
每窗同步并采集 10 次 forward，只累加设备 kernel 耗时，核对设备号与逐 kernel 调用次数。
每对窗口计算 `(Inductor / eager - 1) × 100%`，取比值中位的一对，eager 与 Inductor 时间均来自该对。
全量 7 对，最终定向复测 9 对，达标条件为 `Inductor <= eager * 1.05`。

`results.csv` 为 86 项基线与最终对照，保留最终采样比值范围和超阈值窗口数。
`rechecks.csv` 包含最终提交定向复测、设备计时提交前的有效对照，以及在最终提交上继承外轴分组候选的试验。
提交前 `union_residual` 的采样缺少一次 kernel，故该组未纳入对照。`diagnostics.csv` 记录固定重放与
输入复用实验的设备耗时汇总，`ratio_statistic` 指明百分比取两条路径各自的中位数之比，还是配对比值的中位数。
固定重放与整图测量分别使用各自的 eager 参照。 [86 项完整对照][results] · [定向整图复测][rechecks] · [固定配置实验][diagnostics]

[results]: ../../../../artifacts/welford-pr50830-generic-a5-20261208/results.csv
[rechecks]: ../../../../artifacts/welford-pr50830-generic-a5-20261208/rechecks.csv
[diagnostics]: ../../../../artifacts/welford-pr50830-generic-a5-20261208/diagnostics.csv
[suite]: ../../../../scripts/tests/welford/test_welford_norm_perf_npu.py
[five-case]: welford-generic-five-cases.md
[five-before]: ../../../../artifacts/welford-generic-five-cases/pr-head-baseline.csv
[five-after]: ../../../../artifacts/welford-generic-five-cases/results.csv
[compiler-base]: https://gitcode.com/luqichao/pytorch_new/commit/bd628770694b4b585f1cc7e11ead57957f5f683e
[native]: https://gitcode.com/luqichao/pytorch_new/commit/8ce056d733f5a667edb289b093bc2f6c8b11ecfa
[tiles]: https://gitcode.com/luqichao/pytorch_new/commit/3f1a64311d7385ce036da01428f9ab25ea98cda9
[masks]: https://gitcode.com/luqichao/pytorch_new/commit/21b46b12f8a9caafdf5770c859fce4a51059eaed
[predicate]: https://gitcode.com/luqichao/pytorch_new/commit/8e29048851af8501e1fbab56f90ee776368918ce
[epilogue]: https://gitcode.com/luqichao/pytorch_new/commit/9558fa464cd9aebf5104d8ed47d2cf221bd48743
[tuple-groups]: https://gitcode.com/luqichao/pytorch_new/commit/8edf8b3b020ffee2d1f0490a58af5062d7af4f01
[simt]: https://gitcode.com/luqichao/pytorch_new/commit/8076ffa4993e965bb4d39e4c83135f21758b72b1
[modulo]: https://gitcode.com/luqichao/pytorch_new/commit/f37e93c4c291ba32dc02d085ef8f40e230957ad3
[grid]: https://gitcode.com/luqichao/pytorch_new/commit/3f753afcba13739ef8f2a2837dccf249db993e67
[timing]: https://gitcode.com/luqichao/pytorch_new/commit/b451d156140e417c50193f6b1b69836fb7e392c5
