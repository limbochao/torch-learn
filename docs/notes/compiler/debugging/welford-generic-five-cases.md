---
title: Welford 五类归约的通用优化分析
published: false
---

# Welford 五类归约的通用优化分析

分析日期：2026-12-03。目标是 `eager_us / inductor_us >= 0.95`，即 `inductor_us <= eager_us / 0.95`。
原性能脚本的 `inductor <= eager * 1.05` 略严格，对应 95.238%。本文保留原始时间，另算 95% 目标。
仅考虑通用 Inductor/codegen、Triton-Ascend、NPUIR 优化；不新增手写算子或 template。

本次落地的通用改动使前四项连续三轮达到目标。tail 从当前 PR 基线的 500.310 µs 降到
473.876 µs，但相对 eager 仍只有 79.23%，尚未完成五项全部达到 95% 的目标。
五项精度均通过；tail 另通过全量 CPU FP64 参考。剩余工作主要围绕 tail 的分块归约、非对齐搬运和管线重叠。

## 数据与源码

- 用户提供的 `Final/A5` 与 `Final/L20` 是离线基线；A5 使用 PR50830 分支，但数据未附精确提交号。
  不把离线生成物自动归属到当前 PR head。
- 本次从 [PR50830](https://gitcode.com/Ascend/pytorch/pull/50830) 的
  `48d81c5666cf2da2c4c9af5dd0bb129f42e4e0b6` 创建 `perf/welford-pr50830-generic`，已推送 origin。
- 最终分支提交为 [`384733b6be`](https://gitcode.com/luqichao/pytorch_new/commit/384733b6bedf8fd99ea92951b597f4b4565f362c)。
  实测提交 `f806b5c9dc` 与最终提交的完整 Git tree 相同：
  `3d21fbabaa5228bf08c31d1a581a2b4385cc573f`。最后一项未通过回归的展开实验已撤回。
- 原用例为 [test_welford_norm_ori.py](../../../../scripts/tests/welford/test_welford_norm_ori.py)，
  确切输入与 forward 直接复用；新实验入口为
  [run_welford_generic_study.py](../../../../scripts/tests/welford/run_welford_generic_study.py)。
- 新实验使用 NPU_A5 容器、`pta_213_case`，对当前提交的 compiler Python 文件建立进程专用 overlay。
  底层 native wheel 共用，未重编译。Python 3.11.15、torch 2.13.0+cpu、
  torch_npu 2.13.0.dev20261129、Triton 3.6.0。
- 性能对照固定物理卡 6、映射后逻辑卡 0。启动前检查负载，卡上存在其他常驻进程；
  并非独占环境，因此报告同轮 eager、重复范围和编译候选，不能将微秒级波动归为源码收益。
- 归档只收最终结果与分析；原始 profiler、DSL/IR、缓存留在 `<workspace>/tmp/welford/`。

## 同卡复测结果

使用原用例输入、FP32、同轮 eager 对照；每项 3 轮，每轮每条路径 10 次 forward，交替测量顺序。
下表时间取三轮中位数；性能比为两列中位数相除。最后一列保留逐轮配对比值范围。

| 用例 | eager µs | Inductor µs | 性能比 | 三轮配对性能比 |
| --- | ---: | ---: | ---: | ---: |
| groupnorm | 7.090 | 6.809 | 104.13% | 102.87%–104.76% |
| groupnorm_large | 6.210 | 4.666 | 133.09% | 125.11%–134.92% |
| instancenorm | 16.947 | 8.087 | 209.57% | 194.00%–210.60% |
| full_reduction | 2.814 | 2.208 | 127.41% | 127.26%–128.20% |
| tail_block | 375.452 | 473.876 | 79.23% | 79.09%–79.41% |

[汇总 CSV](../../../../artifacts/welford-generic-five-cases/results.csv) ·
[15 组配对测量](../../../../artifacts/welford-generic-five-cases/rounds.csv) ·
[精度结果](../../../../artifacts/welford-generic-five-cases/accuracy.json) ·
[源码与证据哈希](../../../../artifacts/welford-generic-five-cases/evidence-manifest.json)。

tail 的同轮目标上限是 395.212 µs，还需降低 16.60% 的耗时。
前四项的每一轮都超过 95%；本次没有使用平均值掩盖未达标轮次。

## 已落地改动与收益归因

| 通用改动 | 适用条件与实际证据 |
| --- | --- |
| 对齐 view 前后的迭代域后融合归约输出 | 静态 Welford producer + pointwise consumer；重新检查原有内存依赖。两个 GroupNorm 从 2 个 kernel 变为 1 个 |
| 修正 tuple/list 范围的乘积比较 | `LoopBody` 重索引返回 tuple；统一为 `NumelList` 后，后端正确识别相等的元素总数 |
| 补充完整 R 候选，包括对齐的非二次幂块 | 行块 × 归约块仍限制在 16384 个元素内，保留原候选；GN 获胜 `1×16×576`，GN_large `1×32×256`，IN `2×6400` |
| 暴露静态 R 和单 program 的确定边界 | full reduction 获胜 R=8192，TTIR 无 R 循环、无 program-id，输入 load 为 1 处 |
| 使用有效计数合并尾块中心矩 | 静态单 R 轴，保留语义 mask；每块先求 mean 与中心平方和，再按有效元素数合并，避免 `E[x²]-E[x]²` 的抵消误差 |
| 有界展开短 R 循环 | 最多展开 4 次，给编译器消除重复读取的机会；最终 tail 为 `7×2048`，每 program 处理 14 行 |

GroupNorm 仅融合时仍为 10.350 µs，补充完整且无需 padding 的块后才降到 6.809 µs。
InstanceNorm 的当前 PR 基线获胜 `16×256`，统计与输出各 25 轮；完整 8192 块实验为约 14.326 µs，
最终对齐的 6400 块降到 8.087 µs。最终 TTIR 有 1 处输入 load、2 次 reduce，R 循环已消失。
这些变化同时涉及 tile、mask、循环与输入复用，不能将全部收益归于某一条算术指令。

全归约最终 TTIR 仍有 3 个 reduce，其中 count 为全 1 向量的归约；静态 count 的进一步折叠
仍可由 Triton 完成。本次并未将它误记为已经消除。

## 候选扩展的触发范围与通用性审查（2026-12-04）

审查对象为 `48d81c5666` 到 `384733b6be` 的两段新增候选规则。
结论是：**完整 R tile 的收益需要结合资源、数据复用、流水和并行度判断；
当前固定常数的追加规则仍是实验性启发式，不能视为对所有触发 kernel 都合理的默认策略。**
下面的架构分析进一步说明这些条件，也审视原搜索策略本身的局限。
本节只做源码与候选集合审查，没有修改 compiler 分支。

`BLOCK_SUB` 表示一次向量计算使用的块大小，属于编译期参数；`BLOCK` 表示一个 program
负责的逻辑范围，在当前原生 codegen 中作为运行时参数。一个 program 可以依次处理多个 `BLOCK_SUB`。
例如 `XBLOCK_SUB=2, XBLOCK=8` 是每次处理 2 行、一个 program 连续处理 4 组；
改为 `XBLOCK=2` 可以复用同一编译变体，只改变 program 分工。
这里的“完整 R”指覆盖每个归约轴，不是改变 persistent reduction 分类，也不创建新 template。

### 规则一：单轴全归约补一个完整块

入口为 `runtime/triton_heuristics.py:4112` 的 `_triton_config_npu_index_legacy`。
必须同时满足：`is_reduction=True`、`is_persistent_reduction=False`、
`axis_names` 只有一个轴、该轴以 `r` 开头且属于 `tiling_axis`，并且
`next_power_of_2(size_hint) <= 16384`。
这里判断的是 codegen 后的轴数，不是 Python 张量 rank；融合、展平后的单归约轴也可能满足条件。

实现复制 `configs[0]`，只把 `R*BLOCK_SUB` 改为该二次幂值，再追加一个候选。
编译模式、multibuffer、warps 等继承种子配置；去重后可能没有新增编译。
`full_reduction` 的例子是补 `R0BLOCK_SUB=8192`，让 8192 个元素有机会在一个 R tile 内完成归约。

**该条件没有检查 Welford、A5、静态 shape、连续访存或 dtype。**
普通 sum/mean/max 等归约只要最终进入这个单轴、非 persistent 路径，也会经过这条规则；
具体算子是否走该路径仍取决于前端分解与 codegen。SIMD、SIMT_TEMPLATE、SIMT_ONLY 都没有被排除。
动态轴也可以使用 size hint 触发，此时该 tile 只覆盖 hint 或分组代表值，不能称为覆盖所有运行时 R。
`_triton_config_npu_index_grouped` 对每个可达 shape 分组调用 legacy 生成器，再跨组去重；
“最多一个”只约束一次 legacy 调用，不能直接作为所有动态 kernel 的总预算。
已枚举的单轴二次幂代表值在 FP32 下恰好与已有完整块重复，也说明触发不等于净新增。

### 规则二：向量 Welford 补少量完整 R × 行块

入口为 `runtime/triton_heuristics.py:4169`；外层要求非 persistent reduction，
并带有 `vectorized_welford_axis` 元数据。
这个标记由 `codegen/triton.py:1616::_select_vectorized_welford_axis` 产生。
对本规则涉及的非 persistent 路径，其前置条件是：

- `TORCHINDUCTOR_ENABLE_WELFORD=1`、Ascend950 路径、归约类型为 `welford_reduce`。
- 调度中其他归约也必须是 Welford；非归约轴是正的静态长度，归约轴长度也是静态整数。
- 单 R 轴时，所有依赖 R 的访问对 R 的地址导数必须为 1；strided R 保持原有路径。
- 有可向量化的外轴；选离归约轴最近的外轴作为行轴，并切换到 SIMD。

候选追加还要求：有 R 轴、最后一个 R 轴在 `low_dims` 中、全部 R 轴都参与 tiling、行轴参与 split。
`low_dims` 是访存分析选出的低维轴集合；它通常依据 stride=1，但分析为空时还有退路，
不能把这个标记解释为全部多轴访问都严格连续。
多 R 轴路径没有单 R 路径中同样的逐访问导数检查，也没有把全部 R 展平成一个轴再选块。

先生成每个 R 轴向上取二次幂的完整块；如果原长度与之不同，且每个 R 长度都为
32 的整数倍或二次幂，再生成一组不 padding 的原长度块。这里的 32 是**元素数**，不是字节数。
对每组完整 R，枚举行块 1、2，且要求 `行块 × 各 R 块乘积 <= 16384`。
每种 tile 再搭配每 program 处理 1、4 个行块；其他 split 轴的 program 范围设为 1。
只继承 `configs[0]` 的编译选项，不再对新 tile 扩展 multibuffer/warps 的笛卡尔积。

因而当前原生静态路径每 kernel 最多追加 8 个调优候选、4 个独立编译变体。
行块限制、重复候选和现有配置去重会进一步减少它们；不是每个触发 kernel 都增加 4 个变体。

| 用例 | 补充的完整 R tiling | 净新增编译变体 |
| --- | --- | ---: |
| groupnorm | 行块 1；R 为 `16×1024` 或 `16×576`。行块 2 超过元素上限 | 2 |
| groupnorm_large | 行块 1/2；R 为 `32×256` | 2 |
| instancenorm | 行块 1/2；R 为 8192 或 6400 | 4 |
| full_reduction | 规则一的 R=8192 | 1 |
| tail_block | 行块 1/2；R 为 8192。8191 不满足原长度块的对齐规则 | 0，候选已存在 |

例如 InstanceNorm 的 6400 组产生 `(行块, R块)=(1,6400),(2,6400)`；
行块 2 又分别配 `XBLOCK=2,8`。它们共享 `2×6400` 的编译结果，
运行时比较每 program 做 1 组还是 4 组更快。

### 哪些方面通用，哪些方面还不合理

完整 R 规则依据轴、长度和布局，不按算子名或测试 shape 分支；独立 `var_mean`、
LayerNorm、GroupNorm、InstanceNorm 及其融合尾部，只要产生相同的 Welford 结构就可能受益。
它修补了已有筛选的偏向：`bounded` 优先保留 R tile 128..4096、各 R 轴均整除的候选，
从而可能排除完整 R。完整块能够减少 R 循环，并给统计与输出间的输入复用创造条件。
这些只是值得比较的收益机制；“已有搜索没有覆盖”本身不构成合理性证明。
必须进一步评估减少的工作是否超过更大 tile 带来的资源、流水和核间分工成本。

当前仍有以下需要处理的边界：

1. **单轴规则跨越了已验证范围。** 不同 reduction 的状态数、dtype、kernel type 和芯片资源不同，
   不能统一按 16384 个元素判断适用性。源码枚举确认，`SIMT_ONLY` 的 FP32 单轴 8192
   也会新增完整块，即 32 KB；而原 `TileGenerator.add_to_configs` 明确过滤超过 8 KB 的该模式 tile。
   追加发生在该过滤之后，绕过了已有约束。这是候选约束不一致的证据，不是已复现的设备执行错误。
2. **元素数不是 UB 或寄存器需求。** 两条规则均在 TileGenerator 生成之后直接追加，
   没有重新经过其 `valid_tile_numel` 等准入检查。向量规则也不评估 dtype、统计状态、
   融合表达式的临时量和实际 buffer 生命周期。此前 GN 的 `1×16×1024` 已实际编译失败，
   足以说明大小上限不能保证可编译；现有证据尚未把失败根因确定为 UB 溢出。
3. **不能假设旧候选始终保留。** `FAST_RUN_WITH_MAX_TILING_NUM` 取候选列表末尾 N 项；
   追加在末尾会替换原先参与比较的配置。本地枚举 InstanceNorm、N=1/2/4 时均确认旧变体被挤掉。
   deterministic reduction 路径还会跳过测速并选择最大 tile；新增大块可能直接改变最终选择。
4. **固定常数缺少成本判断。** 行块 1/2、program 分组 1/4、32 元素对齐、16384 元素上限
   是有界启发式，不是硬件合法性或收益的证明。比如 6400 padding 到 8192 增加 28% 元素，
   `16×576` padding 到 `16×1024` 增加 77.8%；当前没有比较 padding 比例与编译收益。
   对齐原长度也是候选许可条件，仍需后端支持和实际精度验证。
5. **其他 codegen/tuner 契约需要明确。** scalar 追加位于 `_remap_fallback_block_subs` 之后，
   对满足单轴条件且要求 no-linear remap 的元数据会重新引入 `_SUB` 键；
   这不是该 fallback 原本的 BLOCK 参数契约，需检查或排除，不能直接套用原生路径结论。
   FastA/成本模型也可能参与后续候选选择，本次枚举与计时不覆盖这些模式。

普通 pointwise、persistent reduction 不触发两条新增规则；combo 子 kernel 元数据走独立入口。
动态、混合归约、单轴 strided reduction 不满足向量规则的前置条件，但单轴全归约规则仍需单独判断。
“保留旧候选再 autotune”在默认路径可以降低运行退化的可能性，无法消除编译开销、
资源失败、测速误选及数值归约顺序变化，也不覆盖上面的快速截断和 deterministic 行为。

建议保留完整 R 的通用思路，先把单轴路径限制到具有明确静态边界、编译模式与合法性证据的范围，
新增 tile 统一经过设备、dtype、资源与参数契约检查，再按独立编译变体预算决定追加或替换。
不要把 sum/max 的潜在收益或其他芯片的适用性当作已验证结论。
后续验证应覆盖纯统计与融合输出、单/多 R、非二次幂与尾块、不同 dtype、大小边界，
并专门检查快速截断和 deterministic；动态、SIMT、no-linear 若继续纳入范围，也需各自的验证。

本地直接执行保留源码中的 TileGenerator 与候选函数，使用 Config/硬件属性替身，
两种策略下的五个实际 DSL 候选数均与远程审计一致；另做边界元数据枚举，
结果见 [候选范围审计](../../../../artifacts/welford-generic-five-cases/candidate-scope-audit.json)。
它证明的是候选生成行为，不证明每组人工元数据都能由前端产生，也不代替 NPU 编译、精度或性能验证。

## 从 A5 架构重新评价搜索策略（2026-12-04）

这里区分三层证据：公开架构规格用于解释成本来源；当前源码和生成 IR 用于判断机制是否存在；
实测只证明已测配置的结果。**现有结果支持“有条件地比较完整 R”，不足以支持当前常数和触发范围。**
本节没有新增设备实验，也没有修改 compiler 分支。

### 硬件执行粒度与 Triton tile 不是一回事

本次缓存记录的目标是 `Ascend950PR_9579`，获胜 kernel 均为 `mix_mode=aiv`、`parallel_mode=simd`。
应依据 950 的 SIMD 架构分析，不能直接套用 A2/A3 的归约指令特性，或 GPU 的 warp occupancy 模型。
Ascend C 的 [3510 架构规格][a5-arch]给出：矢量寄存器宽 256 B，UB 总容量 256 KB，
UB 对齐粒度 32 B；可用 UB 还受系统预留和编译选项影响。
SIMD 中数据经 UB 进入矢量寄存器计算，中间值能否留在寄存器取决于后端的融合和调度。

所以 FP32 一个矢量寄存器容纳 64 个元素，`R_BLOCK_SUB=8192` 是逻辑 tile，
不意味着硬件同时计算 8192 个元素。以连续 FP32 向量访问的工作量估算，它需要覆盖 128 个向量宽度；
这不是 128 cycle 的整 kernel 预测，还存在归约依赖、指令发射、同步和访存成本。
大 tile 也不必全部同时驻留寄存器；寄存器压力取决于内部切分、展开及存活值，不能仅凭 tile 大小确定。

纯向量 kernel 中，MTE2 负责搬入，Vector 负责计算，MTE3 负责搬出。
它们可以异步重叠，但必须有独立 buffer 和正确同步。[Double Buffer 说明][a5-double-buffer]
明确要求容纳两组缓冲区及临时数据，并指出数据过少、无法形成跨块流水时可能没有收益。
因此“块越大，搬运次数越少”与“块较小，搬运和计算更容易重叠”是需要共同比较的两个方向。

### 完整 R 的收益必须来自减少实际工作

记 `M` 为独立归约行数，`R` 为每行归约长度，`m` 为一次处理的行数，`r` 为 R tile 长度，
`K=ceil(R/r)` 为单 R 轴的分块数。多 R 轴时，应按各轴分块数的乘积计算 `K`。
完整 R 将 `K` 降为 1，但没有改变处理的有效输入元素总数 `M×R`。

它有两类可核查的收益来源：

1. **减少分块管理和统计合并。** 当前 `codegen/triton.py:4435` 的单 R 中心矩路径，
   每块先算 mean/M2，再将块结果合并到行统计；`K` 块有 `K-1` 次合并，包含依赖前一块的更新。
   完整 R 可以消除这些合并及外层循环、地址和部分同步工作。
   但一次大归约仍需处理整个 R，内部归约和中间结果管理成本不会消失。
   多 R 和普通 sum/max 的计算结构不同，不能统一按同一套 Welford 合并开销估算。
2. **让统计与输出复用输入。** 归一化的输出依赖整行统计；若分块统计后输入已被覆盖，
   输出阶段必须重读输入。完整行能留在片上时，可以避免这次读取。
   最终 InstanceNorm 的 `.ttadapter` 中，一次 `memref.copy` 搬入 `2×6400` FP32，
   后续两个 `linalg.reduce` 和归一化输出共用这份输入；GroupNorm 的主输入也有同样的复用结构。
   这比“完整 R 获胜了”更直接地说明优化机制。

以无 affine 的 FP32 归一化为例，忽略少量统计输出，原先“输入读两次、输出写一次”对应
`12×M×R` 字节；输入复用后是 `8×M×R` 字节。**只由这项变化产生的理想流量收益是 1.5 倍，
不能据此把整个性能提升解释为两倍带宽收益。** 这是逻辑搬运量模型；L2 命中、流水重叠和后端物化
都会影响实际 HBM 流量与时间，当前中间 IR 也不等同于最终机器码的带宽测量。

`full_reduction` 只输出统计，分块版本也只需读输入一遍，没有上述输出重读收益。
为它加入完整 R 的依据应是减少循环、状态更新和归约中间工作，而不是复用归一化输入。
这也说明为什么只判断“单 R、长度不超过 16384”不足以覆盖所有 sum/max/var_mean。

### 16384 元素不是资源模型，原搜索的模型也过粗

更合理的 UB 条件是：

```text
U_peak = max_t Σ(时刻 t 同时存活的物理 buffer 的对齐后字节数) + 额外 workspace
U_peak <= 当前编译模式的可用 UB
```

其中物理 buffer 数量受输入/输出复用、临时值生命周期、dtype、FP32 累加、double buffer 等影响。
不能直接把 IR 中所有 SSA tensor 的大小相加，后端可能融合、原位复用或将它们保留在寄存器中。

例如 16384 个 FP32 仅一份数据就占 64 KiB；如果实现恰好需要四份同时存活的同尺寸 UB buffer，
已占满名义 256 KiB，尚未考虑预留和归约临时空间。
这只是说明固定元素上限缺少必要信息，不是在断言本次 kernel 实际用了四份 buffer。
反过来，生命周期短、复用好的实现可能容纳更大 tile，固定 16384 也可能过于保守。
FP16 输入但 FP32 中间统计的情形，更不能只按输入元素字节数估算。

当前源码存在两层近似：

- 原 `TileGenerator.__init__` 把 UB 容量除以输入指针数和一个 dtype 的字节数，
  输入指针数最多按 3 计；`valid_tile_numel` 只比较这个元素阈值。
  它没有完整表达融合尾部、输出、累加状态及真实生命周期，所以原搜索也不是精确资源模型。
- 新追加规则绕过上述准入，直接使用 `m×r<=16384`，更不能从“沿用一个元素上限”推导出资源安全。
  此前 GN 的 padded 完整块编译失败；现有日志不足以将根因认定为 UB 溢出。

获胜缓存中 `required_ub_bits=0`，但 `.ttadapter` 明确有本地 buffer 分配。
因此这个字段在当前产物里不能作为真实 UB 占用的测量值，也不能据此宣称“大块还有充足 UB 余量”。

### 还必须同时比较流水与核间分工

对足够多的数据块，搬入/计算/搬出串行的时间近似为各阶段时间之和；理想重叠时，
稳定阶段的间隔受最慢阶段限制，还需加首尾启动、排空和依赖成本。
这是一个判断方向的流水模型，不是用 PMU 活跃时间直接相减或相加的公式。
完整 R 若占用过多 UB，可能使双缓冲无法成立；较小 R 即使多一些合并，也可能因重叠更好而获胜。
完整 R 也可以跨行形成流水，所以不能反过来说完整 R 必然没有重叠。

原生成器的 `tune_multibuffer` 会扩展 False/True；新增完整块只继承 `configs[0]` 的选项。
本次种子为 False。这样控制了编译量，但没有系统比较“完整 R + 单缓冲”与
“较小 R + 双缓冲”的资源和时间，不能把当前搜索称为完整的 NPU 流水优化。

再记 `g` 为一个 program 顺序处理的行块数，单 program 的行范围是 `B=m×g`。
单外轴的逻辑 program 数 `P=ceil(M/B)`；多外轴应取各 split 轴 `ceil(size/B)` 的乘积。
设备本次有 56 个 AIV。逻辑 program 多于 56 不代表同时存在那么多物理核，也不代表配置非法。
本地 Triton-Ascend `driver.py` 的自动映射路径将物理 launch 数限制到核数，
实际 profiler 的 `Block Num` 也给出以下结果：

| 用例 | 独立行数 M | 获胜 m / g | 逻辑 P | profiler Block Num |
| --- | ---: | --- | ---: | ---: |
| groupnorm | 128，外轴 16×8 | 1 / 4 | 32 | 32 |
| groupnorm_large | 64，外轴 8×8 | 1 / 1 | 64 | 56 |
| instancenorm | 512 | 2 / 1 | 256 | 56 |
| full_reduction | 1 | 无行分组 | 1 | 1 |
| tail_block | 8192，外轴 2×4096 | 7 / 2 | 586 | 56 |

这里 `Block Num` 反映 launch 分工，不代表所有核始终满负荷。
本地 backend 源码为 `872fa1ed68`，用于说明自动映射机制，未证明与远程 wheel 逐行一致；
上表物理 launch 数以本次实际 profiler 为准。

`groupnorm_large` 的新增组合 `(m,g)=(1,1),(1,4),(2,1),(2,4)` 对应
`P=64,16,32,8`。固定 g=4 会在这个形状显著减少可以并行工作的核。
但 P 越大也不必越快：假设每个 program 等成本，简单静态分配的负载均衡比例为
`P / (56×ceil(P/56))`；P=64 与 P=32 在这个简化模型下都为约 57.1%。
真实差别还来自每 program 的工作量、行块内向量效率和调度成本。
GN 的实测赢家恰好只启动 32 块，说明也不能以“必须用满 56 核”作为硬过滤。

因此 g 应结合行数、物理核数和每 program 工作量选择；固定 1/4 没有普遍最优性。
`m=1/2` 对长 R 的意义是控制活跃数据并保留较多独立任务，不是 A5 天生只适合一行或两行。
对于短 R，更大的 m 可能摊薄调度和指令开销；对于长 R，单行已经跨越许多矢量宽度，
加第二行并不自动使单条向量指令的利用率翻倍。

### 对齐应按字节和真实 stride 判断，二次幂只是实现选择

A5 有固定宽度的向量和搬运对齐要求，这并不推出 tile 必须是二次幂。
后端能处理对齐原长度时，省掉 padding 有明确收益方向：6400 个 FP32 对应 100 个向量宽度，
8192 对应 128 个；576 对应 9 个，1024 对应 16 个。
这是需覆盖的逻辑向量范围，不能自动解释为相同比例的指令或 HBM 流量增长：
mask 能避免越界读取，编译器也可能消除无效计算。
是否选择二次幂还要看后端归约和布局实现，不能仅以“硬件喜欢二次幂”作解释。

现有 `size % 32 == 0` 检查的是元素数：FP32 对应 128 B，FP16 对应 64 B，
既不等于统一的 32 B 搬运粒度，也不等于统一的 256 B 矢量宽度。
它是本次后端可用形状的保守候选许可条件，尚不是从硬件推导出的通用对齐规则；
多 R 时对每个逻辑轴套相同条件，还没有区分连续内轴和外层 stride。

tail 的实际 FP32 行跨度为 `8191×4=32764` B，对 32 取余为 28。
即使第一行对齐，后续行起点的偏移依次是 `0,28,24,20,16,12,8,4,...`。
把 tile 扩到 8192 只改变本地块和 mask，**不会把输入行跨度变成 32768 B**。
相比之下，IN 的 6400 个 FP32 行跨度为 25600 B，同时对齐 32 B 和 256 B。
这能解释两者为什么不能仅按“R 大约 8K”使用同一收益假设；
现有证据仍不能将 tail 与 eager 的全部差距归因于非对齐搬运。

### 原搜索与新增搜索都应改为有成本依据的有限比较

原 PR 的 `bounded` 筛选偏好 R tile 128..4096 且整除所有 R 轴。
它减少 mask 和不同计数的处理，但没有权衡由此增加的循环与输入重读。
例如 R=6400 在二次幂候选中，最大可整除 R 的块只有 256，因此可能形成 25 次分块。
该选择有简化实现的动机，不能视为 NPU 最优性的保证。
原 `program_threshold` 对小 kernel 使用核数的 1/8、其他使用 1/2，也只是粗略约束。
**新增完整 R 证明了旧筛选有偏向，并没有证明新常数比旧常数具有普遍合理性。**

下一版应保留有限的竞争方案，用以下顺序收紧，而非扩大笛卡尔积：

1. **先判断合法性与资源。** 统一走编译模式、dtype、真实 stride、静态/动态边界和
   codegen 参数契约检查；资源估算考虑物理 buffer 的存活与复用，保留余量。
   单轴普通归约、SIMT、其他芯片不能自动继承本次 SIMD Welford 的结论。
2. **按收益机制选代表 tile。** 有统计后输入复用机会、完整行可容纳时，比较完整 R；
   同时保留适合流式搬运、能形成重叠的较小 R 方案。
   纯统计 kernel 则主要比较归约/循环成本，不能给它计入并不存在的输入重读收益。
   exact 与 padded 应结合后端支持和 padding 成本选择，不能无条件都编译。
3. **联合选择 m、g。** 根据资源、R 的向量工作量、M 和核数选少量代表点，检查尾部负载均衡；
   program 分组优先复用已有二进制，避免为了扩大行分工搜索重复编译。
4. **编译预算按去重后的变体计。** 限制总变体或替换预期较差的方案，保留原有可靠基线；
   不能只限制“新增最多四个”，也不能让快速截断因追加顺序丢掉基线。
   不将新候选自动引入 deterministic 的“最大 tile”选择路径。

这些是下一版设计准则，尚未实现或证明能选到所有 kernel 的最优配置。
泛化验证应控制变量覆盖 M/核数、短/长 R、对齐/非对齐、FP16/BF16/FP32、
纯统计/融合输出，以及单缓冲/双缓冲；用这些维度验证资源和时间判断，而非继续只增加归一化用例。

Inductor 适合负责语义、布局、融合复用机会和有限候选预算；Triton-Ascend/NPUIR 更适合负责
具体的寄存器分块、归约 lowering、临时 buffer 复用、mask 简化和 MTE/Vector 流水调度。
950 的[归约 API 说明][a5-reduction]明确区分 Memory 接口与 Reg 指令路径，前者可能引入
额外 VF 调用和 UB 中转。这说明后端降低归约调度和中转成本有架构依据，
但不能由此断言当前 `linalg.reduce` 已经走了较差的接口，仍需最终 lowering 证据。
这些方向都可在通用编译路径实现，无需手写算子或新增 template。

本节源码依据为保留提交的 `runtime/tile_generator.py:123,220,477`、
`runtime/triton_heuristics.py:4112,4139,4169`、`codegen/triton.py:4435` 和 `config.py:43`。
IR 路径与 SHA256 见[证据清单](../../../../artifacts/welford-generic-five-cases/evidence-manifest.json)；
launch 数取自原始目录 `runs/final-1/<case>-0-inductor/**/kernel_details.csv`。
清单中的 `<profiler-run>`、`<compile-run>` 为脱敏的运行目录占位符，文件身份通过 SHA256 核对。

[a5-arch]: https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_3510.html
[a5-double-buffer]: https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.html
[a5-reduction]: https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/Introduction.html

## 候选扩展对编译成本的影响（2026-12-04）

新增候选存在冷编译成本，不能只按运行性能评价。这里区分两个数量：
**调优候选**是需要比较运行速度的配置；**编译变体**是需要独立生成二进制的配置。
同一个 `BLOCK_SUB` 对应的二进制可以使用多个运行时 `BLOCK`，所以二者数量不同。
例如 InstanceNorm 的新策略有 14 个调优候选，但只需编译 6 个变体。

固定最终生成的五份 DSL，仅将 `_triton_config_npu_index_legacy` 分别替换为
PR 基线 `48d81c5666` 与保留版本 `384733b6be` 的实现，得到下表。
融合、codegen、数值算法及底层 compiler 都保持最终版本，以隔离候选策略的影响。

| 用例 | 调优候选：扩展前 → 后 | 编译变体：扩展前 → 后 | 编译任务数增幅 |
| --- | ---: | ---: | ---: |
| groupnorm | 12 → 16 | 10 → 12 | +20.0% |
| groupnorm_large | 178 → 182 | 58 → 60 | +3.4% |
| instancenorm | 6 → 14 | 2 → 6 | +200.0% |
| full_reduction | 20 → 21 | 20 → 21 | +5.0% |
| tail_block | 386 → 386 | 88 → 88 | 0% |

源码依据在保留版本 `torch_npu/_inductor/runtime/triton_heuristics.py`：

- `_triton_config_npu_index_legacy`：当前原生静态向量 Welford 只从一个种子配置扩展，最多两种完整 R、
  两种行块、两种运行时分组；合计最多新增 8 个候选、4 个编译变体，去重后可能更少。
  标量全归约每次 legacy 调用另加至多一个完整 R 变体。限制 `行块 × R 块 <= 16384` 是 tile 大小约束，
  并不代表编译耗时也有相同上限。
- `build_candidate_plan`、`strip_runtime_blocks_from_cfg`、`_precompile_variant_configs`：
  去掉运行时 BLOCK 与镜像 `split_blocks` 后建立编译键，只编译去重后的变体。
  `BLOCK_SUB` 与编译选项仍属于编译键；扩展它们会触发新的编译。
- `_precompile_configs_parallel_once`：提交线程池并等待全部任务，当前环境使用 32 个线程。
  等待时间取决于最慢任务、线程数和 CPU 竞争，不能把“多两个候选”换算为固定百分比。
  编译失败的候选也消耗时间，不能只数缓存中成功产生的二进制。
- `cached_autotune`、`autotune_to_one_config`：命中有效的最优配置缓存后，候选收敛到一个；
  候选集合变化会改变 `configs_hash`，旧调优结果不保证复用。
  `.best_config` 中的 `time_taken_ms` 可能只包含主进程预编译与调优，不是整个异步冷编译时间。

这张表也不同于“整个优化分支相对原 PR”的总编译量。原 PR 的两个 GroupNorm 各有两个 kernel；
对原 DSL 枚举得到总编译变体分别为 `6+136=142`、`14+216=230`，最终融合后分别为 12、60。
这支持融合减少总编译任务的结论，但尚不能按任务数比例宣称端到端编译时间降低相同比例。

### 两轮后端冷编译结果

[逐轮结果](../../../../artifacts/welford-generic-five-cases/compile-cost-rounds.csv)与
[汇总及证据哈希](../../../../artifacts/welford-generic-five-cases/compile-cost.json)。单位均为秒。
“新增任务累计耗时”只对扩展后新增的编译任务求和，再取两轮平均；包含编译失败的任务。
并行任务的时间会重叠，该列不是用户等待时间，也不是 CPU 时间或实测串行编译时间。

| 用例 | 扩展前均值 | 扩展后均值 | 两轮范围：前 / 后 | 新增任务累计耗时 |
| --- | ---: | ---: | --- | ---: |
| groupnorm | 6.59 | 6.57 | 6.50–6.67 / 6.56–6.58 | 9.12 |
| groupnorm_large | 19.61 | 24.33 | 18.01–21.21 / 24.13–24.53 | 14.40 |
| instancenorm | 6.57 | 4.36 | 3.84–9.30 / 4.24–4.49 | 15.70 |
| full_reduction | 5.88 | 9.13 | 5.65–6.12 / 5.08–13.17 | 5.29 |
| tail_block | 21.12 | 20.28 | 18.29–23.94 / 19.55–21.01 | 0.00 |

GroupNorm_large 两轮配对分别增加 6.12、3.32 秒；仅多两个编译变体也可能增加数秒等待。
InstanceNorm 首轮为 3.84→4.49 秒，但第二轮基线升到 9.30 秒；不能据均值下降宣称新增候选使编译变快。
full reduction 第二轮扩展后为 13.17 秒，波动同样明显。tail 的配置集合完全相同，
两轮配对仍分别相差 −2.92、+1.26 秒，因此这批结果不足以估计稳定的编译增幅百分比。
审计结束时系统 1 分钟 load average 超过 1000、逻辑 CPU 数为 256；
load average 包含可运行及不可中断等待任务，不等于 CPU 利用率，也不能重建每个样本的资源占用。

GroupNorm 新增的 padding 配置 `1×16×1024` 两轮编译均失败，各消耗约 3 秒；
`1×16×576` 成功并包含已验证的性能获胜配置。失败候选并非没有编译成本。
这五项合计增加 9 个独立编译变体（178→187）；新增任务累计耗时的两轮均值合计约 44.5 秒，
各项并行等待的增量不能由此直接相加推导整模型的冷启动。

### 测量方法与适用边界

[audit_welford_compile_cost.py](../../../../scripts/tests/welford/audit_welford_compile_cost.py)
逐 worker 使用新的 Triton/Inductor 缓存，对 `precompile(warm_cache_only=True)` 计时，
并记录每个实际编译任务，包括失败任务。两轮交换策略顺序；固定 DSL 哈希、compiler overlay、
32 路并行与 Ascend950PR_9579 目标。该测量不包含 Python 导入、图捕获、AOT、codegen、
启动器加载及 NPU 上的 autotune，不应标为完整 `torch.compile` 首次调用时间。

设备出现告警及属性查询等待后，编译对照复用既有 profiler 记录的 AIC=28、AIV=56；
脚本检查它与 DSL 中记录的 AIV=56 一致，仅替换核数查询，保持编译输入与选项不变。
此模式不启动 NPU kernel。完整调优成本未完成可靠对照，不能把这部分额外开销当成零。
冷缓存指 Triton/Inductor 产物缓存为空，并未清空系统文件缓存，也未独占服务器 CPU。

### 后续候选策略

优先在固定的独立编译变体预算内改进选型：完整 R 候选进入时，评估能否替换冗余、
循环次数过多或明显受资源限制的旧候选；在同一变体内调整运行时 program 分组，保留编译共享。
资源预测必须保守，不能仅凭 tile 元素数断定 UB 是否溢出，也不能在没有运行证据时删掉整类候选。
InstanceNorm 的 `2×6400` 有明确运行收益，应优先保留并验证是否可以减少其他配置。
tail 的候选策略在此次扩展中没有增加编译任务，后续仍优先检查归约与搬运实现，避免继续无界扩展搜索。

还需避免把单 kernel 的 32 路并行结果直接推广到整模型：
`config.py::_obtain_precompile_thread_num` 当前使用 `max(cpu_count // max(compile_threads, 2), 32)`，
每个编译进程有自己的线程池。多个 kernel 同时编译时，共享 CPU 与内存会影响总耗时。
调小或调大线程数是否有收益，需要在实际模型并发下测量，不能由单 kernel 的时间推导。

候选压缩还需同时验证五项性能、精度与冷编译时间；本次只补充编译成本分析，未据此修改保留的 compiler 分支。

## Final 基线

[可下载结果表](../../../../artifacts/welford-generic-five-cases/final-baseline.csv)。单位 µs。
设备时间为每种 OP 的 `Total Time(us)` 之和除以 10 次有效 forward。

| 用例 | A5 eager | A5 Inductor | 性能比 | 95% 对应耗时上限 | Inductor 需降低耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| groupnorm | 7.133 | 12.175 | 58.59% | 7.508 | 38.33% |
| groupnorm_large | 6.029 | 7.667 | 78.65% | 6.346 | 17.23% |
| instancenorm | 16.080 | 20.794 | 77.33% | 16.926 | 18.60% |
| full_reduction | 2.368 | 3.010 | 78.67% | 2.493 | 17.19% |
| tail_block | 375.037 | 495.057 | 75.76% | 394.776 | 20.26% |

CSV 汇总时间已四舍五入，因此重算比值可能与原表末位有差异。
L20 五项分别达到 eager 的 148.61%、268.14%、181.06%、226.18%、158.91%；
只能说明该端编译路径有收益，不能把两种硬件的绝对耗时或 eager 实现直接横比。

## 逐项生成代码证据

M 表示独立统计组数，R 表示每组归约长度。tile 表示一次处理的数据块，mask 表示屏蔽无效元素。
例如 R=6400、R tile=256 需要 25 轮；tile=8192 可一轮完成，但必须屏蔽 1792 个无效元素。
TTIR 是 Triton 优化后的中间表示，`ttadapter` 是转换到 NPU 编译器接口的中间表示；
UB 是片内临时存储。CSE 指消除相同表达式，例如地址、mask 和值都相同时复用一次读取。
PMU 的 MTE2/MTE3 反映搬入/搬出管线活动，向量时间反映向量计算管线活动。

### GroupNorm 两项：统计与输出之间存在 kernel 边界

`groupnorm` 输入 `(16,128,24,24)`，8 groups，M=128、R=9216。
`groupnorm_large` 输入 `(8,256,16,16)`，8 groups，M=64、R=8192。
eager 均为一个 `GroupNormSilu` kernel，名字不意味着本用例启用了 SiLU。
Inductor 为 `triton_red_fused_native_group_norm_0` 和 `triton_poi_fused_native_group_norm_1`。
前者分别占 6.9954 / 3.9503 µs，后者占 5.1794 / 3.7163 µs。

`Final/A5` 的 `model__4`、`model__5` 中，统计 kernel 写 mean/M2，pointwise 再读取统计量、原输入和 affine。
`ir_pre_fusion.txt` 中统计迭代域为 `((16,8),(16,576))`，输出为 `((16,128,24,24),1)`；
输出统计量索引含 `channel // 16`。这提示应检查 view 前后迭代域对齐与融合兼容性。
现阶段不能把全部差距归为 launch，也不能声称融合会将主输入读取次数减半。

### InstanceNorm：单 kernel 的分块与归约成本

输入 `(8,64,80,80)`，M=512、R=6400。
eager 的 `BatchNormV3` 为 10.4379 µs，4 次 Fill 合计 5.6418 µs。
Inductor 已融合为单个 kernel，20.7943 µs；减少 kernel 数量本身未带来优势。
DSL 中统计与归一化分别有一个 R 循环，输入有两处 `tl.load`。

当前 PR 的 `runtime/triton_heuristics.py` 在存在 bounded 候选时只保留
R tile 128..4096、行 tile 1..16、且整除每个 R 轴的组合。
R=6400 的二次幂整除候选最大为 256，可能排除更少循环的大 tile。
这是候选空间限制的源码事实；实际收益需固定生成策略、记录获胜 tile 后验证。

### 全归约：小任务的 kernel 内开销

输入 `(2,4096)`，M=1、R=8192，只读 32 KiB 并输出两个 FP32 标量。
eager 为一个 ReduceVar，2.3675 µs；Inductor 为一个归约 kernel，3.0102 µs。
`ir.py::num_splits` 对 Welford 禁止分割，生成程序在一个 program 内循环归约。
并行拆分会增加合并 kernel；小 R 是否受益必须实测，不能直接照搬大归约的 split 策略。

### 尾块：非整除 mask、统计状态与非对齐行访问

输入 `(2,4096,8191)`，M=8192、R=8191，FP32，`10000 + randn`。
eager LayerNormV4 为 375.0374 µs，Inductor 单 kernel 为 495.0570 µs。
DSL 的统计循环维护逐 lane mean/M2/count，随后读取输入做 affine；尾部元素需要 mask。
8191 的行 stride 也不同于 8192，不能把差距全部归为最后一个无效元素。

本次 PR 已有中心矩合并和部分 rsqrt 外提，不重复列为待实现收益。
候选包括静态有效计数、减少循环状态、满 R tile 与行 tile 联合搜索，以及低层非对齐访存。
任何候选必须保留大均值、小方差的稳定性。全量输出需与同输入 eager 和分块 CPU FP64 参考比较。

## 各编译层的优化责任

下面区分已落地的上层规则和待独立验证的底层候选。相关代码入口：

| 入口 | 本次关注点 |
| --- | --- |
| [choices.py::_reindex_welford_epilogue](https://gitcode.com/luqichao/pytorch_new/blob/384733b6bedf8fd99ea92951b597f4b4565f362c/torch_npu/_inductor/choices.py#L67) | 对齐静态 view 后重新检查依赖 |
| [scheduling.py::group_fn/can_fuse](https://gitcode.com/luqichao/pytorch_new/blob/384733b6bedf8fd99ea92951b597f4b4565f362c/torch_npu/_inductor/codegen/scheduling.py#L223) | 范围类型一致性、归约与输出融合许可 |
| [triton_heuristics.py::_triton_config_npu_index_legacy](https://gitcode.com/luqichao/pytorch_new/blob/384733b6bedf8fd99ea92951b597f4b4565f362c/torch_npu/_inductor/runtime/triton_heuristics.py#L4039) | 完整 R、行 tile、每 program 行块候选 |
| [triton.py::codegen_static_numels/welford_reduce/codegen_body](https://gitcode.com/luqichao/pytorch_new/blob/384733b6bedf8fd99ea92951b597f4b4565f362c/torch_npu/_inductor/codegen/triton.py#L2708) | 静态边界、有效 count、中心矩与短循环 |
| [triton_helpers.py::welford](https://gitcode.com/luqichao/pytorch_new/blob/384733b6bedf8fd99ea92951b597f4b4565f362c/torch_npu/_inductor/runtime/triton_helpers.py#L131) | 当前三次单输入 reduce 的 fallback |
| `triton-ascend/third_party/ascend/lib/TritonToLinalg/TritonOpConverter.cpp` | 多状态 reduce 的低层表达能力 |

### Inductor：迭代域、tile 搜索与可证明的静态信息

GroupNorm 的 fusion 日志已确认 `memory deps did not match`，仅调整后端 tiling 许可不能修复。
统计量写 `8*d0+d1`，消费端读 `8*d0+(d1//16)`，需要先重建共同迭代域再执行依赖合法性检查。
该规则可以覆盖“归约 + view + 广播输出”的静态图，不需要专用算子分解或 template。
实验中还确认 `LoopBody.reindex_iter_loops` 返回 tuple 范围，而 NPU `group_fn` 仅对 list 包装
`NumelList`。前者按 tuple 比较，后者按元素乘积比较，导致对齐后仍报 `nodes numel incompatibility`。
已统一这两种范围的乘积语义，并保留普通依赖合法性检查；不同统计组之间的读不能因此变成本地读。

新 PR 同卡基线的 InstanceNorm 获胜配置为 `X0BLOCK_SUB=16,R1BLOCK_SUB=256`，
TTIR 明确执行 25 个统计 tile，随后再执行 25 个输出 tile。
tail 的配置为 `X1BLOCK_SUB=5,R2BLOCK_SUB=1024`，统计与输出各 8 轮。
full reduction 的 `R0BLOCK_SUB=1024`，单 program 8 轮。
因此完整 R 块、行块大小与每个 program 的行数应共同进入搜索，而非只偏好整除候选。

### Triton-Ascend：循环简化与 Welford 归约表达

tail 的获胜 TTIR 在 R 循环中携带三个 `tensor<5x1024xf32>` 状态，
保留 `arith.divf`、逐 lane 首样本选择及最终 count 归约。
对于静态 R，可以分析每条 lane 的有效次数，并使 reciprocal 先以标量计算再广播。
这需要区分尾部 lane 和整块 lane，且不能删除语义 mask；未知数据相关 mask 不适用。
Inductor 可提供证明信息，Triton 可在循环与常量分析中消除此类冗余。

`torch_npu/_inductor/runtime/triton_helpers.py::welford` 将状态合并拆为三个单输入规约。
本地 Triton-Ascend `872fa1ed68` 的 `TritonOpConverter.cpp::convertToTargetOpExtended`
对多于两个操作数的 reduce 只有静态 rank-1 标量循环退路，不能视为高效多状态向量归约。
通用的多状态树形归约支持值得由 Triton-Ascend 与 NPUIR 联合处理；
本地源码版本未证明等同于远程 wheel，当前没有构建或测量其性能收益。
这主要服务于仍需 Welford fallback 的场景；已经改成每块中心矩的路径，不应把剩余差距继续归为
三个逐 lane Welford 状态。底层优化的优先级要以最终获胜 IR 为准。

### NPUIR：向量归约、buffer 复用与传输重叠

`Final` PMU 中 tail 的 eager/compiled 向量活动时间分别为 105.531/290.099 µs，
MTE2 分别为 365.207/298.075 µs；compiled 总耗时仍更长。
InstanceNorm compiled 向量时间 11.752 µs，MTE2 10.743 µs，eager 的 BatchNorm 主 kernel
对应为 6.560/3.822 µs。它们支持继续检查小块归约和重复搬运，不能单凭该表认定 HBM 已满。
PMU 管线可重叠，时间不能相加成总耗时。
`ttadapter` 的 `memref.alloc` 也不等于最终 UB 物理分配，不能仅按这些张量大小相加推算 UB 峰值。

NPUIR 候选包括中心矩计算与 reduce 的融合、静态完整 tile 下前后输入 buffer 的复用、
mask/非对齐行传输降低，以及输出搬运与下一块读取的 multibuffer 调度。
要用同一 DSL、相同 tile 和编译选项对照低层 IR 才能归因；目前这些是有上层 IR 依据的候选。
已获得的完整 R InstanceNorm `ttadapter` 中，统计和输出共用一次输入 `memref.copy`，
说明这种情况下现有后端已经完成输入复用，不能再把它作为尚未实现的收益。
但同一 IR 仍构造 6400 个 1 加 padding 0 的 count 张量并 reduce；
由静态有效长度直接得到 count，是更具体的常量折叠机会。

tail 的中心矩候选获胜 tile 为 `2×4096` 时，`ttadapter` 已把统计阶段的两块展开，
但输出阶段仍保留 2 次循环：统计输入搬运两次，随后输出阶段再次搬运两次。
后一个循环还使用动态长度的 `subview` 来处理 4095 个有效元素。
可先在 Inductor 暴露短静态循环，再观察 Triton 的 CSE 和 NPUIR 的 buffer 复用；
如果保留两块输入导致 UB 压力上升，应在相同 tile 下比较 compiler 的内存分配与搬运调度。
这是具体的上下层协作切入点，不能由“减少循环次数”直接推导出性能一定提升。

## tail 的剩余差距与分层优先级

最终 tail 的 TTIR 保留首块统计，以及 `1..4` 的剩余统计循环；输出阶段四块已经展开。
第一块输入可复用，后续块仍有重新读取。行块为 7，8192 行不能整除，因此还有行尾 mask；
每行 8191 个元素导致末块只有 2047 个有效元素。静态 shape 并不等于所有 tile 都可去除 mask。

[同卡 tail PMU 汇总](../../../../artifacts/welford-generic-five-cases/tail-pmu.csv)如下，单位 µs。
新结果是 30 次调用均值，PR 基线为 10 次；管线活动时间可重叠。

| 路径 | 总时间 | 向量活动 | 标量活动 | MTE2 | MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 当前 PR 基线 compiled | 500.310 | 299.453 | 83.086 | 300.946 | 146.981 |
| 保留改动 compiled | 473.666 | 259.738 | 31.821 | 235.858 | 75.387 |
| 同轮 eager | 375.419 | 105.079 | 62.676 | 365.196 | 265.946 |

新代码已减少标量和搬运活动，向量活动仍明显高于 eager，且各管线活动占总时间的比例不同。
这支持检查归约实现和搬运调度；无法仅凭这些数字认定 HBM 已饱和，或计算精确的管线等待时间。

| 优先级 | 负责层 | 下一项可验证工作 | 验证方式 |
| --- | --- | --- | --- |
| P0 | Triton-Ascend + NPUIR | 在固定 `7×2048` 等配置上检查中心矩、广播、平方与 reduce 的融合，以及输出阶段重复搬运 | 固定 DSL、tile、输入和编译选项，只改变编译器；比较最终 IR、PMU 与全量 FP64 误差 |
| P0 | NPUIR | 非对齐 `stride=8191` 和末块 2047 的搬运；片内 buffer 生命周期、输入/输出传输重叠 | 对比完整块与尾块的 DMA lowering、实际 UB 分配和同步；保持统计数值算法一致 |
| P1 | Inductor | 完整 R、分块 R、行块与 program 行数联合选型；把实测资源约束用于候选筛选 | 通过通用候选搜索验证，避免只为 8191 固定一个配置；保留其他形状回归 |
| P1 | Triton-Ascend | 常量 count 归约折叠、已知 program 范围和短循环传播 | full reduction 已暴露 count 机会；mask、动态长度和未知间接索引需保留正确语义 |
| P2 | Triton-Ascend + NPUIR | 高效多状态树形 reduce | 服务仍走三状态 fallback 的场景；不把它当作最终 tail 中心矩路径的直接收益 |

更激进的剩余统计循环展开实验 `714d4bb3c8` 没有改善 tail，并使两个定向用例走到
测试明确禁止的 no-linear fallback，已撤回。当前分支未保留这项实验。

## 验证与复现

当前 PR head 的独立同卡基线见
[pr-head-baseline.csv](../../../../artifacts/welford-generic-five-cases/pr-head-baseline.csv)。
五项均已与 eager 比较通过，tail 的 compiled/eager 也分别通过全量 CPU FP64 参考。
它与 Final 使用不同批次，尤其 full reduction eager 从 2.368 变为 2.914 µs，不能混合作为配对结果。

前四项与 eager 的比较全部通过，使用 `atol=1e-5, rtol=1e-4`。
tail 为大偏移压力输入，使用 `atol=5e-3, rtol=1e-3`；compiled/eager 最大绝对差为 0.000817，
compiled/CPU FP64 为 0.000602，eager/CPU FP64 为 0.000560，所有输出不匹配数和非有限数均为 0。
CPU 参考对完整 8192×8191 输出按 128 行分块计算，未抽样；精度比较不计入性能时间。

`test/_inductor/test_looped_welford_codegen.py` 的验证范围见
[验证结果](../../../../artifacts/welford-generic-five-cases/validation.json)：

- `f806b5c9dc`：`view_affine_epilogue`、`full_reduction_offset`、
  `contiguous_reduction_and_row_tails`、`affine_epilogue_and_independent_norms`，4 passed。
  包括两个非目标 view 因子分解、8192/8201/16384 等归约长度、奇数行和独立统计量。
- view 融合规则在 `bab7a06220` 另跑 `view_epilogue_with_shifted_statistics` 反例，
  连同上述四项共 5 passed，避免误将其他统计组的数据当作当前组。
- 本地对所有修改的 Python 文件执行语法编译、`git diff --check`；远程最终 checkout 已回到保留提交。

验证只覆盖本次五个性能用例和相关 codegen 回归，尚未做 TorchBench 或动态形状的全面验证。
调用方式见 [脚本 README](../../../../scripts/tests/welford/README.md#pr-分支通用优化对照)。
原始证据位于 `<workspace>/tmp/welford/generic-study-20261203/`，包括 `runs/baseline`、
`runs/final-1`、`regression-final.log` 与 XML；正式结果和哈希留在本仓 artifacts。
