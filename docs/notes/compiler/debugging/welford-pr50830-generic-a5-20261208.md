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

## 三个通用优化

### 静态取模索引的无进位拆分

`codegen/ir.py` 的 `analyze_modular_expression` 原先会把带 `free_symbols` 属性的 SymPy 整数
送入符号分支。QCV3 中 `(x2 + 8*y1) % 8192` 的各项余数上界之和是 8191，原分支仍拒绝拆分，
导致归一化的逐元素 kernel 保留多维索引和循环结构。

对除数为 1、模数和轴长为正静态整数、各项为非负系数乘轴符号的表达式，先比较数值上界。
例如 `x2 ∈ [0, 7]` 时，`8*y1 % 8192` 最大为 8184，两项相加最多 8191，拆分等价。
若 `x2` 可以取 8，和值可到 8192，需要原取模。边界测试覆盖这两种情况。 [提交 `f37e93c4c2`][modulo]

QCV3 的生成代码由 `Z0BLOCK` 控制的多维循环改用 `xindex` 一维索引。
仿射权重的地址从 `(x2 + 8*y1) % 8192` 化为 `x3 % 8192`，输出以 `x3` 直接寻址。
单独应用此改动时，逐元素 kernel 从 3728.36 µs 降到 3066.79 µs，两版获选 `compile_mode` 均为
`simt_only`。同输入编译输出的三个张量逐元素一致。

### 多轴 Welford 并行分配相邻行

`codegen/triton.py` 的 `_select_vectorized_welford_axis` 选择最靠近规约轴的可向量化外轴。
对静态、非 persistent 的 Welford，取消向网格添加该轴时的单规约轴限制。
非 persistent 路径仍要求 Welford 启用、Ascend950、各轴静态且调度中的规约类型均为 Welford。
行轴尚未用于网格且现有网格轴少于 3 个时，将该轴加入切分。
`BLOCK` 是一个 program 分到的范围，`BLOCK_SUB` 是其中一次向量计算处理的 tile。
把行轴加入网格后，同一外轴的数据可由多个 program 分担。 [提交 `3f753afcba`][grid]

QCV3 的中间张量由 `(512, 1024, 80, 8)` 换轴成 `(512, 80, 1024, 8)`，第二次 LayerNorm
沿最后两个轴规约，宽度为 8192。旧获选配置仅在 `Y0` 上切分，`Y0BLOCK=16`，`X1` 在 program 内循环。
加入网格后获选 `Y0BLOCK=1, X1BLOCK=8, X1BLOCK_SUB=2`，单个规约 tile 为 `1024×8`。
第二段规约定向实测为 1600.77 µs，整图相对 eager 快 4.79%。ModelE1 381 的最终 Inductor
前向由 1480.96 µs 降到 1196.89 µs。13 项 Welford codegen 测试通过。

### 用设备 kernel 耗时给调优候选排序

生成代码为向量化 Welford 发出 `prefer_device_timing=True`。
`runtime/triton_heuristics.py` 的 `_benchmark_kernel_funcs_batch` 复用批量计时路径。
已预加载 `libmspti.so` 时优先用 MSPTI，其余情况走 NPU profiler。候选数与计时条数不匹配时按
fallback 路径继续，在调用方已开启 profiler 时使用原有计时器。 [提交 `b451d15614`][timing]

完整规约 tile 和不同 program 分组已有可用候选。设备计时让这类候选按实际 kernel 时间比较。
最终复测中 V316 单路 5184 从 +16.61% 降到 +2.43%，双路 5184 从 +9.36% 降到 −0.62%，
DJW 三路从 +9.85% 降到 −5.00%，DJW 四路从 +6.86% 降到 +0.31%，CVR stack 54 从 +15.09% 降到 −11.10%。
`DJW multi5` 的获选配置在复测间变化，说明单次调优还存在选型波动。
本轮数据衡量预热后的前向耗时，设备计时的调优成本未单列测量。 [逐项时间][results]

## 最终同卡结果

QCV3 的三个 kernel 可分别对应第一段统计、重算归一化的逐元素阶段、第二段规约。
前后完整运行的设备耗时如下，单位为 µs。逐元素与第二段规约贡献了大部分收益。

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
  torch_npu 2.13.0+git38817dc，Triton-Ascend 3.6.0。全量和定向整图均用物理卡 2，容器内重映射为逻辑卡 0。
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
[modulo]: https://gitcode.com/luqichao/pytorch_new/commit/f37e93c4c291ba32dc02d085ef8f40e230957ad3
[grid]: https://gitcode.com/luqichao/pytorch_new/commit/3f753afcba13739ef8f2a2837dccf249db993e67
[timing]: https://gitcode.com/luqichao/pytorch_new/commit/b451d156140e417c50193f6b1b69836fb7e392c5
