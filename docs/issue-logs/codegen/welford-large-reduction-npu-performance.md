---
title: A5 大规约 Norm 的 Welford 性能、计时漏计与精度问题
---

# A5 大规约 Norm 的 Welford 性能、计时漏计与精度问题

A5 的目标是 **10 项 Welford 开启路径全部通过精度，且每个 forward 的设备耗时 ≤ 同轮 eager**。
RMSNorm 退出本轮 Welford 分析。开关对照若出现劣化，要么定位到具体 kernel，要么用固定配置复测
隔离算术、tile 或编译参数变化。`tail_block` 先修正确性，再比较性能。

当前 **1 项达到耗时目标，8 项精度通过且慢于 eager，1 项精度阻塞**。
两项 BatchNorm 开启后都更快，仍需要缩短通道规约和输出路径。
`full_reduction` 的跨 program 拆分已生效，剩余瓶颈是部分统计。
普通 GroupNorm 的统计 kernel 单独就超过完整 eager。优化优先级和复测方法见[实验顺序](#npu-capability-gaps)。

## 10 项实测与耗时预算

M 为独立统计组数，R 为每组的规约长度。所有时间均为 μs/forward。
“需减少”以开启轮的 eager 为基线，负值表示已有余量。“开减关”是两条 Inductor 路径的实测差值。

| 用例 | M / R | Welford 开 | 同轮 eager | Welford 关 | 关闭轮 eager | 需减少 | 开减关 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `layernorm` | 8192 / 8192 | 407.4946 | 374.3962 | 399.1026 | 374.9767 | 33.0984 | +8.3920 |
| `layernorm_large` | 8192 / 8192 | 405.1520 | 375.0285 | 399.8426 | 374.2437 | 30.1235 | +5.3094 |
| `batchnorm` | 64 / 100352 | 68.5623 | 29.3852 | 80.5577 | 29.5604 | 39.1771 | −11.9954 |
| `batchnorm_large` | 256 / 50176 | 123.2229 | 39.4920 | 135.5271 | 42.9141 | 83.7309 | −12.3042 |
| `groupnorm` | 128 / 12544 | 18.4626 | 7.6653 | 15.8523 | 8.0830 | 10.7973 | +2.6103 |
| `groupnorm_large` | 64 / 32768 | 21.4122 | 14.7108 | 17.7998 | 14.9331 | 6.7014 | +3.6124 |
| `instancenorm` | 512 / 6400 | 27.6395 | 17.3780 | 19.4183 | 16.8581 | 10.2615 | +8.2212 |
| `instancenorm_large` | 128 / 16384 | 14.9634 | 18.9752 | 13.4566 | 19.0954 | −4.0118 | +1.5068 |
| `full_reduction` | 1 / 8388608 | 42.1753 | 15.8452 | 31.0560 | 15.8833 | 26.3301 | +11.1193 |
| `tail_block` | 8192 / 8191 | 490.9977¹ | 376.3469 | 491.6757¹ | 376.7318 | 精度阻塞 | — |

¹ `tail_block` 的设备时间仅用于定位。开路径完整 FP64 校验失败。关路径也与 eager 的普通容差对比失败，
但两者各自通过显式压力容差下的 FP64 校验。其余 9 项的开关均通过普通容差。

两组数据分别采集。表中给出每轮 eager 作为运行条件的参考，例如 `batchnorm_large` 的 eager 轮间相差
3.4221 μs。只有配对复测能确认接近波动范围的改动收益。验收用优化当轮的 eager，表内数值用于估算阶段预算。
`full_reduction` 取 11 月 30 日拆分复测，其余 9 项取 11 月 29 日归档表。
[基线归档](assets/welford-large-reduction/npu-perf-summary.csv) ·
[关闭归档](assets/welford-large-reduction/npu-control-summary.csv) ·
[逐 kernel 归档](assets/welford-large-reduction/npu-kernel-summary.csv) ·
[tiling 归档](assets/welford-large-reduction/npu-tiling-summary.csv) ·
[拆分复测](#npu-welford-split-result)

## 环境和计时口径

| 项目 | 实际值 |
| --- | --- |
| 设备 | 共享 Ascend950PR |
| Python / PyTorch | 3.11.15 / 2.13.0+cpu |
| PyTorch 提交 | `cf30153c4c131c8164ee7798e5022d810682e2cb` |
| torch_npu / Triton / CANN | 2.13.0.dev20261129 / 3.6.0 / 9.1.0 |
| 2026-11-29 基线 | torch_npu `1bfa5ec5192db1548e6fab6ac323fafaeebabc64`，核验脚本 `2366cb32` |
| 2026-11-30 全规约拆分 | `perf/welford-dev@260002f589` |
| compile / 输入 | Inductor 默认后端，固定 shape，连续 FP32，seed=0，仅 forward |
| 计时 | NPU activity，Level1，PipeUtilization，active=10，`sum(Total Time(us)) / 10` |

设备耗时是 profiler 的 kernel duration 之和，编译、预热、主机提交与同步等待在计时之外。
部分 `kernel_details.csv` 比活跃窗口多一条，按 `op_statistic.csv` 的 Count 与 Total 对齐。
已有原始产物均保存在仓库外。测试脚本提交 `361660c0` 已把日志、CSV、断言和核验结果统一到该口径。
[测试脚本说明](../../../scripts/tests/welford/README.md)

<a id="npu-eager-timing"></a>

### BatchNorm 和 InstanceNorm 的 eager 要计入重复 Fill

BatchNorm 的 eager 每轮实际执行两次 `Fill`、一次 `BatchNormV3`。
InstanceNorm 经 BatchNorm 路径执行四次 `Fill`、一次 `BatchNormV3`。
逐行明细的 Count 与 Total 已与汇总对齐。单算子的 `Total / Count` 是每次调用的均值，
计算每次 forward 的设备时间需要计入全部调用。

| 用例 | Fill 调用 / forward | Fill μs / forward | BatchNormV3 μs / forward | eager μs / forward |
| --- | ---: | ---: | ---: | ---: |
| `batchnorm` | 2 | 3.0764 | 26.3088 | 29.3852 |
| `batchnorm_large` | 2 | 3.8387 | 35.6533 | 39.4920 |
| `instancenorm` | 4 | 5.9955 | 11.3825 | 17.3780 |
| `instancenorm_large` | 4 | 6.2113 | 12.7639 | 18.9752 |

例如 `instancenorm_large` 的 eager 旧结果为 14.315 μs，计入 40 次 Fill 在 10 个 forward 的完整时间后为
18.9752 μs。它的 Welford Inductor 14.9634 μs 已经快于完整 eager。
[明细核对](assets/welford-large-reduction/npu-kernel-summary.csv)

<a id="npu-perf-attribution"></a>

## LayerNorm 两项｜先固定 R tile，再验证片上复用

两个 shape 为 `(4,2048,8192)` 和 `(2,4096,8192)`，M/R 相同。两侧各一个 kernel。
生成的 `triton_red_fused_native_layer_norm_0` 在 Welford 路径先读 x 做统计，再读 x 做归一化和仿射。
关闭时读 x 求均值、中心化平方差、归一化，共三遍。

- **`layernorm`。** 开启在 56 个 block 下用 `X1BLOCK_SUB=3, R2BLOCK_SUB=2048`，每行统计、输出合计 8 轮。
  关闭保持 56 个 block，选 `X1BLOCK_SUB=2, R2BLOCK_SUB=4096`，三遍合计 6 轮。
  开启多用 8.3920 μs，关路径自身也比其 eager 慢 24.1259 μs。首轮把
  `Y0BLOCK=Y0BLOCK_SUB=1, X1BLOCK=152, X1BLOCK_SUB=2` 固定，对开关各跑 `R2BLOCK_SUB=2048/4096`。
  这四组能分开看 R 循环次数和公式的影响。端到端需回收 33.0984 μs。
- **`layernorm_large`。** 同一组 tile 改变对应 54 个 block，开启多用 5.3094 μs，
  关闭仍比其 eager 慢 25.5989 μs。在同一 shape 上重复上述四组。随后把连续的 `(2,4096)`
  前导维展平为 8192 行做同义图对照，核对生成代码的 grid 和每个 program 的行数。
  这项需要回收 30.1235 μs，不能把两种分组的收益混到 R tile 对照里。

TTIR 中的 Welford 循环携带 mean、m2、weight，循环内有 `arith.divf`，结束后三次单输入规约。
开启和关闭的统计轮次、每个 tile 的行数同时变化，这两组差值只定位到融合 kernel 内部。
固定配置后检查统计与输出各自的输入加载，以及融合 kernel 的向量计时和总时长。
如果公共 tile 下主核仍离目标较远，保持 Welford 合并，试 `X1BLOCK_SUB=1, R2BLOCK_SUB=8192`
的单行驻留原型。一个 FP32 行占 32 KiB。统计后直接让 epilogue 使用同一份 x，
用编译 IR 核对输出环节是否仍有对 x 的第二次全局加载，再比较完整 kernel 的时间。
代码入口为 `torch_npu/_inductor/lowering.py:1020` 和 `codegen/triton.py:4197`。

## BatchNorm 两项｜保留 Welford，重做通道的规约划分

两项的开关对照都保持 `simt_only`、tile、multibuffer 与各自的 grid。
实际 `triton_red_fused__native_batch_norm_legit_0` 中，开启有统计和输出两遍 x，
关闭增加中心化平方差一遍。因此保留 Welford 已省 11.9954/12.3042 μs。
两项距 eager 的差值发生在这一个融合 kernel 内。Profiler 的 Block Num 与逻辑 program 数要分别核对。

输入地址为 `(n*C+c)*3136+s`。当前 DSL 由扁平 R 下标重建 `n=r//3136`、`s=r%3136`，
在一个空间平面内连续，跨 N 跳过其它通道。两项需要分别验证不同的调度。

- **`batchnorm`（N=32，C=64）。** `XBLOCK=2, R0_BLOCK=1024`，32 个 block，
  每组统计 98 轮，输出再 98 轮。eager 主核只需 26.3088 μs，完整目标是 29.3852 μs。
  原型按 `(c, n_tile)` 做 Welford 部分统计。保持 R tile=1024，先试每份 8 或 4 个 N 平面，
  即每通道分 4 或 8 份。每份统计降为 25 或 13 轮。
  单独合并该通道的 mean/m2/count，融合归一化输出或单独计时。三阶段之和需 ≤29.3852 μs。
  把合并及输出时间也计入，再判断更细的拆分是否划算。
- **`batchnorm_large`（N=16，C=256）。** `XBLOCK=1, R0_BLOCK=2048`，256 个逻辑 program，
  profiler 报 56 block，每组统计及输出各 25 轮。先保持一份统计和原输出循环，将统计循环改为
  外层按 N 计算平面基址，内层在同一平面加载 2048 和 1088 个有效元素。每组统计从 25 轮增加到
  32 轮。检查 TTIR 中的地址计算、padding 的 count，再比统计和完整 kernel 的时间，量化连续加载的收益。
  固定较快的索引实现，再试每通道 2 份、每份 8 个 N 平面。扁平 R 布局每份 13 轮，逐平面布局每份 16 轮。
  已有 256 个逻辑 program，拆分会增加工作实例和合并成本。以统计、合并、输出之和与 39.4920 μs 比较。

两项原型可以生成 `[C, S]` 的部分统计 buffer，按通道合并，再用原布局写输出。
当前 `torch_npu/_inductor/ir.py:60–142` 的实验分支只为符合条件的 M=1 放行 Welford 拆分。
先用上述形状原型验证，再决定如何给按通道的规约布局接入 selector。
`019f3006e3` 的静态 outer split 只覆盖受限的普通规约，当前两项不在该入口的支持范围内。

## GroupNorm 两项｜分别计时统计与输出，验证融合

开启和关闭都由统计 kernel 写出 mean、m2，输出 kernel 明确读取这两份 buffer、原输入和仿射参数。
普通项统计按 `(N,G,R)` 划分，输出按 `(N,G,C/G,H*W)` 划分。当前 trace 能确认两次 launch。
实际拒绝融合的规则需要 `WhyNoFuse` 和融合前后 IR 才能确认。
先对照 `torch_npu/_inductor/codegen/scheduling.py:1039–1078` 的 reduction 与 pointwise 分组兼容性。
[Inductor 融合日志开关](https://docs.pytorch.org/docs/main/logging.html)

| 用例 | 开启统计 | 关闭统计 | 统计差值 | 开启输出 | 关闭输出 | 输出差值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `groupnorm` | 11.6402 | 10.3790 | +1.2612 | 6.8224 | 5.4733 | +1.3491 |
| `groupnorm_large` | 14.6708 | 11.5388 | +3.1320 | 6.7414 | 6.2610 | +0.4804 |

- **`groupnorm`。** 开启统计为 32 block、R tile=1024、13 轮。关闭为 48 block、R tile=12544，
  每次扫描 1 轮且做两次扫描，multibuffer 也从 true 变为 false。输出虽然都报 32 block，
  `Z0BLOCK/Y3BLOCK/Y4BLOCK` 从 `1/4/16` 变成 `4/1/16`。
  先用相同的 x、仿射参数及有效 mean/m2 重放两个输出 tile，核对 +1.3491 μs 的来源。
  统计则保持开启和 32 block，比较 `R2BLOCK_SUB=1024,2048,4096`，并固定一个共同 tile 与关闭比。
  两条路径的统计 kernel 单独就超过各自的完整 eager。开启为 11.6402 对 7.6653 μs，
  关闭为 10.3790 对 8.0830 μs。关闭后的完整 forward 仍需 15.8523 μs，比同轮 eager 慢 96.1%。
  统计和输出分开执行是两条 Inductor 路径共有的调度。原型把输出放到同一 `(n,g)` program 的
  epilogue，由 `c=g*16+r//784` 恢复仿射索引。验收是融合后只发一个统计与输出 kernel，≤7.6653 μs。
- **`groupnorm_large`。** 3.6124 μs 的开关差值中有 3.1320 μs 在统计。
  统计都是 32 block，开启为 4096×8 轮，关闭为 8192×4 轮、两次扫描，外轴打包由 `1/2` 变为 `2/1`。
  先锁开启的外轴分组和 32 block，只把 R tile 改到 8192，再与同配置的关闭路径比较。
  输出保持 6.7414 μs 时，统计需 ≤7.9694 μs 才能追平。如果这一预算达不到，
  再试每个 program 分配一个 `(n,g)`，输出在同一 program 以 `c=g*32+r//1024` 恢复通道，
  复测融合后的总时间，目标 ≤14.7108 μs。

复测融合时对照两项的 sum、mean、m2 定义以及仿射索引。用相同输入验证生成的单 kernel 精度，
并用 wrapper 和 profiler 核对统计 buffer 的写回、重读以及实际 launch 数。

## InstanceNorm 两项｜普通项调循环，large 项隔离 multibuffer

两项均生成单个 `triton_red_fused__native_batch_norm_legit_view_0`，每个样本/通道是一行。
关闭时三次读取 x。开启时统计、输出各读一次 x。

- **`instancenorm`。** 开关均为 `X0BLOCK=X0BLOCK_SUB=16`、32 block。
  开启的 `R1BLOCK_SUB=256` 使两遍执行 50 轮 R 循环，关闭的 512 使三遍执行 39 轮。
  开启向量计时 24.026 μs，关闭为 13.607 μs。先固定行分组、编译模式与 multibuffer，
  把开启的 tile 调到 512 并核对最后 256 个有效元素的 mask 和 count。预期两遍共 26 轮。
  在相同 512 配置下比开关，再分别试 `X0BLOCK=X0BLOCK_SUB=8` 和 16 来看 program 并行度。
  端到端需要节省 10.2615 μs，目标 17.3780 μs。
- **`instancenorm_large`。** 开启已经比完整 eager 快 4.0118 μs，仍比关闭慢 1.5068 μs。
  两侧都是 43 block、`X0BLOCK=3, X0BLOCK_SUB=1, R1BLOCK_SUB=8192`。
  开启的 multibuffer=false，关闭为 true。做 `Welford 开/关 × multibuffer true/false` 四组，
  每组固定 43 block 和同一 tile。若固定 multibuffer 后差值仍存在，核对 2 轮统计里的向量累加与除法，
  以及关闭路径三遍读输入的开销。完整 forward 要保持 ≤18.9752 μs。

向量计时反映流水线活动，在混合模式下也可能包含访存。同一 kernel 的流水线指标可以重叠，
所以它们用于核对差异位置，不能直接拆成互斥耗时。
[CANN 流水线计时说明](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0009.html)

<a id="npu-welford-split"></a>

## 全规约的拆分机制

11 月 29 日的 `1bfa5ec519` 在 `num_splits` 排除了 Welford。
`full_reduction` 由一个 program 执行 1024 轮，耗时 1016.5123 μs。
`260002f589` 复用了上游两阶段 IR。`torch/_inductor/ir.py:2627–2762` 生成部分 mean/m2/count，
`torch_npu/_inductor/ir.py:60` 保持最终 `welford_combine` 的 split=1。
`codegen/triton.py:4744–4757` 生成 persistent 合并，只合并部分 buffer。
当前实现复用了 NPU 原始矩 helper，稳定合并和更多布局继续按下面的复测目标验证。

<a id="npu-welford-split-result"></a>

## 11 月 30 日 `full_reduction` 拆分复测

三组测试在 `pta_213_case` 中使用同一张共享 Ascend950PR，分别运行并各用新缓存。
PyTorch、torch_npu 安装包、Triton 和 CANN 版本同基线环境表。实际加载的 `torch_npu/_inductor`
来自 `perf/welford-dev` 的 `260002f589eaa431009c7b32f9600fe6267ae11f`，覆盖在安装包上并核对了源码哈希。
该版本依次应用了普通规约拆分补丁 `019f3006e3` 和静态 Welford 全规约适配。
核验脚本来自 `torch-learn@eb3fb728`。[普通规约拆分 PR #50473](https://gitcode.com/Ascend/pytorch/pull/50473/diffs)

输入为连续 FP32 `(1024, 8192)`，stride 为 `(8192, 1)`，以 seed 0 生成 `randn × 0.1`，
执行 `torch.var_mean(x, correction=0, keepdim=False)`。下表以 `op_statistic.csv` 的 Total / 10
计算每次 forward 的设备 kernel 时间，排除编译、预热和主机等待。拆分关闭的 Inductor 明细有 11 条，
比汇总的 Count=10 多出首条 1015.399 μs。余下 10 条之和为 10372.084 μs，与汇总一致。

| Welford | `split_reductions` | Inductor μs | eager μs | 每次 forward 的 kernel 调用数 | 精度 |
| --- | --- | ---: | ---: | ---: | --- |
| 开 | 关 | 1037.2084 | 15.8504 | 1 | PASS |
| 开 | 开 | 42.1753 | 15.8452 | 2 | PASS |
| 关 | 开 | 31.0560 | 15.8833 | 4 | PASS |

三组均通过和各自 eager 的 `rtol=1e-4, atol=1e-5` 比较，方差和均值的最大绝对误差分别在
`9.32e-10` 和 `7.28e-12` 以内。三组 Inductor 的设备时间均高于各自 eager 的 1.05 倍。
关闭拆分的 Welford 路径仍由单个 block 执行 1024 轮 R 循环。启用拆分后提速 24.59 倍。
两组都开启拆分时，Welford 开启比关闭耗时多 35.8%。

### 开启拆分后，关闭 Welford 为什么更快

两条拆分路径都把原输入分为 1024 份，每份 8192 个元素。Welford 的统计 kernel 将 mean、m2 和
weight 写入三个 `(1024,)` 的 FP32 buffer。m2 是中心化平方差和，weight 是有效元素数。
随后一个 persistent kernel 只读取这三个部分统计 buffer。关闭 Welford 时，NPU 的
`torch_npu/_inductor/lowering.py:567–584` 先生成 mean，再用最终 mean 计算 `sum((x - mean)²)`。
两次分块统计各扫描一遍原输入，各自后接一次合并。两次合并共用 `triton_per_fused_var_mean_1`，
对应 profiler 里的 Count=20。

三个部分统计 kernel 的 `.best_config` 均为 `X0BLOCK=24`、`simd_simt_template`、`multibuffer=true`。
profiler 的 Block Num 均为 43。实际每轮处理的分块数（`X0BLOCK_SUB`）和 R tile 有差异。

| 路径与阶段 | `X0BLOCK_SUB` | `R1BLOCK_SUB` | 每组 R 循环轮数 | μs / forward |
| --- | ---: | ---: | ---: | ---: |
| 开启，部分 Welford | 1 | 4096 | 2 | 40.5538 |
| 开启，合并 mean/m2/weight | — | — | — | 1.6215 |
| 关闭，分块求和以计算 mean | 1 | 8192 | 1 | 14.8475 |
| 关闭，分块求中心化平方和 | 2 | 4096 | 2 | 13.5725 |
| 关闭，两次合并合计 | — | — | — | 2.6360 |

根据生成代码的双层循环，每个覆盖 24 个完整分块的 program 内，Welford 执行 `24×2` 次 R 循环迭代。
关闭时，求和一遍执行 `24×1` 次，平方和一遍执行 `12×2` 次。两遍普通扫描每轮的 tile 更宽，
内层循环迭代总数与 Welford 相同。

Welford 的部分统计比两次普通扫描合计（28.4200 μs）多用 12.1338 μs。
合并少用 1.0145 μs，最终多用 11.1193 μs。

- 在 R 循环中，`torch/_inductor/runtime/triton_helpers.py:286–296` 更新
  `new_mean = mean + (x - mean) / new_weight`，再用新 mean 更新 m2。
  选中 Welford kernel 的 TTIR 和 `ttadapter` 均在 R 循环中保留三个跨轮累加状态和向量
  `arith.divf`，还有用于初值和有效元素的选择。两次普通扫描各维护一个累加量。
  第一遍加输入值，第二遍减均值、平方后累加。
- R 循环结束后，NPU 的 `torch_npu/_inductor/runtime/triton_helpers.py:131–145` 先由三份
  Welford 状态重建 `sum_x`、`sum_x2` 和 `weight`，对它们分别规约，再计算分块 mean 和 m2。
  选中 TTIR 对应三个单输入 `tt.reduce`，两次普通扫描则各只有一个 `tt.reduce`。

部分统计的 `aiv_vec_time(us)` 在 Welford 路径为 39.0399，两次普通扫描合计为 24.3859。
`aiv_mte2_time(us)` 分别为 13.1243 和 21.2953，与 Welford 一次输入扫描、普通规约两次扫描的方向一致。
这两列来自 `kernel_details.csv` 的每次 forward 均值。流水线计时可能重叠，
混合模式的向量计时可能包含访存。[CANN 流水线计时说明][cann-vector-profile]

这组数据能把差距定位到部分统计。量化算术和 tiling 各自的贡献需要固定配置和设备负载，
量化 HBM 流量需要相应的带宽或字节计数。

同一 shape 在 RTX 4090 上的 Inductor 也先分 512 份做 Welford，再合并，耗时 13.117 μs。
当轮 CUDA eager 也使用 Welford，耗时 13.814 μs，算法开关的影响需要 GPU 固定配置对照才能确定。
[CUDA 逐 kernel 对照](welford-large-reduction-cuda-performance.md#gpu-benefit-evidence)

[cann-vector-profile]: https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0009.html

在容器工作目录激活 `pta_213_case`、加载 CANN，并确保 Python 导入上述提交的 `_inductor`。
用 `ASCEND_RT_VISIBLE_DEVICES` 选择空闲物理卡，每组使用一个新的仓库外输出目录。

```bash
audit=/path/to/torch-learn/scripts/tests/welford/run_welford_norm_audit.py
out=/path/outside/torch-learn/full-reduction
export TORCHINDUCTOR_NPU_BACKEND=default
TORCHINDUCTOR_SPLIT_REDUCTIONS=0 python "$audit" \
    --case full_reduction --welford on --output-dir "$out/on-no-split"
TORCHINDUCTOR_SPLIT_REDUCTIONS=1 python "$audit" \
    --case full_reduction --welford on --output-dir "$out/on-split"
TORCHINDUCTOR_SPLIT_REDUCTIONS=1 python "$audit" \
    --case full_reduction --welford off --output-dir "$out/off-split"
```

### 全规约的下一轮优化

当前合并为 1.6215 μs。维持这项耗时，部分统计必须由 40.5538 降到 **14.2237 μs**，
约 2.85 倍提速。第一遍普通分块求和已需 14.8475 μs，可以用作同规模单次读取的实测参照。

1. 固定 `X0BLOCK=24, X0BLOCK_SUB=1, R1BLOCK_SUB=4096`，只改整 tile 的累加。
   对有效行，首轮初始化为 `(x0,0,1)`，第二轮用 `mean=x0+(x1-x0)*0.5` 更新，
   两轮 lane 内的 m2 为 `(x1-x0)*(x1-mean)`，count=2 可作为常量。
   保留 X 尾块的 mask。验收时检查循环适配 IR 中的向量除法已经消除，部分统计与完整输出通过精度，
   并记录 40.5538 μs 中实际回收多少。
2. 保持上一步算法，单独扫 `X0BLOCK=24,20,19`，预期 grid 分别为 43、52、54。
   分块数量和每份 8192 个元素保持一致。用实际 Block Num 和逐 kernel Duration 选档。
3. 若部分统计仍超过预算，试 `X0BLOCK_SUB=1, R1BLOCK_SUB=8192`，将一个部分的 x 一次读入，
   以一条有效输入作锚点，片上求均值并累加中心化平方差，再交给稳定合并。
   核对生成 IR 的全局加载数量和片上临时量，避免原始矩相减重新引入 `tail_block` 的精度问题。

## tail_block 在大均值输入上精度失败

`(2,4096,8191)` 输入为 `10000+randn`。开启时有 62,924,432 个输出超过 FP64 压力容差，
其中 23,450,833 个为非有限值。eager 全部通过，关闭后的 compiled 也通过 FP64 压力容差且非有限数为 0。
普通的 eager/compiled 严格比较在关闭对照中仍有差异。这里使用完整 FP64 参考验收数值修复。

**根因。** 生成的 `triton_red_fused_native_layer_norm_0` 调用
`torch_npu/_inductor/runtime/triton_helpers.py:131–145` 的 `welford`。
helper 先还原 `sum_x=weight*mean` 和 `sum_x2=m2+weight*mean²`，最后用
`sum(sum_x2) - sum(weight)*new_mean²` 恢复 m2。R=8191 且均值约 10000 时，
两项在 `8.19e11` 量级，FP32 在这一量级的相邻数间隔是 65536，已经大于期望的 m2（约 8191）。
本地逐算子模拟 FP32 舍入时，`[9999,10001]` 的旧公式得到 m2=0，锚定计算得 m2=2。

1. **先换掉原始矩合并。** 固定 `X1BLOCK_SUB=7, R2BLOCK_SUB=1024` 和 54 block。
   取一个有效 lane 的均值为锚点 `a`。令 `d=mean-a`，`u=sum(weight*d)/sum(weight)`，
   输出 `mean=a+u` 和 `m2=sum(m2_lane+weight*(d-u)²)`。padding 的 weight=0，
   在参与运算前用 mask 掩掉无效状态。全空时用安全除数，返回 `(0,0,0)`。测试最后一个 R tile、全空合并的单位元，
   以及大均值小方差的完整 FP64 检查。验收为非有限数 0 且 `rtol=1e-3, atol=5e-3` 全通过。
2. **精度通过后隔离尾块开销。** 两条旧路径都是 R tile=1024、54 block，R=8191 每次扫描 8 轮。
   关闭反而多 0.6780 μs，且 `X1BLOCK_SUB` 从 7 变成 8，这组耗时无法比较正确算法。
   固定修复后的 tile、R=8191 和 R 尾块 mask，对比行 stride=8191 与从 stride=8192 的行取前
   8191 个元素的 view，固定输出布局，隔离输入跨行起点对齐。再用 stride=8192 分别跑 R=8191 和 R=8192，
   核对分母、有效元素 count 与生成 mask，判断最后一列对时间的影响。
   用原始 R=8191、原 stride 回归，最终与同轮 eager 比，参考基线为 376.3469 μs。

<a id="npu-capability-gaps"></a>

## 实验顺序和验收

1. `tail_block` 先验证锚定合并。稳定 helper 如用于其他用例，复测各自的精度和逐阶段耗时。
2. `full_reduction`、`instancenorm` 和两项 LayerNorm 先做已有 kernel 的固定 tile 对照，
   验证整 tile 常量 count、R 循环和输入复用。`instancenorm_large` 的 2×2 multibuffer 对照独立复测。
3. 两项 GroupNorm 先复现输出 tile 和融合拒绝原因，再验证 `(n,g)` epilogue。
   两项 BatchNorm 按通道验证分块统计、合并、输出，分别记录三阶段预算。

### 开关对照和融合日志

在 NPU_A5 的容器工作目录激活 `pta_213_case`，加载 CANN，确认实际导入的 `_inductor` 版本。
为 `full_reduction` 复测选用 `260002f589` 或包含同一适配的候选版本。
用 `ASCEND_RT_VISIBLE_DEVICES` 选择设备，在仓库外工作目录执行。替换 `test_case` 即可按表逐项运行。
GroupNorm 的三类日志用于定位融合规则。

```bash
repo=/path/to/torch-learn
test_case=groupnorm
run_dir=$(mktemp -d "$PWD/welford.XXXXXX")

export TORCHINDUCTOR_NPU_BACKEND=default
export TORCHINDUCTOR_SPLIT_REDUCTIONS=1
export TORCH_LOGS=fusion,ir_pre_fusion,ir_post_fusion

(
    set -e
    for mode in on off; do
        python "$repo/scripts/tests/welford/run_welford_norm_audit.py" \
            --case "$test_case" --welford "$mode" --output-dir "$run_dir/$mode" \
            >"$run_dir/$mode.log" 2>&1
    done
)
```

定量验收读取 `audit.json` 的 `profiles.eager.device_time_us` 与 `profiles.inductor.device_time_us`。
10 项的性能门槛是开启 ≤ 同轮 eager；审计脚本里的 5% 断言沿用旧用例口径。
普通用例先通过和 eager 的 `rtol=1e-4, atol=1e-5` 对比，`tail_block` 以完整 FP64 压力校验为准。
若匹配配置仍有开关回退，报告具体 kernel 和计数差值。对于一个 fused kernel，记录循环、tiling 和
代码差异，用逐次只改一个因素的对照验证结论。开关比较建议同卡交错采样，观察差值是否超出轮间波动。

下面的命令检查单轮是否达到精度和持平目标，并在开关两组均正确时输出开关差值。

```bash
python - "$run_dir" <<'PY'
import json
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
on, off = [json.loads((run_dir / mode / "audit.json").read_text()) for mode in ("on", "off")]
assert on["case"] == off["case"]
assert on["effective_enable_welford"] and not off["effective_enable_welford"]


def valid(report):
    if report["case"] == "tail_block":
        return all(report["fp64_reference"][name]["passed"] for name in ("eager", "inductor"))
    return report["correctness"]["passed"]


eager_us = on["profiles"]["eager"]["device_time_us"]
on_us = on["profiles"]["inductor"]["device_time_us"]
passes = valid(on) and on_us <= eager_us
print(f"{on['case']} {on_us:.4f} vs {eager_us:.4f} us / forward, pass={passes}")
if valid(on) and valid(off):
    off_us = off["profiles"]["inductor"]["device_time_us"]
    print(f"Welford on - off = {on_us - off_us:+.4f} us / forward")
sys.exit(0 if passes else 1)
PY
```

### 固定 tile 重放

对 `GridNpu` kernel，使用原 wrapper 和该 kernel 对应的 `.best_config` 抽取固定配置。
以下示例为 `instancenorm`。把 `cfg` 另存后只改指定的 block 字段或 `multibuffer`，
再分别抽取基线和候选版本。对照实际 launch grid、`num_stages`、`num_warps`、编译模式及缓存 metadata。

```bash
src=/path/to/output_code.py
cfg=/path/to/selected.best_config
kernel=triton_red_fused__native_batch_norm_legit_view_0

python "$repo/scripts/tools/extract_triton_kernel.py" "$src" "$kernel" \
    --manual-tiling --tiling-json "$cfg" -o "$run_dir/replay.py"
```

将抽取文件末尾的直接 launch 包进 `launch()`，在仓库外用
`test_welford_norm_perf.run_profiler(launch, (), prof_dir)` 和 `parse_op_statistic(prof_dir)` 计时。
导入时把 `$repo/scripts/tests/welford` 加入 `PYTHONPATH`。采集前先运行并同步一次，
编译和输入构造留在计时外。公共 tile 的两组都要通过精度，编译失败的配置记录为不可用。
多 kernel 的缩减重放应先填充上游有效数据，
例如 GroupNorm 输出重放时用同一份 mean/m2。BatchNorm 的 `Grid1D` 使用旧的
`xnumel/XBLOCK/R0_BLOCK` 命名。抽取时从配置副本移除 `split_axis`，在独立 launch 中显式设置
`(triton.cdiv(C, XBLOCK), 1, 1)`。例如 `batchnorm` 基线是 `(32,1,1)`。
先对照原 wrapper 的 grid，再改变 tile 或代码。固定重放用于归因，最终在原用例入口验收完整 forward。
