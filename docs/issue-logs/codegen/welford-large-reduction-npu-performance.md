---
title: A5 大规约 Norm 的 Welford 性能、计时漏计与精度问题
---

# A5 大规约 Norm 的 Welford 性能、计时漏计与精度问题

2026-11-29 完成 `perf/welford-dev` 的 12 个固定 FP32 用例。按生成代码和设备计时区分四件事：

- 两项 RMSNorm 在 NPU 和 CUDA 都只规约 `x²`，[没有进入方差 lowering](#npu-welford-path)；
  其余 10 项的统计 kernel 在两端都生成了 Welford。
- 原脚本在两项 BatchNorm、两项 InstanceNorm 上[漏计了 eager 的重复 `Fill`](#npu-eager-timing)。
  修正后，InstanceNorm large 的 Inductor 为 14.963 μs，eager 为 18.975 μs，实际是 Inductor 更快。
- full_reduction 已使用 Welford，但没有跨 program 拆分，单 program 内的 1024 轮规约耗时 1016.512 μs；
  关闭 Welford 后启用分块规约，降到 28.875 μs，精度通过。
- tail_block 开启 Welford 时精度失败，出现 23,450,833 个非有限输出。
  这项耗时不能作为正确实现之间的性能比较。关闭 Welford 后 FP64 参考检查通过。

[性能归因](#npu-perf-attribution)区分已确认的拆核、可优化的 tiling 和尚待验证的后端性能问题；
[分块适配方案](#npu-welford-split)说明如何接通 `num_splits` 与稳定合并。
CUDA 的完整配置和 eager 实现见 [RTX 4090 实测](welford-large-reduction-cuda-performance.md)。

## 范围、环境与复现

原始脚本为 [test_welford_norm_perf.py](../../../scripts/tests/welford/test_welford_norm_perf.py)，
核验入口为 [run_welford_norm_audit.py](../../../scripts/tests/welford/run_welford_norm_audit.py)。
核验入口保留原 forward、输入生成、预热、profiler 和原始 Avg 汇总，另外记录
Count、Total、生成代码与精度；没有修改 torch_npu 的算法或调度。

| 项目 | 实际值 |
| --- | --- |
| 设备 | Ascend950PR |
| Python / PyTorch | 3.11.15 / 2.13.0+cpu |
| PyTorch 提交 | `cf30153c4c131c8164ee7798e5022d810682e2cb` |
| torch_npu / Triton / CANN | 2.13.0.dev20261129 / 3.6.0 / 9.1.0 |
| torch_npu 分支提交 | `perf/welford-dev`，`1bfa5ec5192db1548e6fab6ac323fafaeebabc64` |
| 测试脚本提交 | `2366cb32` |
| compile | backend=inductor，默认模式，固定输入 shape，仅 forward |
| 输入 | 连续 FP32，seed=0；普通输入 randn×0.1，tail 为 10000+randn；eps=1e-6 |
| profiler | NPU activity，Level1，PipeUtilization，active=10 |

已比对已安装 lowering、IR、codegen、helper、heuristic、config 与该分支的源码哈希。
自动队列在每项启动前两次确认允许设备空闲；运行期间部分监控采样出现同卡多个设备进程，
所以这是一组共享环境实测，不能称为整卡独占基线。首轮 InstanceNorm large、tail_block
的监控只见单个设备进程。首轮 full_reduction 另行检查占用，没有覆盖全程的自动监控。
原始日志、监控、trace、生成代码与缓存保存在仓库外。

在允许且空闲的设备上设置 `ASCEND_RT_VISIBLE_DEVICES`，然后在仓库外工作目录执行：

```bash
python <repo>/scripts/tests/welford/run_welford_norm_audit.py \
    --case full_reduction --output-dir <outside-repo>/full-on
python <repo>/scripts/tests/welford/run_welford_norm_audit.py \
    --case full_reduction --welford off --output-dir <outside-repo>/full-off
```

每次使用新的输出目录。其他 tag、精度容差和 CUDA 入口见
[脚本说明](../../../scripts/tests/welford/README.md)。

<a id="npu-welford-path"></a>

## 两项 RMSNorm 为什么没有进入 Welford

**不是开关未生效，也不是 Triton 编译时回退。** 两项 RMSNorm 的 `audit.json` 均为
`effective_enable_welford=true`。`F.rms_norm` 计算的是 `x * rsqrt(sum(x²) / R + eps) * weight`，
不需要先算 `mean(x)`，也不需要算中心化方差 `mean((x - mean(x))²)`。

1. **分解与 lowering。** 实测 PyTorch 提交的 `torch/_decomp/decompositions.py:1946–1981`
   将 `aten._fused_rms_norm` 展开为 `pow(x, 2) → aten.mean.dim → rsqrt → mul`。
   NPU 的 `fx_graph_readable.py` 与 CUDA 的 `fx_graph_transformed.py` 都保留了这条链。
   `torch/_inductor/lowering.py:7037–7050` 将这个 `mean` 降为 `sum / R`，
   `:7473–7480` 创建普通 `sum` 规约；输入已经是 `x²`，图里没有 `aten.var_mean` 或 `aten.var`。
   因此根本不会调用 NPU 的 `var_mean_helper_`（`torch_npu/_inductor/lowering.py:654–699`），
   也不会调用 CUDA 的方差 helper（`torch/_inductor/lowering.py:7172–7208`）。
2. **NPU 生成 DSL。** `triton_red_fused__fused_rms_norm_0` 的统计循环为 `x*x` 累加，
   `_tmp4` 沿 R 做 `tl.sum`；输出按 `sum / 8192` 求缩放因子。`output_code.py` 摘录：

   ```python
                   tmp1 = tmp0 * tmp0
                   tmp2 = tl.broadcast_to(tmp1, [Y0BLOCK_SUB, X1BLOCK_SUB, R2BLOCK_SUB])
                   tmp3 = tl.reshape(tmp2, [Y0BLOCK_SUB, X1BLOCK_SUB, R2BLOCK_SUB])
                   tmp5 = _tmp4 + tmp3
                   _tmp4 = tl.where(tl.reshape((r2_mask & x1_mask & y0_mask), [Y0BLOCK_SUB, X1BLOCK_SUB, R2BLOCK_SUB]), tmp5, _tmp4)
               tmp4 = tl.sum(_tmp4, 2).reshape(Y0BLOCK_SUB, X1BLOCK_SUB, 1)
   ```

3. **CUDA 也不走 Welford。** 实测 CUDA 的同名 compiled kernel 只是把 R 维放在 axis 1：

   ```python
           tmp1 = tmp0 * tmp0
           tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
           tmp4 = _tmp3 + tmp2
           _tmp3 = tl.where(r0_mask & xmask, tmp4, _tmp3)
       tmp3 = tl.sum(_tmp3, 1)[:, None]
   ```

   两端普通/large 的 kernel 都没有 mean/m2/count 三份状态，也没有 `welford*` 调用。
   CUDA eager trace 则记录了 `vectorized_layer_norm_kernel<float, float, true>`；第三个模板参数
   是 `rms_norm`，`aten/src/ATen/native/cuda/layer_norm_kernel.cu:130–184` 的 `true` 分支只累加、
   合并平方和。虽然内部函数名带 `Welford`，实际没有更新均值和计数。

作为正对照，其余 10 项的生成代码在 NPU（开关 on）和 CUDA（上游默认）都有 `welford_reduce`。
例如 NPU `native_layer_norm` 直接调用 `var_mean_helper_(..., allow_welford=True)`
（`torch_npu/_inductor/lowering.py:1027–1034`）；`aten.var_mean` 也允许 Welford，短规约才考虑两步方差。
CUDA 本轮为 FP32，R 至少 6400，超过 `use_two_step_variance` 对 FP32 使用的阈值 8
（`torch/_inductor/lowering.py:7079–7119`、`config.py:991`），所以这些方差场景同样走 Welford。
**full_reduction 是启用了 Welford 但没启用拆分，和 RMSNorm 没进入 Welford 是两件事。**

## 12 项实测结果

时间为 10 次 forward 内设备 kernel 的总 duration / 10，不含主机提交与同步等待。
编译、预热、输入构造、精度检查均不计时。比值为 eager / Inductor × 100%。
Inductor 使用 Welford 开关 on；两项 RMSNorm 实际仍是普通平方和规约。
两项 BatchNorm、两项 InstanceNorm 使用修正后的 eager 时间。
[性能 CSV](assets/welford-large-reduction/npu-perf-summary.csv)同时保存原 Avg 口径、
修正口径和用户原始报表，避免把不同采集批次混在一起。

| 用例 | R | Inductor μs | eager μs | 比值 | 精度 |
| --- | ---: | ---: | ---: | ---: | --- |
| layernorm | 8192 | 407.495 | 374.396 | 91.88% | PASS |
| layernorm_large | 8192 | 405.152 | 375.029 | 92.56% | PASS |
| rmsnorm | 8192 | 62.675 | 60.688 | 96.83% | PASS |
| rmsnorm_large | 8192 | 27.366 | 15.822 | 57.82% | PASS |
| batchnorm | 100352 | 68.562 | 29.385 | 42.86% | PASS |
| batchnorm_large | 50176 | 123.223 | 39.492 | 32.05% | PASS |
| groupnorm | 12544 | 18.463 | 7.665 | 41.52% | PASS |
| groupnorm_large | 32768 | 21.412 | 14.711 | 68.70% | PASS |
| instancenorm | 6400 | 27.639 | 17.378 | 62.87% | PASS |
| instancenorm_large | 16384 | 14.963 | 18.975 | 126.81% | PASS |
| full_reduction | 8388608 | 1016.512 | 16.025 | 1.58% | PASS |
| tail_block | 8191 | 490.998 | 376.347 | 76.65% | **FAIL** |

普通 11 项均在 rtol=1e-4、atol=1e-5 下与 eager 对比通过。
tail_block 的失败同时由完整 FP64 参考确认，详见精度章节。
RMSNorm 首轮耗时与给定报表差异较大，复核结果单列在开关对照章节；不据此推断缓存命中率。

<a id="npu-eager-timing"></a>

## eager 漏计的证据：Fill 已采集，但汇总时只算了一次

**脚本证据。** `test_welford_norm_perf.py:141–151` 的 active 窗口是 10 个 step，每个 step 执行一次 forward。
`parse_op_statistic`（`:180–185`）读取每个 OP Type 的 `Count`、`Total Time(us)`、`Avg Time(us)`，
但最后执行的是 `total_avg_time += avg_time`。`Avg` 的分母是该类型的调用次数，不是 10 次 forward。
只要某类 kernel 每轮执行多次，`sum(Avg)` 就漏算；应按 `sum(Total Time(us)) / 10` 归一化。

**逐次明细。** `kernel_details.csv` 中，两项 BatchNorm 的 `Fill, Fill, BatchNormV3` 序列各重复 10 次，
两项 InstanceNorm 的 `Fill, Fill, Fill, Fill, BatchNormV3` 序列也各重复 10 次。
四份 eager 明细各自只有一个 stream；按 `Type` 聚合，Count 和 Duration 之和与
`op_statistic.csv` 对应 OP Type 完全一致。以 `instancenorm_large` 的前五行（一次 forward）为例：

```csv
Type,Duration(us)
Fill,1.737
Fill,2.016
Fill,1.596
Fill,1.411
BatchNormV3,12.683
```

**聚合复算。** 下表左侧是原始 `op_statistic.csv` 的 Count 和 Total（μs）；
[kernel CSV](assets/welford-large-reduction/npu-kernel-summary.csv)同时保留了 Avg 与明细行数。

| 用例 | Fill Count / Total | BatchNormV3 Count / Total | 明细行数 | 原 sum(Avg) μs | sum(Total)/10 μs | 每轮少计 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| batchnorm | 20 / 30.764 | 10 / 263.088 | 30 | 27.846 | 29.3852 | 1 次 Fill |
| batchnorm_large | 20 / 38.387 | 10 / 356.533 | 30 | 37.572 | 39.4920 | 1 次 Fill |
| instancenorm | 40 / 59.955 | 10 / 113.825 | 50 | 12.880 | 17.3780 | 3 次 Fill |
| instancenorm_large | 40 / 62.113 | 10 / 127.639 | 50 | 14.315 | 18.9752 | 3 次 Fill |

例如 `instancenorm_large`：原公式 `1.552 + 12.763 = 14.315 μs`，小于 Inductor 的 14.9634 μs；
明确把 40 次 Fill 按 10 次 forward 摊回去后，`(62.113 + 127.639) / 10 = 18.9752 μs`，结论反转。

其余 8 项首轮两侧各 OP Type 的 Count 均为 10；两项 GroupNorm 的两个 compiled 类型
也各为 10。它们的 sum(Avg) 与 sum(Total)/10 在 CSV 截断精度内一致，未发现这种漏计。
首轮 24 份明细及补充对照的 24 份明细，在按统计 Count/Total 对齐后均为同一 stream，
未发现 kernel 时间重叠。

部分单 kernel 明细有 11 行，而统计表为 10 次；后 10 行之和与统计 Total 对齐。
额外一行没有计入性能表。不能把未对齐的 11 条明细直接除以 10。
用户给定旧表只有汇总值，缺少对应 Fill 明细，不能拿本轮 Fill 均值直接修正旧表。

关闭 Welford 的 full_reduction 是另一条单独核验的路径：合并 kernel 每轮调用两次，
Count=20。其原 Avg 汇总为 27.623 μs，修正后为 28.8749 μs；
这不改变“首轮开启 Welford 的 full_reduction 没有漏计”的结论。

<a id="npu-perf-attribution"></a>

## 相对 eager 的性能差距：能定位到哪一层

M 是独立统计组数，R 是每组规约长度。program 是 Triton 的一个独立调度实例；
tile 是每轮处理的一小块输入。下表的 R 循环为每个外层 tile 的统计循环，program 可以串行处理多个外层 tile；
融合输出会再遍历输入。
Block Num 是 profiler 报告的设备 block 数，不总等于逻辑 program 数。
[tiling CSV](assets/welford-large-reduction/npu-tiling-summary.csv)保留实际选中的 block 参数与编译模式。

| 用例 | M / R | compiled 统计划分 | 已确认的差距或结论 |
| --- | --- | --- | --- |
| layernorm | 8192 / 8192 | 56 program，R tile=2048，4 轮 | 两侧单 kernel；407.495 对 374.396 μs |
| layernorm_large | 8192 / 8192 | 54 program，R tile=2048，4 轮 | 同 R/M；前导维分组使 grid 从 56 变 54 |
| rmsnorm | 2048 / 8192 | 52 program，R tile=4096，2 轮 | 平方和，非 Welford；首轮仅慢约 3%；复核慢很多且配置改变 |
| rmsnorm_large | 1024 / 8192 | 44 program，R tile=2048，4 轮 | compiled 44 block，对照 eager 54 block |
| batchnorm | 64 / 100352 | 32 program，R tile=1024，98 轮 | SIMT，统计有长依赖链，输出再扫描 |
| batchnorm_large | 256 / 50176 | 256 逻辑 program，56 block；25 轮 | SIMT，单 kernel 123.223 μs，无额外 launch 可解释差距 |
| groupnorm | 128 / 12544 | 32 program，R tile=1024，13 轮 | 统计 11.640 + 输出 6.822，对 eager 总计 7.665 μs |
| groupnorm_large | 64 / 32768 | 32 program，R tile=4096，8 轮 | 统计 14.671 + 输出 6.741，对 eager 总计 14.711 μs |
| instancenorm | 512 / 6400 | 32 program，16 行一组，R tile=256，25 轮 | eager 52 block；融合单 kernel 仍比完整 eager 慢 |
| instancenorm_large | 128 / 16384 | 43 program，R tile=8192，2 轮 | 修正 Fill 漏计后，compiled 快于完整 eager |
| full_reduction | 1 / 8388608 | 1 program，R tile=8192，1024 轮 | Welford split 被禁用，其他核心不能分担这组统计 |
| tail_block | 8192 / 8191 | 54 program，R tile=1024，8 轮 | 开启时精度失败；关闭后仍约 492 μs，不能只归因于 Welford |

**LayerNorm 两项。** best_config 均为 Y0BLOCK=1、X1BLOCK=152，
Y0BLOCK_SUB=1、X1BLOCK_SUB=3、R2BLOCK_SUB=2048。
前者 grid=`4×ceil(2048/152)=56`，后者为 `2×ceil(4096/152)=54`；
每个 program 内最多分 51 组、每组 3 行，统计和输出各做 4 轮 R 循环。
eager 均为 56 block 的 LayerNormV4。两侧各一个 kernel；NPU 的 TTIR（Triton 的中间表示）
仍有三份循环累加状态、循环内除法和循环后三次单输入 `tt.reduce`。
关闭 Welford 后仍慢约 24–26 μs，故差距不是由 Welford 独有；可先对照每 program 的行数、
R tile 和统计/输出间的输入复用，尚无证据把差值归给后端的某条指令。

**RMSNorm 两项。** 普通项 X1BLOCK=40、X1BLOCK_SUB=2、R2BLOCK_SUB=4096；
large 项 X1BLOCK=24、X1BLOCK_SUB=8、R2BLOCK_SUB=2048。两侧都是一个 kernel，
Inductor 的 TTIR 仍有先规约、后输出的两次 `tt.load` 输入循环；
`rsqrt` 已被提到输出循环前，不能按 DSL 表面位置认定它每轮重算。
large 的 R 未增加，却每行从 2 轮变为 4 轮，复核选到更小 R tile 后为 16 轮。
优先对照固定 grid 的 R tile 和同一行输入的片上复用；两次采集的时间与配置一起变化，
还不能确定哪一项主导，也不能从 eager 的 kernel 名推断其访存次数。

**BatchNorm 两项。** 生成代码的 `npu_kernel_type=simd_simt_mix` 是候选类型，不代表最终执行模式。
`runtime/triton_heuristics.py:907–909` 按候选配置传递编译模式；`best_config` 对应的缓存 metadata 为
`compile_mode=simt_only`、`is_pure_simt=true`。
普通项 XBLOCK=2、R0_BLOCK=1024，两个通道一起做 98 轮；
large 项 XBLOCK=1、R0_BLOCK=2048，每通道做 25 轮，最后一轮有 mask。
每轮 Welford 维护 mean、m2、weight 三份状态，后轮依赖前轮结果，
TTIR 的 `scf.for` 里仍有 `arith.divf` 更新均值。输入地址为
`r%3136 + 3136*c + stride_n*(r//3136)`：一个 H×W 平面内连续，跨 N 才跳 stride；输出再扫一次。
关闭对照的 XBLOCK、R0_BLOCK 和编译模式相同，但增加为三次输入遍历，设备时间反而增加约 12 μs。
因此差距在同一个 kernel 内的长规约和输出路径，不是额外 launch，也不是打开 Welford 才产生劣化。
下一步应在 Welford 开启时对照每通道跨 program 分块，或保持 tile、grid 不变对照两种编译模式；
目前既未量化 SIMT 模式的成本，也没有本次 CANN eager 所用统计公式的证据。

**GroupNorm 两项。** 是能直接确认的 **Inductor 拆核**。以普通项 `output_code.py` 为例，
两个 launch 有明确的数据依赖（仅摘录 launch 行）：

```python
            triton_red_fused_native_group_norm_0.run(arg0_1, buf0, buf1, 16, 8, 12544, stream=raw_stream0)
            triton_poi_fused_native_group_norm_1.run(arg0_1, buf0, buf1, arg1_1, arg2_1, buf3, 16, 8, 16, 784, stream=raw_stream0)
```

统计核 `tl.store` 两个 buffer（mean、m2），输出核 `tl.load` 这两份统计量及原输入、weight、bias。
这个边界在交给 Triton 编译之前就已经形成，关闭 Welford 仍是两个 kernel；eager 只有一个 `GroupNormSilu`。
普通项 compiled 统计单独就比 eager 整体慢 3.975 μs，再加输出 6.822 μs；
large 项统计 14.671 μs 已接近 eager 整体 14.711 μs，差距主要出现在额外的输出阶段（6.741 μs）。
这不是说融合后能省下全部 6.741 μs，输出本身仍要计算。
可优先验证同一 program 按 `(N, G)` 完成统计和输出，按组内 r 坐标映射回通道索引加载仿射参数。
首查 `codegen/scheduling.py:1040–1078` 的规约与输出分组、索引及 tiling 兼容性判断。
本轮没有 `ir_pre_fusion`、`ir_post_fusion` 或 `WhyNoFuse` 日志，不能判定实际卡在哪一条规则。

**InstanceNorm。** eager 经 BatchNorm 路径执行四个 Fill 和一个 BatchNormV3。
compiled 把 512 行分为 32 个 program，每个 tile 含 16 行、每行 256 个 R 元素，
统计与输出各循环 25 次。它只有一个 kernel，却耗时 27.639 μs，高于 eager 完整的 17.378 μs。
因此差值发生在融合核内，不是 launch 数多。关闭时保持 16 行一组，R tile 增到 512，
统计与输出合计由 50 轮降为 39 轮。小 R tile 是明确可调的生成策略；仍需固定 Welford 验证其独立收益。

**InstanceNorm large。** compiled 的 R tile 提高到 8192，每行统计、输出各两轮，
X0BLOCK=3、X0BLOCK_SUB=1；与 eager 都报告 43 block。
eager 主 BatchNormV3 为 12.764 μs，比 compiled 的 14.963 μs 小，
但四个 Fill 合计 6.211 μs 后 eager 为 18.975 μs。
本轮按原 Avg 公式得到的“compiled 更慢”方向来自漏计 Fill，不能把这一行列为完整 forward 的劣化。

### Triton 语言限制与后端性能问题如何区分

- **Triton 语言不强制上述拆核或串行全规约。** `tl.reduce` 只归并当前 program 中的 tile，
  并不调度多个 program；Inductor 可以生成部分统计和合并两个 kernel，
  CUDA Welford 和 NPU 普通 sum 的 full_reduction 已分别实测。对于组内统计和输出，
  NPU 的 LayerNorm、InstanceNorm 已实测在同一 Triton kernel 内完成；GroupNorm 应先查 Inductor 的融合/索引。
- **有后端能力限制的线索，但未证实后端性能缺陷。** Triton `tl.reduce` API 支持 tuple 输入
  （`python/triton/language/core.py:2625`）。本地 `triton-ascend@872fa1ed6` 的
  `third_party/ascend/lib/TritonToLinalg/TritonOpConverter.cpp:1212–1287` 说明
  BiShengIR 的 `VReduce` 表达不了 Welford 的三输入，该转换只给静态 rank-1、axis=0 提供标量循环 fallback。
  这不是 Triton 语言限制，也没有核对该源码与实测 wheel 同构建。本轮 NPU TTIR 的 Welford 结尾仍是
  `sum_x`、`sum_x2`、`weight` 的三个单输入 `tt.reduce`，不能把现有劣化归到多输入 reduce 的 fallback。
- **设备计数器只能帮助定位现象。** 例如 `kernel_details.csv` 的首轮 `aiv_vec_time(us)`，
  BatchNorm 两项 compiled 均值为 67.637 / 121.477，eager 主核为 16.826 / 23.611；实际执行模式也不同。
  这些是向量流水线字段，不是可从 kernel duration 中独立扣除的分段时间，不能据此判定除法、访存或 NPUIR 各占多少。

后续先用现有 `output_code.py`、`.best_config` 固定 R tile、grid、`compile_mode` 和输入布局，
复现单个 kernel 的计时。然后每次只改变一个因素：

1. **隔离 Inductor。** 同后端、同公式，只改 DSL 的 tiling 或分块；GroupNorm 单独做融合对照。
   如果时间缩短，说明至少这部分差距可由 Inductor 的调度或 codegen 优化。
2. **隔离后端。** 固定 DSL、输入、grid、配置及编译模式，保存 TTIR 和后续 IR。
   同一 TTIR 只换 Triton-Ascend 转换后若性能和适配 IR 均改变，检查该转换；同一适配 IR
   只换 BiShengIR/NPUIR 后若性能改变，再检查向量化、GM/UB 搬运、流水或片上存储溢出。

第二类需要按模式取中间产物：本地 Triton-Ascend 的 `third_party/ascend/backend/compiler.py:1376–1389`
中，纯 SIMT 和 template 的编译阶段不同，不能假定都能拿到 `ttadapter`。
当前可复核的产物有 DSL、TTIR、选中配置和 profiler，没有后续 IR 和固定配置的后端单变量对照。
当前首查 **GroupNorm 的融合、BatchNorm 的长 R 调度、RMSNorm/InstanceNorm 的 tiling**，
不能把其余差距直接判为 Triton-Ascend 或 NPUIR 性能不合理。

## 开关对照与 RMSNorm 复核

Welford 关闭对照通过实际 `torch_npu._inductor.config.enable_welford=False` 生效；
每项均使用新的编译缓存，并检查生成代码中不再出现 Welford 调用。
该开关会同时改变统计算法、tile、融合与拆分，因此它检验的是两条完整编译路径，
不能把时间差全部解释为一条 Welford 算术指令的成本。
各轮也不是整卡独占、固定时钟的微架构单变量实验。

[对照 CSV](assets/welford-large-reduction/npu-control-summary.csv)保留各轮完整计时与精度标记。

| 用例 | 首轮 on μs | 对照 compiled μs | 对照 eager μs | 对照方式 |
| --- | ---: | ---: | ---: | --- |
| layernorm | 407.495 | 399.103 | 374.977 | off |
| layernorm_large | 405.152 | 399.843 | 374.244 | off |
| rmsnorm | 62.675 | 91.726 | 23.557 | 再次 on（平方和） |
| rmsnorm_large | 27.366 | 30.729 | 13.411 | 再次 on（平方和） |
| batchnorm | 68.562 | 80.558 | 29.560 | off |
| batchnorm_large | 123.223 | 135.527 | 42.914 | off |
| groupnorm | 18.463 | 15.852 | 8.083 | off |
| groupnorm_large | 21.412 | 17.800 | 14.933 | off |
| instancenorm | 27.639 | 19.418 | 16.858 | off |
| instancenorm_large | 14.963 | 13.457 | 19.095 | off |
| full_reduction | 1016.512 | 28.875 | 15.844 | off |
| tail_block | 490.998 | 491.676 | 376.732 | off |

两项 BatchNorm 开启时比关闭更快，而且两轮选中的 XBLOCK、R0_BLOCK、compile_mode 相同。
这是“减少一遍统计输入扫描可能有收益”的实际证据；它们开启后仍慢于 eager，
也是“不能据此保证快于 eager”的直接例子。由于采集不在固定独占条件下，
不把约 12 μs 的差值当作可迁移到其他环境的固定收益。

GroupNorm 关闭后为 10.379 μs 统计 + 5.473 μs 输出；
large 为 11.539 μs 统计 + 6.261 μs 输出，均比开启路径更短。
普通项的统计 R tile 从 1024 变为 12544、13 轮变 1 轮，grid 从 32 变 48；
large 的 R tile 从 4096 变为 8192、8 轮变 4 轮，grid 仍为 32。
因此可确认开关对应的完整编译路径有差异，但统计公式、tile 和输出配置都发生了变化，
不能只用这个对照量化 Welford 算术成本。两项关闭后仍保留两个 kernel，也仍慢于 eager。

RMSNorm 复核中，普通项由 62.675/60.688 μs 变为 91.726/23.557 μs（compiled/eager），
large 由 27.366/15.823 μs 变为 30.729/13.411 μs。
普通项 X1BLOCK 从 40 变为 64，grid 从 52 降为 32；
large 项 X1BLOCK_SUB 从 8 变为 24、R2BLOCK_SUB 从 2048 变为 512，R 循环由 4 增为 16。
两项生成代码始终只有平方和；复核证明慢于 eager 的现象仍存在，也证明自动调优结果和耗时会变。
large 复核的占用监控只见一个设备进程。当前尚未做固定 tile、固定缓存状态的实验，
不能给普通项的轮间波动指定唯一原因，更不能把它记为 Welford 问题。

InstanceNorm 关闭后从 27.639 降到 19.418 μs，同轮 eager 为 16.858 μs。
两轮 grid=32、X0BLOCK=X0BLOCK_SUB=16 相同，但 R tile 从 256 增为 512。
开启的统计、输出共 25×2=50 轮 R 循环；关闭的 mean、方差、输出共 13×3=39 轮。
这个具体例子说明，少一次完整扫描也可能因为 tile 更小而有更多循环。
large 项关闭后为 13.457 μs，开启为 14.963 μs；两者都快于包含全部 Fill 的 eager。
其 tile/grid 相同，但 multibuffer 从 false 变 true，仍不是只改变算术公式的单变量实验。

LayerNorm 两项关闭后分别为 399.103、399.843 μs，对照 eager 为 374.977、374.244 μs。
相对开启的 407.495、405.152 μs 只缩短一部分，仍慢于 eager。
关闭的 X1BLOCK=152 和 grid 不变，但 X1BLOCK_SUB 从 3 变 2，
R2BLOCK_SUB 从 2048 增至 4096：每次统计扫描由 4 轮变 2 轮，输入扫描从两次变三次。
因此现有差距并非 Welford 开关独有，具体贡献还包含 tile、循环组织和输出实现；
本轮没有拆开计时 eager 内部阶段，不能进一步给这些因素分摊百分比。

除 tail_block 的普通 eager/compiled 严格容差对比外，对照项的精度均通过；
tail_block 两侧分别对 FP64 的压力容差检查通过。完整字段见对照 CSV。

## full_reduction：没有把大规约交给多个 program

`torch_npu/_inductor/ir.py:48` 的 `should_split` 排除
`welford_reduce/welford_combine`；M=1 时最终 split=1。
`runtime/triton_heuristics.py:3489` 将 reduction runtime block 设成整个规约轴。
实际 `R0BLOCK=8388608`、`R0BLOCK_SUB=8192`，grid=1，循环 1024 次。
profiler 同时确认 compiled Block Num=1，eager ReduceVar Block Num=55。

下面保留实际生成 kernel 主体原格式，省略环境 metadata 和外围 wrapper：

```python
@triton.jit
def triton_red_fused_var_mean_0(in_out_ptr0, in_ptr0, out_ptr0, r0_numel, R0BLOCK, R0BLOCK_SUB : tl.constexpr):
    r0_offset = tl.program_id(0) * R0BLOCK
    base_r0= tl.arange(0, R0BLOCK_SUB)
    loops_r0 = (R0BLOCK + R0BLOCK_SUB - 1) // R0BLOCK_SUB
    tmp2_mean = tl.zeros([R0BLOCK_SUB], tl.float32)
    tmp2_m2 = tl.zeros([R0BLOCK_SUB], tl.float32)
    tmp2_weight = tl.zeros([R0BLOCK_SUB], tl.float32)
    for loop_r0 in range(loops_r0):
        r0 = (loop_r0 * R0BLOCK_SUB) + base_r0
        r0_mask = r0 < min(R0BLOCK+r0_offset, r0_numel)
        tmp0 = tl.load(in_ptr0 + (r0), r0_mask, other=0.0)
        tmp1 = tl.reshape(tmp0, [R0BLOCK_SUB])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(tmp1, tmp2_mean, tmp2_m2, tmp2_weight, False)
        tmp2_mean_next = tl.where(tmp2_weight == 0, tmp1, tmp2_mean_next)
        tmp2_m2_next = tl.where(tmp2_weight == 0, 0.0, tmp2_m2_next)
        tmp2_mean = tl.where(tl.reshape((r0_mask), [R0BLOCK_SUB]), tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(tl.reshape((r0_mask), [R0BLOCK_SUB]), tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(tl.reshape((r0_mask), [R0BLOCK_SUB]), tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 0)
    tmp2 = triton_helpers.promote_to_tensor(tmp3)
    tmp6 = triton_helpers.promote_to_tensor(tmp4)
    tmp7 = triton_helpers.promote_to_tensor(tmp5)
    tl.store(out_ptr0 + (tl.arange(0,1)), tmp2, None)
    tmp8 = tl.full([1], 8388608.0, tl.float32)
    tmp9 = (tmp6 / tmp8)
    tl.store(in_out_ptr0 + (tl.arange(0,1)), tmp9, None)
```

不能只调大这个 kernel 的 grid：`r0_offset` 仅用于 mask 的上界，未加到 `tl.load` 的索引，
两个 `tl.store` 也都写同一个标量位置。要先在 IR 中生成互不重叠的分块和对应的部分结果。

关闭后，普通 sum 允许按原输入的两个规约维拆成 1024 份、每份 8192 个元素。
统计 kernel 的 X0BLOCK=24，所以 grid=`ceil(1024/24)=43`；
R1BLOCK_SUB=4096，每份只有两轮 R 循环。
完整流程为分块求 mean、合并 mean、分块求中心化平方和、合并方差，共 4 次 kernel 调用。
两次主扫描分别 12.7164、13.6576 μs，两个合并总计 2.5009 μs，合计 28.8749 μs。
开启路径为 1016.5123 μs；关闭路径与 eager 的输出对比通过。

这个对照同时改变算法与并行调度，不能独立量化每项贡献，但已把约 1 ms 的问题定位到
当前单 program 的 Welford 路径。优化应优先支持分块 mean/m2/count 及稳定合并，
只调整单 program 的 tile 无法让其余 program 分担整张量规约。
GPU 实际使用 512 份 Welford、每份 8 轮，再合并统计，13.117 μs；
两侧拆分策略存在直接代码差异，不能只根据 Welford 名称推断性能。

<a id="npu-welford-split"></a>

### `full_reduction` 接入 `num_splits` 的初步方案

GPU 的 13.117 μs 已包括第一个统计 kernel 的 11.7695 μs，以及第二个合并 kernel 的 1.3473 μs。
512 份统计各处理 16384 个元素，R tile=2048，每份循环 8 次。
这里的 split 把同一组统计交给多个 program；NPU 当前的 R0BLOCK_SUB=8192
只是一个 program 内每轮的 tile，整个输入仍由它完成 1024 轮。

实测 PyTorch 版本已经提供分块 IR，源码位置相对 `torch/_inductor/`：

| 位置 | 已有行为 |
| --- | --- |
| `ir.py:2627`、`:2642` | `WelfordReduction.create` 调用 `Reduction.num_splits`；split>1 时进入多阶段规约 |
| `ir.py:2726–2747` | 令 `L=ceil(R/split)`，将 split 变为输出轴，产生 mean、m2、count 三个部分统计 buffer |
| `ir.py:2762` | 创建第二阶段 `welford_combine`，读取部分统计并合并 |
| `ir.py:2702–2724` | 非整除时第一阶段也改为 `welford_combine`，令有效输入的 count=1，padding 的 count=0 |

NPU 在 `torch_npu/_inductor/ir.py:85` 替换了 `Reduction.num_splits`，可以复用上游的两阶段 IR。
第一版只覆盖**静态、连续、M=1 的大 FP32 规约**，不按用例名或特定 shape 特判：

1. **第一阶段：生成部分统计。** 保留 `config.split_reductions` 和后端能力门控，只为满足条件的
   `welford_reduce` 返回 `S>1`；连续性要从 lowering 的输入 layout 或实际 loader 索引确认，
   不以 `optimization_hint` 代替静态 shape 或连续性判断。将输入映射为 `s*L + r`，
   每份写 `(mean[s], m2[s], count[s])`。例如试 `S=128` 时，`L=65536`，若 R tile 仍是 8192，
   每份只需 8 轮统计。`S` 是部分统计数量，不等于物理 block 数；应结合每个 program 打包几份、
   设备核数和合并开销试 `S=64/128/256`，不照搬 CUDA 的 512。
   当前 `lowering.py:649` 只标记最终 `(mean, m2)` 为同组。在分块 IR 中还要检查第一阶段三个
   sibling 输出能否共用一个统计 kernel；必要时在 `realize` 后用 `choices.py:9` 的机制标记三份输出，
   避免为了写 count 再扫描原输入。
2. **第二阶段：只合并部分统计。** 对 `welford_combine` 保持 `split=1`；
   第一阶段已有 `S` 个输出，也不会再次拆同一份。若同时解除两个 Welford 类型的限制并直接复用
   当前的 `min(axis_length)`（`ir.py:9`），最终 M=1、R=S 的合并会再次返回 S，递归创建同样的规约。
   NPU `codegen/triton.py:4745` 在 persistent 分支（R 不分多轮）明确拒绝 `welford_combine`；
   要补齐该分支，或先对这条小规模合并明确选择循环路径（`:4238–4258`）并验证生成代码。
3. **两阶段都要稳定合并。** m2 是中心化平方差和，count 是有效元素数。
   对两个非空部分统计 A、B，使用 `d=mean_B-mean_A`、`n=n_A+n_B`、
   `mean=mean_A+d*(n_B/n)`、`m2=m2_A+m2_B+d²*n_A*(n_B/n)`，count=0 的部分为单位元，
   全空时不做除法。第二阶段可先用显式小规模循环验证；不能假设 tuple `tl.reduce` 在目标模式可用。
   第一阶段各 lane 的合并也要稳定：若只能用单输入 reduce，可取任一有效均值 `a` 为锚点，
   用 `d_i=mean_i-a`、`u=sum(count_i*d_i)/sum(count_i)` 得到 mean=`a+u`，
   再算 `m2=sum(m2_i+count_i*(d_i-u)²)`（剔除 count=0 的 lane），而不是原始矩相减。
   最终仍按原 lowering 的 `max(R-correction, 0)` 归一化 m2，本例是 `m2 / R`。
   可先放行整除的 split；扩展到非整除时，沿用上游的 count/mask 语义，padding 不能算成真实的 0 值样本。

**验收。** 生成代码应有并行的部分统计和只读部分 buffer 的合并两阶段，
不再是 Block Num=1 扫整张输入，也不应重复扫描输入来计算 count。
固定 Welford 及其稳定合并实现对照 split=1 与 split>1，记录两个阶段各自的 grid、tile、设备时间；
对原样例和大均值小方差输入校验 `sum(count)=R`、mean/var 的 FP64 参考和非有限值数。
尾块支持补齐前先验证非整除不拆，补齐后对非整除样例做同样的精度检查。
小 R、动态 shape、不满足连续性条件或关闭 `split_reductions` 时应保持原拆分策略。

这是适配方案，未修改或实测 NPU 分块 Welford；28.875 μs 是关闭 Welford 后的四次 kernel 路径，
不是两阶段 Welford 的结果。

## tail_block：大均值下的实际精度失败

该输入共有 67,100,672 个元素。开启时，compiled 相对完整 FP64 参考有
62,924,432 个不满足 rtol=1e-3、atol=5e-3，其中 23,450,833 个非有限；
eager 全部通过，最大绝对误差约 0.0005602。
关闭后 compiled 也全部通过 FP64 参考，最大绝对误差约 0.0005509，非有限数为 0。
普通的 eager/compiled 严格容差在关闭对照中仍有差异，不能把那条记录误标成严格对比 PASS；
压力用例的通过结论来自两侧分别对 FP64 的完整检查。

实际生成代码导入 NPU helper，最终调用
`triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 2)`。
`torch_npu/_inductor/runtime/triton_helpers.py:131` 为避免三操作数 reduce，
把中心化状态转为原始矩后相减：

```python
sum_x = weight * mean
sum_x2 = m2 + weight * mean * mean
total_sum_x = tl.reduce(sum_x, dim, _welford_sum_combine)
total_sum_x2 = tl.reduce(sum_x2, dim, _welford_sum_combine)
total_weight = tl.reduce(weight, dim, _welford_sum_combine)
new_mean = tl.where(total_weight == 0.0, 0.0, total_sum_x / total_weight)
new_m2 = total_sum_x2 - total_weight * new_mean * new_mean
```

这一步相减的两项都包含约 10000² 的大数，而目标方差约为 1，会发生消减。
例如 9999、10001 的精确方差为 1；FP32 分步舍入后，
`sum_x2` 与 `2*mean²` 都可成为 200000000，相减得到 0。
本次不是只用这个算术例子推断：实际 kernel 确实调用该 helper，实际输出存在大量非有限值，
改走中心化两步统计后 FP64 校验通过，三者互相印证。

性能上，开启为 490.998 μs，关闭为 491.676 μs，同轮 eager 为 376.732 μs。
关闭没有消除性能差距。开启的 R tile=1024、8 轮，X1BLOCK_SUB=7；
关闭为相同 R tile、三次输入遍历，X1BLOCK_SUB=8。
8191 还使相邻行起点偏移不再按 8192 对齐。这里有实际 tile、mask、遍历差异，
尚未通过固定 tile 实验分离各项影响，不把全部性能差距归因于 mask 或数值合并。

<a id="npu-capability-gaps"></a>

## NPU Welford 的能力缺口与验证方向

下表基于环境表中 `perf/welford-dev` 的明确提交。前三项已有源码或精度结果支持；
后三项记录当前用例暴露的优化方向，尚未通过修改后的实现验证收益。
表内源码路径相对 `torch_npu/_inductor/`，逐项配置和计时见前面的生成行为与开关对照。

| 能力 | 当前分支的证据 | 需要完成的工作 |
| --- | --- | --- |
| 跨 program 分块 | `ir.py:48` 排除 Welford；full_reduction 为 1 个 program、1024 轮 | 接通小 M、大 R 的部分统计与合并 |
| 完整的 combine codegen | `codegen/triton.py:4745` 的 persistent 分支明确抛错 | 补齐该分支，或显式使用循环路径并验证 |
| 数值稳定的合并 | `runtime/triton_helpers.py:138` 使用原始矩相减；tail_block 精度失败 | 稳定合并 mean/m2/count，验证大均值和尾块 |
| 按工作量选择 split | `ir.py:9` 取最小轴长，`:71` 只为 M=1 考虑拆分 | 结合 M、R、核数与合并成本验证策略及终止条件 |
| tile 与循环组织 | InstanceNorm 开启时共 50 轮，关闭时共 39 轮 | 保持 Welford 开启，对比固定 tile 和循环配置 |
| 统计与输出融合 | GroupNorm 为两个 kernel，eager 为一个；compiled 统计本身也慢 | 查明未融合原因，同时优化统计阶段 |

“按工作量选择 split”还涉及多组统计场景。GPU 的 `choices.py:500` 根据 M 与 SM 数决定是否拆分；
本轮 M=64 的 BatchNorm 拆成每组 7 份，M=256 的 large 项保持每组 1 份。
NPU 当前 M>1 直接返回 split=1。这个代码差异说明现有策略不能覆盖 GPU 的选择范围，
但尚不能证明 NPU 上这些场景都应拆分；需要针对实际核数、tile 和合并成本验证。

分块和稳定合并的验收见 [`num_splits` 方案](#npu-welford-split)；
融合、编译模式和后端优化的固定配置对照见[性能归因](#npu-perf-attribution)。
GPU 实现收益及其归因边界见[GPU 证据汇总](welford-large-reduction-cuda-performance.md#gpu-benefit-evidence)。

## 用例设计与“减少遍历”的准确含义

输入 shape、R 的计算和 Norm 调用语义正确，但这组脚本有明确的解释边界：

| 项目 | 当前 12 项的实际结论 |
| --- | --- |
| 两项 LayerNorm | 都是 M=8192、R=8192，只是前导维分组不同 |
| RMSNorm large | R 不变，M 减半；RMSNorm 本身不验证 Welford |
| BatchNorm large | R 从 100352 减到 50176，M 从 64 增至 256 |
| GroupNorm | G=8，含仿射；R 分别为 12544、32768 |
| InstanceNorm | 无仿射，每样本每通道统计；R 为 6400、16384 |
| full_reduction | 返回 var/mean 两个标量，correction=0 |
| tail_block | 同时覆盖尾块与大均值精度压力，原脚本却没有正确性断言 |
| 标题中的“开/关” | 原脚本只比较 eager 与开启 Welford 的 compiled，没有关闭对照 |
| 性能断言 | 5% 是验收门槛，不能说明输出正确或证明 Welford 的收益 |

“减少统计输入遍历”有源码依据，但比较对象需要明确。
PyTorch `cf30153…` 的 `torch/_inductor/lowering.py:7053` 先求 mean，
再计算 `(x-mean)**2` 并 sum；`var_mean_welford_` 则生成一次 mean/m2/count 规约。
NPU 对应代码为 `lowering.py:567` 与 `:606`，开关选择位于 `:667–672`。
两步统计的第二阶段依赖第一阶段的 mean；Welford 有机会减少一次重新扫描。

当前 tail_block 的实际生成代码给出了具体例子：关闭时三次输入 load 循环，
分别用于 mean、中心化平方和、归一化输出；开启时为统计、输出两个循环。
但它们的时间几乎相同，开启路径还出现精度问题。
因此“少一个输入扫描”既不保证更快，也不替代正确性检查。
输入已在片上缓存时，源码中的重新访问也不必等于重新读取 HBM。

CUDA eager 的 full_reduction 本身就使用 Welford：
`aten/src/ATen/native/ReduceOps.cpp:2037` → `std_var_mean_out` → `std_var_stub`，
由 `cuda/ReduceMomentKernel.cu:71` 注册到使用 `WelfordOps` 的实现（第 15 行）。
它不能当作“两步统计”的对照。上游 12 项的实际默认路径和 eager 证据见
[GPU 文档](welford-large-reduction-cuda-performance.md)。

性能表已按正确口径复算。实现侧优先修正原脚本的汇总、修复稳定合并、接通 full_reduction 的并行拆分，
再按各项生成代码检查 tiling 与融合。本文只记录已有实测与适配方案，未修改脚本或后端实现。
