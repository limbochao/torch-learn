---
title: A5 大规约 Norm 的 Welford 性能、计时漏计与精度问题
---

# A5 大规约 Norm 的 Welford 性能、计时漏计与精度问题

2026-11-29 完成 `perf/welford-dev` 的 12 个固定 FP32 用例。当前结果有三项需要先纠正：

- 原脚本在两项 BatchNorm、两项 InstanceNorm 上漏计 eager 的重复 `Fill`。
  修正后，InstanceNorm large 的 Inductor 为 14.963 μs，eager 为 18.975 μs，实际是 Inductor 更快。
- full_reduction 的 1016.512 μs 来自单 program 内的 1024 轮规约；
  关闭 Welford 后启用分块规约，降到 28.875 μs，精度通过。
- tail_block 开启 Welford 时精度失败，出现 23,450,833 个非有限输出。
  这项耗时不能作为正确实现之间的性能比较。关闭 Welford 后 FP64 参考检查通过。

另外，两个 RMSNorm 计算平方和，没有使用 Welford。不能把它们的差距归因于这个算法。
[RTX 4090 实测](welford-large-reduction-cuda-performance.md)已完成对应 12 项，
CUDA 的算法路径、拆分和 eager 实现需要单独看，不能直接套用 NPU 结论。

[NPU 能力对照](#npu-capability-gaps)汇总已确认的实现缺口、源码位置和待验证的优化方向；
[分块适配入口](#npu-welford-split)说明为什么需要同时处理 `num_splits` 与 Welford 合并。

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

## 12 项实测结果

时间为 10 次 forward 内设备 kernel 的总 duration / 10，不含主机提交与同步等待。
编译、预热、输入构造、精度检查均不计时。比值为 eager / Inductor × 100%。
两项 BatchNorm、两项 InstanceNorm 使用修正后的 eager 时间。
[性能 CSV](assets/welford-large-reduction/npu-perf-summary.csv)同时保存原 Avg 口径、
修正口径和用户原始报表，避免把不同采集批次混在一起。

| 用例 | R | Welford 开启 μs | eager μs | 比值 | 精度 |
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

## 当前哪些用例确实统计错误

原始 `parse_op_statistic` 对每个 OP Type 的 `Avg Time(us)` 相加。
本轮两项 BatchNorm 的每次 forward 明细为 `Fill → Fill → BatchNormV3`；
两项 InstanceNorm 为四次 `Fill` 后接一次 `BatchNormV3`。
它们分别在 10 次采集中产生 20、40 次 Fill，但 Avg 只代表一次 Fill。

| 用例 | Fill Count | BatchNormV3 Count | 原 sum(Avg) μs | sum(Total)/10 μs | 少计内容 |
| --- | ---: | ---: | ---: | ---: | --- |
| batchnorm | 20 | 10 | 27.846 | 29.3852 | 每轮 1 次 Fill |
| batchnorm_large | 20 | 10 | 37.572 | 39.4920 | 每轮 1 次 Fill |
| instancenorm | 40 | 10 | 12.880 | 17.3780 | 每轮 3 次 Fill |
| instancenorm_large | 40 | 10 | 14.315 | 18.9752 | 每轮 3 次 Fill |

例如 batchnorm 的统计为 BatchNormV3 Total=263.088 μs、Count=10，
Fill Total=30.764 μs、Count=20。因此一次 forward 为
`(263.088+30.764)/10=29.3852 μs`，不是 `26.308+1.538=27.846 μs`。
这是当前用例的实际漏计，不是对计时方法的泛化推论。

其余 8 项首轮两侧各 OP Type 的 Count 均为 10；两项 GroupNorm 的两个 compiled 类型
也各为 10。它们的 sum(Avg) 与 sum(Total)/10 在 CSV 截断精度内一致，未发现这种漏计。
首轮 24 份明细及补充对照的 24 份明细，在按统计 Count/Total 对齐后均为同一 stream，
未发现 kernel 时间重叠。
[kernel CSV](assets/welford-large-reduction/npu-kernel-summary.csv)保留这些计数和每轮贡献。

部分单 kernel 明细有 11 行，而统计表为 10 次；后 10 行之和与统计 Total 对齐。
额外一行没有计入性能表。不能把未对齐的 11 条明细直接除以 10。
用户给定旧表只有汇总值，缺少对应 Fill 明细，不能拿本轮 Fill 均值直接修正旧表。

关闭 Welford 的 full_reduction 是另一条单独核验的路径：合并 kernel 每轮调用两次，
Count=20。其原 Avg 汇总为 27.623 μs，修正后为 28.8749 μs；
这不改变“首轮开启 Welford 的 full_reduction 没有漏计”的结论。

## 每项差距对应的实际生成行为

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
eager 均为 56 block 的 LayerNormV4。这里没有 compiled 额外 kernel 的开销，
也没有相对 eager 少一次输入扫描的证据；需要看开关对照中的统计工作与 tile 变化。

**RMSNorm 两项。** 生成代码只有 `x*x`、sum、rsqrt、乘 weight，没有 Welford helper。
普通项 X1BLOCK=40、X1BLOCK_SUB=2、R2BLOCK_SUB=4096；
large 项 X1BLOCK=24、X1BLOCK_SUB=8、R2BLOCK_SUB=2048。
两侧都为单 kernel，差距发生在平方和、输出与调度实现内部。
large 项只减少 M，没有增加 R；不能根据名称把它理解为更长的规约。

**BatchNorm 两项。** 实际选中的 compile_mode 均为 `simt_only`。
普通项 XBLOCK=2、R0_BLOCK=1024，两个通道一起做 98 轮；
large 项 XBLOCK=1、R0_BLOCK=2048，每通道做 25 轮，最后一轮有 mask。
每轮 Welford 维护 mean、m2、weight 三份状态，后轮依赖前轮结果，
中间表示保留 `new_mean = mean + (value-mean)/new_weight` 的除法。
随后再次扫描输入进行归一化；地址由 `r%3136 + 3136*c + stride_n*(r//3136)` 构造。
这里能确认长循环、状态更新和非连续跨批次寻址，不能在缺少 CANN 内部源码的情况下
宣称 eager 使用了某一种方差算法。关闭对照保持相同的 XBLOCK、R0_BLOCK 和编译模式，但增加为三次输入遍历，
普通项从 68.562 变为 80.558 μs，large 从 123.223 变为 135.527 μs。
这两项在本轮开启 Welford 反而更快。因此，相对 eager 的劣化不能说成 Welford 开关造成，
应针对这条 SIMT 长循环 Norm 实现继续优化；本轮没有固定配置强制 SIMD 的对照，
不能量化 SIMT 模式单独承担了多少差距。

**GroupNorm 两项。** 生成图把均值、m2 写入中间 buffer，另一个 pointwise kernel
读取统计量、输入、weight、bias 再输出。两项 eager 都是融合的 GroupNormSilu kernel。
普通项 compiled 统计单独就比 eager 整体慢 3.975 μs，再加输出 6.822 μs；
large 项统计 14.671 μs 已接近 eager 整体 14.711 μs，再加输出 6.741 μs。
这给出实际耗时分解；没有单独记录 scheduler 的拒绝融合原因，不把某条融合规则猜作定论。

**InstanceNorm。** eager 经 BatchNorm 路径执行四个 Fill 和一个 BatchNormV3。
compiled 把 512 行分为 32 个 program，每个 tile 含 16 行、每行 256 个 R 元素，
统计与输出各循环 25 次。它只有一个 kernel，却耗时 27.639 μs，高于 eager 完整的 17.378 μs。
因此此项不是 launch 数多，而是该融合 kernel 的统计和分块效率不足；开关对照进一步定位。

**InstanceNorm large。** compiled 的 R tile 提高到 8192，每行统计、输出各两轮，
X0BLOCK=3、X0BLOCK_SUB=1；与 eager 都报告 43 block。
eager 主 BatchNormV3 为 12.764 μs，比 compiled 的 14.963 μs 小，
但四个 Fill 合计 6.211 μs 后 eager 为 18.975 μs。
本轮按原 Avg 公式得到的“compiled 更慢”方向来自漏计 Fill，不能把这一行列为完整 forward 的劣化。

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

### GPU 已经分块，NPU 应如何接入 num_splits

GPU 的 13.117 μs 已包括第一个统计 kernel 的 11.7695 μs，以及第二个合并 kernel 的 1.3473 μs。
512 份统计各处理 16384 个元素，R tile=2048，每份循环 8 次。
这里的 split 把同一组统计交给多个 program；NPU 当前的 R0BLOCK_SUB=8192
只是一个 program 内每轮的 tile，整个输入仍由它完成 1024 轮。

实测 PyTorch 版本已经提供分块 IR，源码位置相对 `torch/_inductor/`：

| 位置 | 已有行为 |
| --- | --- |
| `ir.py:2627`、`:2642` | `WelfordReduction.create` 调用 `Reduction.num_splits`；split>1 时进入多阶段规约 |
| `ir.py:2726` | 按 ceil(R/split) 建立每份规约，产生 mean、m2、count 三个中间结果 |
| `ir.py:2762` | 创建第二阶段 `welford_combine`，读取部分统计并合并 |
| `ir.py:2702` | 不能整除时通过 combine 和 mask 处理尾部，使无效输入不计入 count |

NPU 的 `torch_npu/_inductor/ir.py:85` 替换了 `Reduction.num_splits`，所以适配入口可以复用。
当前实现需要配套解决以下问题，源码位置相对 `torch_npu/_inductor/`：

1. `ir.py:48` 排除了 `welford_reduce` 和 `welford_combine`。
   建议先为本例这种静态 M=1、大 R 的第一阶段开启拆分，最终合并先保持 split=1。
   `ir.py:9` 的现有策略只取大于 1 的规约轴长的最小值；分块数量还需要结合每份工作量、
   NPU 核数和合并开销验证，不能直接固定为 GPU 的 512。
2. `codegen/triton.py:4546` 的 persistent 分支中，`:4745` 对 `welford_combine` 明确抛错。
   persistent 在这里指不通过循环分多轮处理规约轴的代码路径。
   循环路径的 `:4238` 已有 combine 状态更新，但不能据此认为所有合并模式都已支持。
   需要补齐 persistent 分支，或显式选择循环路径并验证；当前未运行放开 split 后的编译实验。
3. 循环路径最终在 `codegen/triton.py:4256` 调用 NPU 的 `welford` helper。
   `runtime/triton_helpers.py:138` 把中心化状态转成原始平方和再相减，存在下节已实测的精度问题。
   分块实现需要稳定合并 mean/m2/count；m2 是中心化平方差和，count 是各块有效元素数。
   尾块长度不同时，不能直接平均各块的方差，上游的 mask 和 count 语义需要保留。

第二阶段仍调用 `WelfordReduction.create`，因此拆分策略还需要明确终止条件。
不能把两个 Welford 类型从排除列表删除后直接复用 `min(axis_length)`：
对于 M=1、R=S 的合并阶段，这会再次返回 split=S，最终又创建相同的 R=S 合并。
这是源码调用关系能推导出的递归问题；尚未作为运行时失败进行复现。
初步方案让最终合并返回 split=1，可明确结束拆分。

28.875 μs 属于关闭 Welford 后的四次 kernel 路径，尚无 NPU 分块 Welford 的实测耗时。
验证拆分收益时应保持 Welford 开启，对比 split=1 与 split>1，记录各阶段时间、grid、tile 和精度。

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

BatchNorm 两项已选择 `simt_only`，状态更新分别循环 98、25 轮。
同 tile、同编译模式的关闭对照分别从 68.562、123.223 μs 增至 80.558、135.527 μs，
所以这两项已有 Welford 开启路径较快的证据，仍慢于 eager 的部分要继续定位循环和输出实现。
尚未做固定配置的 SIMT/SIMD 对照，不能将差距直接判定为缺少 SIMD 能力。

后续验证应分别回答以下问题，避免将功能修复与调度变化的收益混为一项：

| 验证目标 | 对照方式 | 需要记录的结果 |
| --- | --- | --- |
| 分块是否消除单 program 长循环 | Welford 始终开启，比较 split=1 与 split>1 | 分块和合并各自耗时、program 数、tile、完整精度 |
| 合并是否正确且稳定 | 覆盖原 full_reduction、非整除长度、大均值小方差输入 | mean/var 的 FP64 对照、有效 count、非有限值数 |
| persistent 与循环合并是否可用 | 明确选中两种 codegen 路径，检查生成代码 | 编译与运行结果、两种路径的精度和耗时 |
| tile 或融合是否贡献收益 | 固定统计算法，每次只改变一个可控制的配置 | 实际选中配置、阶段耗时；融合验证还需调度证据 |

上述是适配和实验方案，当前文档仍记录原分支实测，没有声称这些能力已经补齐。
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
NPU 对应代码为 `lowering.py:566` 与 `:606`，开关选择位于 `:655`。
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

当前优先级应是修正统计汇总、修复 tail_block 的稳定合并、支持 full_reduction 的并行拆分，
再按各项生成代码检查 tiling 与融合。本文只归档验证与分析，不包含后端算法修复。
