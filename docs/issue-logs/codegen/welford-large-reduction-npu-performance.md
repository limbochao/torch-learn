---
title: A5 大规约 Norm 的 Welford 性能与计时核验
published: false
---

# A5 大规约 Norm 的 Welford 性能与计时核验

分析对象是 `perf/welford-dev` 上原始脚本的 12 个固定 FP32 用例，均满足 `R > 4096`。
`M` 表示独立统计组数，`R` 表示每组参与均值/方差或平方和计算的元素数。


当前状态：环境和分支已对齐，12 项正式复测尚未完成。目标环境的健康可用卡持续有其他任务，
已有一次 full_reduction 采集在发现争用后中止，仅保留生成代码与 profiler 的结构证据。
下表性能数字来自原始报表，本次未把它们标为复测结果。具体 kernel 瓶颈、精度和统计核验
需要在空闲卡上完成，文档暂不加入公开索引。

原始测试为 [test_welford_norm_perf.py](../../../scripts/tests/welford/test_welford_norm_perf.py)。
核验入口为 [run_welford_norm_audit.py](../../../scripts/tests/welford/run_welford_norm_audit.py)，
[运行说明](../../../scripts/tests/welford/README.md)包含 12 个 case tag 和产物口径。

## 原始报表与逐项验证状态

单位为 us，比值为 `eager / Inductor × 100%`。本表只转录给定报表；各行比值按该公式核对无误。

| 用例 | R | Inductor 开启 Welford | eager | 比值 | 本次验证状态 |
| --- | ---: | ---: | ---: | ---: | --- |
| layernorm | 8192 | 405.772 | 371.536 | 91.56% | 待采集 kernel、计时与精度 |
| layernorm_large | 8192 | 406.159 | 373.454 | 91.95% | 待采集 kernel、计时与精度 |
| rmsnorm | 8192 | 85.870 | 22.733 | 26.47% | 平方和路径；实际瓶颈待采集 |
| rmsnorm_large | 8192 | 27.257 | 12.654 | 46.42% | 平方和路径；实际瓶颈待采集 |
| batchnorm | 100352 | 71.944 | 27.226 | 37.84% | 待采集 kernel、计时与精度 |
| batchnorm_large | 50176 | 129.949 | 38.079 | 29.30% | 待采集 kernel、计时与精度 |
| groupnorm | 12544 | 18.538 | 8.066 | 43.51% | 待采集 kernel、计时与精度 |
| groupnorm_large | 32768 | 22.025 | 14.904 | 67.67% | 待采集 kernel、计时与精度 |
| instancenorm | 6400 | 27.335 | 11.686 | 42.75% | 待采集 kernel、计时与精度 |
| instancenorm_large | 16384 | 14.729 | 13.412 | 91.06% | 待采集 kernel、计时与精度 |
| full_reduction | 8388608 | 1031.431 | 16.866 | 1.64% | 已确认 1 program / 1024 次循环，需正式复测 |
| tail_block | 8191 | 487.887 | 374.010 | 76.66% | 待采集；需同时检查大均值下的精度 |

仅凭该报表不能把所有差距归因于 Welford。RMSNorm 没有中心化方差，且该表没有
Inductor 关闭 Welford 的对照。LayerNorm、BatchNorm、GroupNorm、InstanceNorm 的实际
kernel 数、tile 和耗时分布尚未取得，不能提前断言它们分别受访存、循环或融合限制。

## 用例与运行条件

| 用例 | 输入 shape | M | R | 计算内容 |
| --- | --- | ---: | ---: | --- |
| layernorm | (4, 2048, 8192) | 8192 | 8192 | 每行均值、方差、归一化、仿射 |
| layernorm_large | (2, 4096, 8192) | 8192 | 8192 | 同上 |
| rmsnorm | (4, 512, 8192) | 2048 | 8192 | 每行平方和、归一化、乘 weight |
| rmsnorm_large | (2, 512, 8192) | 1024 | 8192 | 同上 |
| batchnorm | (32, 64, 56, 56) | 64 | 100352 | 每通道跨 N/H/W 统计，training=True，无 running stats |
| batchnorm_large | (16, 256, 56, 56) | 256 | 50176 | 同上 |
| groupnorm | (16, 128, 28, 28) | 128 | 12544 | G=8，每样本每组统计，含仿射 |
| groupnorm_large | (8, 256, 32, 32) | 64 | 32768 | 同上 |
| instancenorm | (8, 64, 80, 80) | 512 | 6400 | 每样本每通道统计，无仿射 |
| instancenorm_large | (4, 32, 128, 128) | 128 | 16384 | 同上 |
| full_reduction | (1024, 8192) | 1 | 8388608 | 返回 var、mean 两个标量，correction=0 |
| tail_block | (2, 4096, 8191) | 8192 | 8191 | LayerNorm，输入为 10000+randn，含尾块 mask |

环境核对日期为 2026-11-29，设备 Ascend950PR，Python 3.11.15，PyTorch 2.13.0+cpu，
torch_npu 2.13.0.dev20261129，Triton 3.6.0，CANN 9.1.0。
PyTorch 构建提交 `cf30153c4c131c8164ee7798e5022d810682e2cb`；
torch_npu 提交 `1bfa5ec5192db1548e6fab6ac323fafaeebabc64`，与本地 `perf/welford-dev` 一致。
已比对 Welford 相关 lowering、IR、codegen、runtime helper、heuristic、config 源文件哈希。

## 采集口径

原始脚本使用 `NPU` activity，`PipeUtilization`，`Level1`，
`wait=1, warmup=1, active=10, repeat=1, skip_first=1`，共调用 16 次 forward。
核验入口复用同一套 forward、输入构造、预热与 profiler；在采集完成后另取输出做精度校验。
同一 callable 的 grad mode 保持一致，精度校验不计时。

原脚本汇总 `op_statistic.csv` 各行的 `Avg Time(us)`。
核验时逐行保留 `Count` 和 `Total Time(us)`，对照 `sum(Total Time)/10`。
当前用例实际出现 `Count != 10` 时，结合每次 forward 的调用序列判断是否存在漏计；
`Count != 10` 本身也可能提示采集边界差异，需核对后才作结论。
`kernel_details.csv` 用于核对 kernel 名、实际 Block Num、流水线指标；
其原始行数需先与统计表匹配，不能直接把未对齐的明细总和当作 10 次 forward 的结果。
这是设备算子耗时之和，不是包含主机提交和等待的端到端延迟。

## 理论遍历次数的含义

两步方差先计算 `mean(x)`，再计算 `sum((x-mean)**2)`；第二阶段依赖第一阶段的均值。
Welford 在一次输入扫描中更新 `(mean, m2, count)`，其中 `m2` 是中心化平方差和。
这说明它有机会省去统计阶段的一次输入扫描；完整 Norm 的输出仍要使用 `x` 做归一化。
如果数据已驻留片上缓存，源码中的两次访问也不必等于两次 HBM 读取。

上述比较对象是两种统计实现。eager 可以使用自己的融合、多核规约或 Welford 实现，
因此“比两步方差少一次统计扫描”不能推出“必定比 eager 更快”。
最终差距需要同时看实际 kernel 的并行划分、循环次数、输入重读和输出写回。

源码依据：`torch/_inductor/lowering.py::var_mean_sum_` 先生成 mean，再生成 diffs/sum；
`var_mean_welford_` 创建一次 WelfordReduction。NPU 对应实现位于
`torch_npu/_inductor/lowering.py::var_mean_helper_`。

这里可以用当前 full_reduction 给出明确反例：CUDA eager 的 `var_mean` 自身使用 Welford，
不能把 eager 当成“先 mean、再中心化平方和”的两遍统计基线。
这项结论来自已安装 PyTorch 对应提交的源代码，不依赖 GPU 性能测量：

| PyTorch `cf30153c4c131c8164ee7798e5022d810682e2cb` 中的位置 | 代码证据 | 能支持的结论 |
| --- | --- | --- |
| `lowering.py:7053`，`var_mean_sum_` | 先 mean，再 diffs/sum | 后一个统计阶段依赖前一个阶段 |
| `lowering.py:7079`，`use_two_step_variance` | 注释说明 Welford 每个元素运算更多，大规约可避免再次遍历 | 省遍历只是性能权衡的一项 |
| `ReduceMomentKernel.cu:15` | `using ops_t = WelfordOps<...>` | CUDA eager 的 full_reduction 已使用 Welford |
| `codegen/triton.py:4867` | persistent 非 cooperative 分支调用 `welford_reduce_fallback` | Welford IR 不一定生成 Welford 算法 |
| `codegen/simd.py:1411` | 同一个 `value` 用于 sum 和中心化平方和 | 两次算术规约可以复用已载入的 tile |

Python 文件均位于 `torch/_inductor/`；CUDA 文件位于 `aten/src/ATen/native/cuda/`。
eager 的调用链也可以直接核对：`aten/src/ATen/native/ReduceOps.cpp:2037` 的 `var_mean_out`
调用 `std_var_mean_out`，后者在第 2005 行调用 `std_var_stub`；
`ReduceMomentKernel.cu:71` 将该 stub 注册到上述 CUDA 实现。

因此，原句中的“理论收益”应限定为：相对需要重新加载输入的两步统计实现，Welford 有机会
少一次统计扫描；相对 CUDA eager 的 full_reduction，这项算法差异并不存在。
是否更快还需要比较具体的并行拆分与生成实现。本文已取得的 NPU 结构证据恰好是
compiled 只有 1 个 program，而 eager 的 Block Num 为 55；这与“统计扫描少一次”属于不同维度。
CUDA 上对应的实际 grid、kernel 数和耗时仍待采集，不能把 NPU 的结论直接移植过去。

## 用例设计的确定结论

原始输入 shape、R 计算及 Norm 调用语义与上表一致。
两个 LayerNorm 实际均为 `M=8192,R=8192`，只是前导维度分组不同，不能算两档规约规模。
`rmsnorm_large` 的 R 与 rmsnorm 相同，M 减半；`batchnorm_large` 的 R 反而减半，M 增大四倍。
这些名字不影响计时有效性，但分析时需要看 M/R，而不能只看 large 后缀。

RMSNorm 的公式为 `x * rsqrt(mean(x*x)+eps) * weight`，没有中心化方差，
所以它能比较 eager 与 Inductor 的 Norm 实现，但不能证明 Welford 的收益或劣化。
原始脚本只有 eager 与 Welford 开启的 compiled 对照，没有 Welford 关闭对照；
标题中的“开/关”与实际执行流程不一致。

原始脚本不检查输出正确性。特别是 tail_block 专门使用大均值输入，
必须补充数值校验才能把性能结果解释为正确实现之间的性能比较。
核验入口已加入普通用例 eager / compiled 对比，并为 tail_block 加入同一份 FP32 输入的
完整 FP64 CPU 参考；这些精度结果仍待正式运行。

## full_reduction 的已确认代码路径

`torch_npu/_inductor/ir.py::num_splits` 将 `welford_reduce/welford_combine` 排除在普通 split 之外。
该用例 `M=1`，最终 split=1。
实际生成代码和 best_config 中 `R0BLOCK=8388608`、`R0BLOCK_SUB=8192`，
因此整个规约只有一个 program，内部循环 `8388608/8192=1024` 次。
program 是 Triton 的一个独立调度实例；只有一个 program 就无法让其他核心分担该规约。
对照 eager 的实际 profiler kernel 为 `aclnnVarMean_ReduceVar_ReduceVar`，Block Num=55；
compiled 为 `triton_red_fused_var_mean_0`，Block Num=1。

本节结构证据来自真实生成产物；正式性能表应使用无争用完成的采集结果。

实际生成 kernel 的主体如下，省略环境 metadata 和外围 Python wrapper，保留主体原格式：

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

对应源码链为：

| 位置（torch_npu 提交见上） | 与本用例相关的行为 |
| --- | --- |
| `_inductor/ir.py:47`，`num_splits` | 普通 split 排除 Welford 类型；M=1 时返回 split=1 |
| `_inductor/runtime/triton_heuristics.py:3489` | reduction 的 runtime block 设为整个轴长度 |
| `_inductor/runtime/triton_heuristics.py:350` | grid 按 `ceil(numel / runtime_block)` 计算 |
| 实际 best_config | `R0BLOCK=8388608, R0BLOCK_SUB=8192` |
| 实际 kernel_details | compiled Block Num=1，eager Block Num=55 |

这些证据确认了两侧的并行划分差异。正式无争用结果以及关闭 Welford 的诊断对照尚未取得，
目前不量化这一差异独自解释了多少耗时，也不将中止采集的时长写入复测表。

## 当前有无计时统计错误的证据

目前只能核验中止采集已经导出的 full_reduction 统计：

| 路径 | OP Type | Count | Total Time / 10 | Avg Time |
| --- | --- | ---: | ---: | ---: |
| eager | ReduceVar | 10 | 15.9418 | 15.941 |
| compiled | triton_red_fused_var_mean_0 | 10 | 1014.8865 | 1014.886 |

两侧各一行，Avg 与 Total/10 在 CSV 截断精度内一致。这条记录没有各类型 Avg 相加导致的
重复调用漏计。其余 11 项尚未采集，当前没有证据认定它们存在统计错误。
本表用于核对统计公式，因该轮采集发现设备争用并中止，不作为正式性能复测结果。

同一中止采集的 compiled kernel_details 包含 11 行，而 op_statistic 统计 10 次；
明细后 10 行的 duration 总和恰好等于统计表 Total。额外一行不应直接加进
`sum(Total)/10` 的核对结果。额外行的产生环节尚未确认；后续以完整采集的时间边界继续核验。

## 大均值用例的数值风险与验证方式

`torch_npu/_inductor/runtime/triton_helpers.py:131` 的最终 Welford 合并没有使用
中心化合并公式，而是先转换为原始一阶、二阶矩再相减：

```python
sum_x = weight * mean
sum_x2 = m2 + weight * mean * mean
# 分别规约 sum_x、sum_x2、weight
new_mean = tl.where(total_weight == 0.0, 0.0, total_sum_x / total_weight)
new_m2 = total_sum_x2 - total_weight * new_mean * new_mean
```

可以用两个值 `9999, 10001` 解释消减：精确均值为 10000，方差为 1；
按 FP32 分步舍入后，`sum_x2=200000000`，`2*mean*mean=200000000`，相减得到 0。
这个 CPU 标量算术例子说明该合并公式的大均值风险，不能替代 tail_block 的实际 NPU 输出校验。
生成 kernel 是否经过该 helper、完整输入中有多少错误或非有限值，都应由正式产物和 FP64 对照确认。

## 尚需完成的验证

在目标环境的允许空闲卡上串行执行 12 个 tag，每项使用独立进程和新的仓库外输出目录。
按实际 kernel 逐项补齐运行时间、Count、Block Num、tile、循环与精度信息。
对明确需要区分 Welford 算法和调度影响的项再运行 `--welford off` 对照。
最终汇总表应同时列出原始 Avg 口径和有证据需要修正时的 forward 口径。

本次只新增测试/核验脚本及说明，未修改 torch_npu 算法或调度实现。
脚本语法检查和 `git diff --check` 已通过。

2026-11-29 已按优先级准备 GPU_4090 的 `pytorch-dev-gpu67` 容器：Python 3.12.3、
PyTorch 2.13.0+cu126、CUDA 12.6、Triton 3.7.1，PyTorch 提交与上表一致。
独立环境中 `pytest --collect-only` 成功收集全部 12 项；这仅证明测试入口和依赖可加载，
不是设备执行通过。容器中 NVML 报 `Unknown Error`，PyTorch 检测到 0 张 CUDA 卡，
尚未获得任何 GPU 实测数据。宿主机能识别两张卡；恢复容器设备访问后，仍需检查当时的占用。
