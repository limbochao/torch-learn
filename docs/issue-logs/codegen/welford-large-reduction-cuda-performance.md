---
title: RTX 4090 大规约 Norm 的默认 Welford 路径与性能实测
---

# RTX 4090 大规约 Norm 的默认 Welford 路径与性能实测

2026-11-29 在 RTX 4090 上完成 12 个固定 FP32 用例：全部精度通过，
本轮 Inductor 的设备 kernel 时间均小于 eager。full_reduction 为 13.117 / 13.814 μs，
没有复现 NPU 上约 1 ms 的单 program 全规约。
CUDA 生成代码把该规约拆成 512 个部分统计，再用一个 kernel 合并。

这组结果比较的是上游 Inductor 默认实现和 CUDA eager，不能视为“Welford 开关”的收益。
10 个方差场景实际生成了 Welford；两个 RMSNorm 仅计算平方和。
LayerNorm、GroupNorm、InstanceNorm、full_reduction 的 CUDA eager 本身也采用 Welford。
BatchNorm eager 实际调用 cuDNN，不能仅凭 kernel 名确认其内部统计公式。

[收益证据汇总](#gpu-benefit-evidence)列出并行拆分、融合和线程布局各自有哪些实测支持；
NPU 需要补齐的分块、合并与调度能力见[能力对照](welford-large-reduction-npu-performance.md#npu-capability-gaps)。

测试入口是 [CUDA 测试脚本](../../../scripts/tests/welford/test_welford_norm_perf_cuda.py)，
对应 [原始 NPU 脚本](../../../scripts/tests/welford/test_welford_norm_perf.py) 的 12 个固定场景。
[NPU 实测与分析](welford-large-reduction-npu-performance.md)单独记录，包含当前用例的实际计时漏计
和 tail_block 精度失败；这些 NPU 问题没有在本轮 CUDA 用例中复现。

## 环境与计时

| 项目 | 实际值 |
| --- | --- |
| GPU | RTX 4090，compute capability 8.9，128 SM，L2 72 MiB |
| Python / PyTorch | 3.12.3 / 2.13.0+cu126 |
| PyTorch 提交 | `cf30153c4c131c8164ee7798e5022d810682e2cb` |
| CUDA / Triton / cuDNN | 12.6 / 3.7.1 / 9.10.2 |
| 测试脚本提交 | `8142f6f7` |
| compile | backend=inductor，mode=default，fullgraph=True，dynamic=False |
| 数据 | 连续 FP32、seed=0、仅 forward、no_grad、eps=1e-6 |
| 采集 | 预热 10 次；wait=1，warmup=1，active=10，repeat=1，skip_first=1 |

计时为 10 次 forward 内 CUDA kernel 的总 duration / 10，单位 μs，不包括 CPU 提交、
同步等待和 memcpy。编译、预热、数据生成、精度检查均在计时区间之外。
普通用例使用 rtol=1e-4、atol=1e-5 与 eager 对比；tail_block 对完整输入分块构造 FP64 参考，
分别校验 eager 和 Inductor，使用 rtol=1e-3、atol=5e-3，拒绝 NaN。

测试卡有其他进程常驻显存，启动前计算利用率为 0，剩余显存足够；本次不是整卡独占测试。
保留了 GPU 遥测和各次 kernel 时间，不能用本轮单次采集保证其他负载、时钟条件下的精确收益。
全量 trace、生成代码、编译缓存和日志保存在仓库外；仓库仅收录最终结果和分析。

## 12 项结果

比值为 eager / Inductor × 100%，大于 100% 表示本轮 Inductor 更快。
最后一列为每次 forward 的 kernel 数，顺序是 Inductor/eager。
[性能 CSV](assets/welford-large-reduction/cuda-perf-summary.csv)保留 shape 和 M；
[kernel 汇总 CSV](assets/welford-large-reduction/cuda-kernel-summary.csv)保留耗时、Count、grid、block。

| 用例 | R | Inductor μs | eager μs | 比值 | kernel 数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| layernorm | 8192 | 580.762 | 834.907 | 143.76% | 1/1 |
| layernorm_large | 8192 | 580.363 | 833.084 | 143.55% | 1/1 |
| rmsnorm | 8192 | 144.072 | 184.711 | 128.21% | 1/1 |
| rmsnorm_large | 8192 | 20.672 | 25.404 | 122.89% | 1/1 |
| batchnorm | 100352 | 26.541 | 29.904 | 112.67% | 3/1 |
| batchnorm_large | 50176 | 107.522 | 132.694 | 123.41% | 1/1 |
| groupnorm | 12544 | 9.590 | 13.197 | 137.60% | 3/3 |
| groupnorm_large | 32768 | 10.016 | 18.857 | 188.28% | 3/3 |
| instancenorm | 6400 | 8.224 | 17.168 | 208.76% | 1/3 |
| instancenorm_large | 16384 | 10.486 | 14.921 | 142.29% | 3/3 |
| full_reduction | 8388608 | 13.117 | 13.814 | 105.32% | 2/1 |
| tail_block | 8191 | 585.180 | 880.535 | 150.47% | 1/2 |

两项 LayerNorm 的 M=8192、R=8192 相同，生成 kernel 和配置也相同，耗时接近。
RMSNorm 的 large 项只是 M 从 2048 减到 1024，R 不变；不能按名称理解成更大规约。
其两侧耗时都不是简单减半，本次没有采集缓存命中率，因此不把差值直接归因于缓存。
BatchNorm 的 large 项 R 从 100352 减到 50176，M 从 64 增到 256；总元素数反而增加一倍。

## 实际使用的算法与拆分

M 是独立统计组数，R 是每组元素数；split 表示把一组统计交给多个 program，
再合并部分均值、中心化平方差和、计数。program 对应 GPU 的一个线程块。
R0_BLOCK 是 program 每轮处理的规约 tile，循环次数为 ceil(分块后的 R / R0_BLOCK)。

| 用例 | 第一阶段 grid | 第一阶段 R | R0_BLOCK | 循环次数 | 默认统计路径 |
| --- | ---: | ---: | ---: | ---: | --- |
| layernorm | 8192 | 8192 | 8192 | 1 | Welford，融合输出 |
| layernorm_large | 8192 | 8192 | 8192 | 1 | 同上 |
| rmsnorm | 2048 | 8192 | 2048 | 4 | 平方和，融合输出 |
| rmsnorm_large | 1024 | 8192 | 2048 | 4 | 同上 |
| batchnorm | 448 | 14336 | 2048 | 7 | 64×7 分块 Welford，再合并、输出 |
| batchnorm_large | 256 | 50176 | 2048 | 25 | Welford，融合输出 |
| groupnorm | 256 | 6272 | 2048 | 4 | 128×2 分块 Welford，再合并、输出 |
| groupnorm_large | 256 | 8192 | 2048 | 4 | 64×4 分块 Welford，再合并、输出 |
| instancenorm | 512 | 6400 | 2048 | 4 | Welford，融合输出 |
| instancenorm_large | 256 | 8192 | 2048 | 4 | 128×2 分块 Welford，再合并、输出 |
| full_reduction | 512 | 16384 | 2048 | 8 | 512 份 Welford，再合并 |
| tail_block | 8192 | 8191 | 2048 | 4 | Welford，最后一个 tile 有 mask，融合输出 |

这些是实际生成代码、缓存选中的配置和 trace launch geometry 的交叉核对结果。
第一阶段均使用 512 threads/block；两个常规 LayerNorm 的 eager 为 128 threads/block。
融合输出的 kernel 在完成统计后再遍历输入写出归一化值；上表只列统计阶段的循环次数。
分块后的合并阶段生成 `welford_combine`，仍使用 Welford 合并，不是重新读取原始输入。

源码链为 `torch/_inductor/lowering.py:7079` 的 `use_two_step_variance`：
这些 FP32 大规约不走 tiny reduction 的两步统计分支，而进入 `var_mean_welford_`。
`ir.py:2626` 的 `WelfordReduction.create` 询问 split，分块实现位于 `ir.py:2729`；
`choices.py:500` 在 M≥2×SM 时不拆分，较少输出时按每个设备的线程量选择 split。
本机 128 SM，所以 M=256 的 batchnorm_large 不拆，M=64 的 batchnorm 拆成 7 份。
这也说明只比较 R 不能判断并行策略。

<a id="gpu-benefit-evidence"></a>

## GPU 性能收益的证据与归因范围

本次已经测得默认 Inductor 比 eager 快，并核对了生成代码和逐 kernel 耗时。
其中多个 eager 实现也使用 Welford，因此下面解释的是这组 GPU 实现的差异。
“同一实现改用 Welford 后是否更快”还需要单独的算法对照。

下表耗时单位为 μs，来自上文链接的性能与 kernel CSV；统计加合并的耗时按 CSV 原始精度求和。

| 场景 | 已确认的执行差异与耗时 | 当前能解释到的范围 |
| --- | --- | --- |
| GroupNorm | 统计块 128→256；eager 统计 6.461，Inductor 统计加合并 4.659 | 已定位统计阶段节省；两侧均为 3 个 kernel |
| GroupNorm large | 统计块 64→256；统计 11.523→3.571，加合并 1.033 | 统计加合并节省 6.919，解释大部分总体差值 |
| InstanceNorm | 统计、invstd、输出由 3 个 kernel 融合为 1 个；17.168→8.224 | 已确认融合及整体收益，尚未分离融合的独立贡献 |
| InstanceNorm large | 统计块 128→256；统计加合并 4.867，对照 eager 统计 6.934 | 两侧均为 3 个 kernel，统计和输出阶段都缩短 |
| tail_block | eager 分开统计、输出，Inductor 保持融合；880.535→585.180 | 已确认带尾块的融合实现更快，且完整 FP64 校验通过 |
| full_reduction | Inductor 为 512 份统计加合并，13.117；eager 384 块，13.814 | 两侧均并行执行 Welford；不能把差值都归于 split 数量 |
| BatchNorm | eager 64 块，Inductor 448 份统计；29.904→26.541 | 已确认并行度变化；cuDNN 内部阶段没有单独计时 |
| LayerNorm 两项 | 两侧均单 kernel、同 grid；每块线程数 128→512 | 已确认布局差异，尚未用固定配置实验分离收益来源 |
| BatchNorm large | 两侧均 256 块、512 线程；132.694→107.522 | 已确认整体收益，具体 kernel 内部差距尚未定位 |
| RMSNorm 两项 | 两侧均计算平方和，没有 Welford | 性能差距属于 RMSNorm 实现，不计作 Welford 收益 |

GroupNorm large 提供了阶段计时证据：统计加合并比 eager 统计少 6.919 μs。
但这些阶段内部的 tile 和规约实现也不同，这个数值不是只修改 split 参数的单变量收益。
InstanceNorm 和 tail_block 则有实际融合差异；当前记录能确认融合后的整体时间，
没有单独测量 launch、中间 buffer 访问和算术各自节省了多少。

要进一步回答算法本身的收益，需要在 GPU 上比较 Welford 与中心化两步统计，
尽量固定 split、tile、线程数和输出融合方式，并检查实际生成代码是否满足这些条件。
两种统计方法的输入扫描与算术工作本来就不同，应作为比较内容保留。
若编译器同时改变了拆分或融合，应记录为完整编译路径的差异。
这些控制实验尚未执行，当前表格不包含 GPU Welford 关闭结果。

## 逐项性能解释

**LayerNorm 两项：** eager 与 Inductor 均为单 kernel、8192 个线程块，均使用 Welford。
Inductor 的 R0_BLOCK=8192，整行统计只有一轮；eager 的向量化 kernel 每块 128 线程，
Inductor 每块 512 线程。实际 PTX 仍有统计和输出的两组输入 load，
不能把 834.907→580.762 μs 解释成“比 eager 少一次输入遍历”。
已确认差异是线程布局和具体规约实现；未做单变量配置实验，不单独量化各因素的贡献。
第二项复用相同 kernel，833.084→580.363 μs，与相同 M/R 的预期一致。

**RMSNorm 两项：** 两侧均为融合平方和与输出的单 kernel，完全没有 Welford。
eager 的模板参数为 `rms_norm=true`；Inductor 的生成代码为乘方、sum、rsqrt 和乘 weight。
两项使用相同 R0_BLOCK=2048、512 线程配置，对照 eager 的 128 线程。
184.711→144.072 μs 和 25.404→20.672 μs 是这些 RMSNorm 实现的差距，不能记作 Welford 收益。

**BatchNorm：** eager 的 cuDNN kernel 使用 64 个线程块，29.904 μs；
Inductor 拆成 448 个部分统计，统计 10.976 μs、合并 1.123 μs、输出 14.442 μs，
总计 26.541 μs。拆分增加了统计阶段的并行工作，同时引入合并和独立输出 kernel。
本轮总体快 3.363 μs；cuDNN 内部阶段没有分别计时，不能声称每个阶段都更快。

**BatchNorm large：** 两侧均为 256 个线程块、512 线程的融合 kernel，
Inductor 每块处理一组 R=50176，统计和输出各循环 25 次。
总时间 132.694→107.522 μs；这里没有“拆分更多 program”的差异，
不能复用前一项的解释，也不能从 cuDNN kernel 名推断其 Welford 细节。

**GroupNorm：** eager 的统计、仿射参数准备、输出分别为 6.461、1.424、5.312 μs。
Inductor 为分块统计、合并、融合仿射输出，分别为 3.587、1.072、4.931 μs。
统计由 128 块扩成 256 块、每块规约长度减半，是生成代码确认的并行差异。
两侧都为 3 个 kernel，主要可见节省来自统计阶段，不能归因于减少 kernel 数。

**GroupNorm large：** eager 只有 64 个统计块，统计占 11.523/18.857 μs；
Inductor 将每组拆成 4 份，256 个统计块的时间为 3.571 μs，
加上合并 1.033 μs、输出 5.411 μs 后为 10.016 μs。
统计加合并较 eager 的统计少 6.919 μs，解释了本项大部分总体差值。

**InstanceNorm：** eager 经 reshape 调用 native BatchNorm，
统计、计算 invstd、输出分别为 7.587、1.155、8.426 μs；
Inductor 在一个 512 块 kernel 内完成统计与输出，总计 8.224 μs。
两侧统计组数相同，此项可见差异是从 3 个 kernel 融合为 1 个。

**InstanceNorm large：** eager 的统计 6.934 μs、invstd 1.165 μs、输出 6.822 μs；
Inductor 将 128 组各拆成 2 份，统计 3.802 μs、合并 1.065 μs、输出 5.619 μs。
两侧均为 3 个 kernel，收益来自不同的统计拆分和输出实现；不是减少 kernel 数。

**tail_block：** eager 因 8191 不满足向量化入口的宽度整除条件，
改为独立统计 323.621 μs 和输出 556.915 μs；Inductor 仍融合为一个带 mask 的 kernel，
585.180 μs。尾块只屏蔽最后一个元素，不代表必须再启动一个 kernel。
大均值输入的完整 FP64 对照通过，性能表比较的是达到本测试容差的输出。

## full_reduction 为什么没有 NPU 的严重劣化

CUDA eager 实际 kernel 为 `reduce_kernel<...,WelfordOps<...>>`，
grid=[1,384,1]，共 384 个线程块，13.814 μs；Inductor 使用 512 个部分统计块，
11.770 μs，再用一个合并块耗时 1.347 μs。两侧都让多个线程块参与输入扫描。

NPU 分支的已生成实现则只有 1 个 program，内部执行 1024 轮，每轮 8192 个元素。
CUDA 的 512 份各处理 16384 个元素，每份只循环 8 轮，每轮 2048 个元素；
第二个 kernel 只合并 512 份统计。这个差异来自 Welford 是否允许 split，
不能用“GPU 更适合 Welford”替代具体代码解释。

第一阶段的三个输出为各块 mean、m2、count；m2 是中心化平方差和。
第二阶段把它们合并为完整均值、方差。下面只省略环境 metadata 和 Python wrapper，
保留实际 kernel 主体格式：

```python
@triton.jit
def triton_red_fused_var_mean_0(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 512
    r0_numel = 16384
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 16384*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x0), tmp2, xmask)
    tl.store(out_ptr1 + (x0), tmp6, xmask)
    tl.store(out_ptr2 + (x0), tmp7, xmask)
```

```python
@triton.jit
def triton_per_fused_var_mean_1(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 512
    R0_BLOCK: tl.constexpr = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_0 = r0_index
    tmp0 = tl.load(in_ptr0 + (r0_0), None, eviction_policy='evict_first')
    tmp1 = tl.load(in_ptr1 + (r0_0), None, eviction_policy='evict_first')
    tmp2 = tl.load(in_ptr2 + (r0_0), None, eviction_policy='evict_first')
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7, tmp8, tmp9 = triton_helpers.welford(tmp3, tmp4, tmp5, 1)
    tmp10 = tmp7[:, None]
    tmp11 = tmp8[:, None]
    tmp12 = tmp9[:, None]
    tmp13 = tl.full([1, 1], 8388608.0, tl.float32)
    tmp14 = (tmp11 / tmp13)
    tl.store(in_out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp14, None)
    tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp10, None)
```

## “少一次统计扫描”为什么不保证比 eager 快

两步方差需要先算 mean，再用 mean 算中心化平方和；Welford 用一轮输入统计更新
mean、m2、count。这只是在比较两种统计算法。
本次 full_reduction 两侧都用 Welford，LayerNorm 两侧也都用 Welford，
所以不能假设 eager 有多出来的一次统计扫描。

`lowering.py:7080` 的注释明确指出 Welford 每个元素的运算更多；
`codegen/triton.py:4874` 还说明 persistent reduction 可以复用已载入的数据，
两次算术规约不增加输入访存，因而允许 `welford_reduce_fallback`。
本次 12 项的实际 variance 第一阶段均生成 `triton_red` Welford，没有走这条 fallback；
不能把这个通用分支描述成当前用例已经发生的行为。

与 eager 路径对应的源码证据如下，提交均为上述 PyTorch 构建提交：

| 源码位置 | 本次核对内容 |
| --- | --- |
| `aten/src/ATen/native/cuda/layer_norm_kernel.cu:130` | `rms_norm=false` 更新 Welford；true 分支只累加 x² |
| 同文件 `:187`、`:250` | 向量化 LayerNorm 的统计和输出实现 |
| 同文件 `:1153` | 宽度满足 vec_size 整除才进入向量化路径，否则统计、输出分开 |
| `aten/src/ATen/native/cuda/group_norm_kernel.cu:44` | GroupNorm eager 的 `WelfordOps` |
| `aten/src/ATen/native/Normalization.cpp:731` | InstanceNorm reshape 后调用 BatchNorm |
| `aten/src/ATen/native/cuda/Normalization.cuh:285` | native BatchNorm 的 Welford 统计 |
| `aten/src/ATen/native/cuda/ReduceMomentKernel.cu:15` | var_mean 的 CUDA eager 使用 `WelfordOps` |
| `torch/_decomp/decompositions.py:1946` | RMSNorm 分解为平方和，不调用 var_mean |
| 同文件 `:2077` | BatchNorm training 分解中的 `torch.var_mean` |

## 当前 12 项有没有统计错误

逐份核对了 24 个 trace：每份有 10 个 CPU `ProfilerStep#3..12`，
以及同名的 10 个 GPU annotation；后者是同一批 forward 的设备标注，不是额外 10 次执行。
所有设备 kernel 均在同一 stream 内顺序执行，无互相重叠。
各实际 kernel 名的 Count 全部为 10；因此本轮 `sum(各 kernel 的 Avg)`
与 `sum(所有 kernel duration)/10` 数值相同，没有发现同名 kernel 重复调用造成的漏计。

这是针对本次 GPU 数据的核验；NPU 的 `op_statistic.csv` 按 OP Type 聚合，
是否发生同类算子合并需用 NPU 的实际 Count 判断，不能由 GPU 结果代替验证。
脚本最终输出 `12 passed`；性能门槛未启用，PASS 表示精度和采集有效性通过。
