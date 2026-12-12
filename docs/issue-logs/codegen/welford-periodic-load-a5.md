---
title: A5 上 Welford 融合 LayerNorm 的跨行块读取
---

# A5 上 Welford 融合 LayerNorm 的跨行块读取

在 Ascend 950PR（A5）上，`v2.10.0` 开启 Welford 后，重排、残差相加和 LayerNorm 融合成一个核。
改为按完整源行读取后，这个子图每次 forward 的设备耗时中位数从
**773.17 µs 降到 16.61 µs**，加速 **46.56 倍**，比同轮 eager 的 **20.50 µs** 低 **18.98%**。
改动只针对重排输入的逐元素取数，保留 SIMD 执行方式、归约算法和输入布局。

| 同轮对照 | 每次 forward 的设备任务数 | 设备耗时中位数 (µs) | 融合核标量流水线时间中位数 (µs) |
| --- | ---: | ---: | ---: |
| Eager | 3 | 20.4965 | — |
| 上游 `v2.10.0`，索引读 | 1 | 773.1695 | 766.2410 |
| 优化分支，整周期块读 | 1 | 16.6070 | 1.5785 |

基线取自 `upstream/v2.10.0` 的 `d190e04094`。验证分支为
`perf/inductor-welford-block-load-v2.10.0`，提交 `dd82813082`。
表中每条路径各采集 64 次，只统计此子图的设备执行时间。

## 1. 融合后为什么会跨行

子图把 `values` 的前两维互换，按新顺序连续化，再重排为 `[99, 58, 480]`。
每组有 `32 × 870 = 58 × 480 = 27,840` 个元素。残差相加后，LayerNorm 沿最后一维独立归一化。

~~~python
def eager_forward(values, residual, weight, bias):
    aten = torch.ops.aten
    permuted = aten.permute.default(values, [1, 0, 2])
    contiguous = aten.clone.default(permuted, memory_format=torch.contiguous_format)
    reshaped = aten.reshape.default(contiguous, [99, 58, 480])
    summed = aten.add.Tensor(reshaped, residual)
    normalized = aten.native_layer_norm.default(summed, [480], weight, bias, 1e-6)[0]
    return (normalized,)
~~~

| 输入 | Shape | Stride（元素） | Dtype | Storage offset |
| --- | --- | --- | --- | ---: |
| `values` | `[32, 99, 870]` | `[86130, 870, 1]` | FP16 | 0 |
| `residual` | `[99, 58, 480]` | `[27840, 480, 1]` | FP16 | 0 |
| `weight`、`bias` | 各 `[480]` | 各 `[1]` | FP16 | 0 |

Eager 分别执行转置拷贝、加法和 LayerNorm。编译后 FX 仍包含 `aten.clone`，其唯一使用者是 reshape。
PyTorch 2.10 的 `torch/_inductor/lowering.py` 把 clone 表达为逐点取值，沿用上一层的 `make_loader()`。
reshape 接着把逻辑下标映射回该读取函数。本例在调度融合前的 IR 中已经按组合下标读取原输入。
只有在显式物化 clone 时，调度器才得到一个独立的连续拷贝缓冲区。

融合核的 `in_ptr0` 指向原始 `values`。固定组号 `y0`，源行 `values[i, y0, :]` 内有 870 个连续元素，
相邻源行的起点相隔 `99 × 870 = 86,130` 个元素。逻辑行 `x1` 的第 `r2` 个元素对应以下地址偏移。

~~~python
t = 480 * x1 + r2
offset = 870 * y0 + 86130 * (t // 870) + t % 870
~~~

以 `y0=0` 为例，逻辑行 0 全部落在源行 0 内，逻辑行 1 则要分两段读取。

| 逻辑行 `x1` | 行内位置 `r2` | 源行和列 | 原输入偏移 |
| ---: | --- | --- | --- |
| 0 | 0–479 | 第 0 行，列 0–479 | 0–479 |
| 1 | 0–389 | 第 0 行，列 480–869 | 480–869 |
| 1 | 390–479 | 第 1 行，列 0–89 | 86,130–86,219 |
| 2 | 0–479 | 第 1 行，列 90–569 | 86,220–86,699 |

每组 58 条逻辑行中有 **30 条跨行**。32 条源行之间有 31 个内部边界，只有偏移 13,920
同时落在逻辑行边界上。其余 30 个边界各落在一条逻辑行内部。

`torch_npu/_inductor/codegen/ir.py` 的 `_floor_div_terms_do_not_carry`
只在能证明余数相加不会进位时才允许拆开整除。上表中 `x1=1, r2=390` 恰好使 `480 + 390 = 870`。
拆成两次独立整除再相加会得到 0，正确的源行号是 1。保留联合索引才能读到正确的元素。

## 2. 怎样按整行读出完全相同的元素

设源行宽为 `P`，同组源行间距为 `S`，归约宽度为 `R`，组基址为 `B`。
一个周期是源行与逻辑行再次同时对齐所需的最少元素数，即 `lcm(P, R)`。

| 量 | 计算 | 本例 |
| --- | --- | ---: |
| 最大公约数 `g` | `gcd(P, R)` | 30 |
| 每周期的源行数 `M` | `R / g` | 16 |
| 每周期的逻辑行数 `L` | `P / g` | 29 |
| 每周期的元素数 | `M × P = L × R` | 13,920 |

固定 `y0`，从 `x1 = k × L` 开始连续处理 `L` 行。对块内第 `i` 条逻辑行和第 `r` 列，有

~~~text
t = (k × L + i) × R + r = k × M × P + (i × R + r)
q = i × R + r
原读取偏移 = B + S × (t // P) + t % P
           = B + S × (k × M + q // P) + q % P
~~~

`q` 按行从 0 递增到 `M × P - 1`。依次读取源行 `k × M` 到 `(k + 1) × M - 1` 的所有列，
再按行优先顺序 reshape，**地址、元素顺序和每行的归约成员都不变**。行与行之间仍按 `S` 跳转。
这里的块读指带行步长的二维读取，连续性只要求在行内成立。

~~~text
固定 y0       源行（每行 870 列）      读取形状          重排后对应的逻辑行
周期 k=0        0 … 15               [16, 870]   →     0 … 28  [29, 1, 480]
周期 k=1       16 … 31               [16, 870]   →    29 … 57  [29, 1, 480]
~~~

块读可以省去这里的掩码。外层循环取 `min(y0_offset + Y0BLOCK, y0_numel)`，
本例选中 `Y0BLOCK=2`，最后一个程序只处理组 98。组内从 0 开始每次处理 29 行，58 行刚好读完两块。
常驻归约（persistent reduction）让每个分块一次覆盖完整的 480 个归约元素。任一条件无法证明时保留索引读。

## 3. 从 Triton DSL 到编译器中间表示

### 3.1 优化前后的完整 Triton DSL

两段代码分别取自同轮 A5 主实验的 `generated_output_code.py`，完整保留传给
`async_compile.triton` 的源码，包括导入、装饰器、核函数签名和函数体。逐行比较只有三行不同。

| 位置 | 上游 `d190e04094` | 优化分支 `dd82813082` |
| --- | --- | --- |
| `inductor_meta` | 记录向量化轴 | 另加 `welford_load_period=29`，供调优器生成候选 |
| 核函数签名 | 最后一个参数为 `X1BLOCK_SUB` | 追加编译期常量 `WELFORD_BLOCK_LOAD` |
| `tmp0` 读取 `in_ptr0` | 按元素计算商和余数，带掩码读取 | 命中块读候选且分块为 29 行时读 `[16, 870]`，否则沿用索引读 |

从 `tmp1` 的残差读取到最后的 `tl.store`，两版代码逐字相同，包括求均值、累加离均差平方、
乘权重和加偏置。优化后源码里能看到两种读法，编译时只保留当前配置对应的那一种。

#### 优化前的完整 DSL

上游选中 `Y0BLOCK=2`、`Y0BLOCK_SUB=2`、`X1BLOCK_SUB=2`。每次循环读取两条逻辑行。

~~~python

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
if not torch_npu.npu.is_initialized() and torch_npu.npu._is_in_bad_fork():
    torch_npu.npu._initialized = True
from torch_npu._inductor.runtime import triton_heuristics as triton_heuristics
from torch_npu._inductor.runtime import triton_helpers
from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.persistent_reduction(
    size_hints={'y0': 99, 'x1': 58, 'r2': 480},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp16', 'in_ptr1': '*fp16', 'in_ptr2': '*fp16', 'in_ptr3': '*fp16', 'out_ptr2': '*fp16', 'y0_numel': 'i32', 'x1_numel': 'i32', 'r2_numel': 'i32', 'Y0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv'},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_clone_native_layer_norm_pe_0', 'mutated_arg_names': [], 'backend_hash': 'FA28DB8AB2C705C0DFFD1753E4314F1FDE4D8DD3CA784CD75B5ACA4758EE3468', 'split_axis': [0], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [], 'axis_names': ['y0', 'x1', 'r2'], 'axis_static_values': (('y0', 99), ('x1', 58), ('r2', 480)), 'low_dims': {1, 2}, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simd', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'inductor_ascend_linear_mode': 'linear', 'runtime_block_arg_names': ('Y0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'coordinate_descent_tuning': True, 'coordinate_descent_search_radius': 1, 'coordinate_descent_check_all_directions': False, 'vectorized_welford_axis': 1, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_per_fused_add_clone_native_layer_norm_pe_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, y0_numel, x1_numel, r2_numel, Y0BLOCK, Y0BLOCK_SUB : tl.constexpr, X1BLOCK_SUB : tl.constexpr):
    R2BLOCK_SUB: tl.constexpr = 480
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_x1= tl.arange(0, X1BLOCK_SUB)
    base_r2= tl.arange(0, R2BLOCK_SUB)
    for y0 in range(y0_offset, min(y0_offset + Y0BLOCK, y0_numel)):
        y0_mask = True
        for x1_loop_offset in range(0, x1_numel, X1BLOCK_SUB):
            x1 = x1_loop_offset + base_x1[:,None,None]
            x1_mask = True
            if 58 % X1BLOCK_SUB != 0:
                x1_mask = x1 < 58
            tmp5_acc_sum = tl.zeros([X1BLOCK_SUB, 1], tl.float32)
            tmp5_acc_m2 = tl.zeros([X1BLOCK_SUB, 1], tl.float32)
            r2 = base_r2[None,None,:]
            r2_mask = r2 < r2_numel
            tmp0 = tl.load(in_ptr0 + (870*y0 + 86130*((r2 + 480*x1) // 870) + (((r2 + 480*x1) % 870))), x1_mask & y0_mask, other=0.0).to(tl.float32)
            tmp1 = tl.load(in_ptr1 + (r2 + 480*x1 + 27840*y0), x1_mask & y0_mask, other=0.0).to(tl.float32)
            tmp2 = tmp0 + tmp1
            tmp3 = tmp2.to(tl.float32)
            tmp4 = tl.reshape(tmp3, [X1BLOCK_SUB, R2BLOCK_SUB])
            tmp5_acc_sum += tl.sum(tmp4, axis=1, keep_dims=True)
            tmp6 = tmp5_acc_sum / 480.0
            tmp9 = tmp4 - tmp6
            tmp5_acc_m2 += tl.sum(tmp9 * tmp9, axis=1, keep_dims=True)
            tmp7 = tmp5_acc_m2
            tmp8 = tl.full([X1BLOCK_SUB, 1], 480.0, tl.float32)
            tmp10 = tmp6.reshape([X1BLOCK_SUB, 1, 1])
            tmp11 = tmp7.reshape([X1BLOCK_SUB, 1, 1])
            tmp12 = tmp8.reshape([X1BLOCK_SUB, 1, 1])
            r2 = base_r2[None,None,:]
            r2_mask = r2 < r2_numel
            tmp20 = tl.load(in_ptr2 + (r2), None).to(tl.float32)
            tmp23 = tl.load(in_ptr3 + (r2), None).to(tl.float32)
            tmp13 = tmp3 - tmp10
            tmp14 = 480.0
            tmp15 = (tmp11 / tmp14)
            tmp16 = 1e-06
            tmp17 = tmp15 + tmp16
            tmp18 = libdevice.rsqrt(tmp17)
            tmp19 = tmp13 * tmp18
            tmp21 = tmp20.to(tl.float32)
            tmp22 = tmp19 * tmp21
            tmp24 = tmp23.to(tl.float32)
            tmp25 = tmp22 + tmp24
            tmp26 = tmp25.to(tl.float32)
            tl.store(out_ptr2 + (r2 + 480*x1 + 27840*y0), tmp26, x1_mask & y0_mask)
~~~

#### 优化后的完整 DSL

调优选中 `Y0BLOCK=2`、`Y0BLOCK_SUB=1`、`X1BLOCK_SUB=29` 和 `WELFORD_BLOCK_LOAD=True`。
`tmp0` 一次读入 16 条源行，再用 `tl.reshape` 还原成 29 条逻辑行。

~~~python

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
if not torch_npu.npu.is_initialized() and torch_npu.npu._is_in_bad_fork():
    torch_npu.npu._initialized = True
from torch_npu._inductor.runtime import triton_heuristics as triton_heuristics
from torch_npu._inductor.runtime import triton_helpers
from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.persistent_reduction(
    size_hints={'y0': 99, 'x1': 58, 'r2': 480},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp16', 'in_ptr1': '*fp16', 'in_ptr2': '*fp16', 'in_ptr3': '*fp16', 'out_ptr2': '*fp16', 'y0_numel': 'i32', 'x1_numel': 'i32', 'r2_numel': 'i32', 'Y0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv'},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_clone_native_layer_norm_pe_0', 'mutated_arg_names': [], 'backend_hash': 'FA28DB8AB2C705C0DFFD1753E4314F1FDE4D8DD3CA784CD75B5ACA4758EE3468', 'split_axis': [0], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [], 'axis_names': ['y0', 'x1', 'r2'], 'axis_static_values': (('y0', 99), ('x1', 58), ('r2', 480)), 'low_dims': {1, 2}, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simd', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'inductor_ascend_linear_mode': 'linear', 'runtime_block_arg_names': ('Y0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'coordinate_descent_tuning': True, 'coordinate_descent_search_radius': 1, 'coordinate_descent_check_all_directions': False, 'vectorized_welford_axis': 1, 'welford_load_period': 29, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_per_fused_add_clone_native_layer_norm_pe_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, y0_numel, x1_numel, r2_numel, Y0BLOCK, Y0BLOCK_SUB : tl.constexpr, X1BLOCK_SUB : tl.constexpr, WELFORD_BLOCK_LOAD : tl.constexpr):
    R2BLOCK_SUB: tl.constexpr = 480
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_x1= tl.arange(0, X1BLOCK_SUB)
    base_r2= tl.arange(0, R2BLOCK_SUB)
    for y0 in range(y0_offset, min(y0_offset + Y0BLOCK, y0_numel)):
        y0_mask = True
        for x1_loop_offset in range(0, x1_numel, X1BLOCK_SUB):
            x1 = x1_loop_offset + base_x1[:,None,None]
            x1_mask = True
            if 58 % X1BLOCK_SUB != 0:
                x1_mask = x1 < 58
            tmp5_acc_sum = tl.zeros([X1BLOCK_SUB, 1], tl.float32)
            tmp5_acc_m2 = tl.zeros([X1BLOCK_SUB, 1], tl.float32)
            r2 = base_r2[None,None,:]
            r2_mask = r2 < r2_numel
            tmp0 = (tl.reshape(tl.load(in_ptr0 + (870*y0 + ((x1_loop_offset // 29) * 16 + tl.arange(0, 16))[:, None] * 86130 + tl.arange(0, 870)[None, :])), [29, 1, 480]) if WELFORD_BLOCK_LOAD and X1BLOCK_SUB == 29 else tl.load(in_ptr0 + (870*y0 + 86130*((r2 + 480*x1) // 870) + (((r2 + 480*x1) % 870))), x1_mask & y0_mask, other=0.0)).to(tl.float32)
            tmp1 = tl.load(in_ptr1 + (r2 + 480*x1 + 27840*y0), x1_mask & y0_mask, other=0.0).to(tl.float32)
            tmp2 = tmp0 + tmp1
            tmp3 = tmp2.to(tl.float32)
            tmp4 = tl.reshape(tmp3, [X1BLOCK_SUB, R2BLOCK_SUB])
            tmp5_acc_sum += tl.sum(tmp4, axis=1, keep_dims=True)
            tmp6 = tmp5_acc_sum / 480.0
            tmp9 = tmp4 - tmp6
            tmp5_acc_m2 += tl.sum(tmp9 * tmp9, axis=1, keep_dims=True)
            tmp7 = tmp5_acc_m2
            tmp8 = tl.full([X1BLOCK_SUB, 1], 480.0, tl.float32)
            tmp10 = tmp6.reshape([X1BLOCK_SUB, 1, 1])
            tmp11 = tmp7.reshape([X1BLOCK_SUB, 1, 1])
            tmp12 = tmp8.reshape([X1BLOCK_SUB, 1, 1])
            r2 = base_r2[None,None,:]
            r2_mask = r2 < r2_numel
            tmp20 = tl.load(in_ptr2 + (r2), None).to(tl.float32)
            tmp23 = tl.load(in_ptr3 + (r2), None).to(tl.float32)
            tmp13 = tmp3 - tmp10
            tmp14 = 480.0
            tmp15 = (tmp11 / tmp14)
            tmp16 = 1e-06
            tmp17 = tmp15 + tmp16
            tmp18 = libdevice.rsqrt(tmp17)
            tmp19 = tmp13 * tmp18
            tmp21 = tmp20.to(tl.float32)
            tmp22 = tmp19 * tmp21
            tmp24 = tmp23.to(tl.float32)
            tmp25 = tmp22 + tmp24
            tmp26 = tmp25.to(tl.float32)
            tl.store(out_ptr2 + (r2 + 480*x1 + 27840*y0), tmp26, x1_mask & y0_mask)
~~~

### 3.2 实际选中的分块如何执行

`.best_config` 记录了调优结果。基线选中 `X1BLOCK_SUB=2`，优化分支选中 `WELFORD_BLOCK_LOAD=True`
和 `X1BLOCK_SUB=29`。TTAdapter IR 是 Triton Ascend 编译过程中描述数据搬运与计算的中间表示。
本轮 `triton_cache_hash` 为空，因此通过 `.source` 中的生成文件路径、分块形状和缓冲设置匹配 IR。
基线有两个匹配产物，其 TTAdapter IR 逐字相同。优化后的二维读取只有一个匹配产物。

基线的内层循环逐元素执行 `divsi`、`remsi`，随后从长度为 1 的视图读取单个 FP16 元素。
`DiscreteMemAccess` 标记了这种离散访存。即便某条逻辑行恰好没有跨界，生成的循环也会逐元素执行。

~~~mlir
          %42 = scf.for %arg21 = %c0 to %c480 step %c1 iter_args(%arg22 = %arg20) -> (tensor<2x1x480xf16>) {
            %43 = arith.index_cast %arg21 : index to i32
            %44 = arith.index_cast %arg19 : index to i32
            %45 = arith.addi %arg18, %44 : i32
            %46 = arith.muli %45, %c480_i32 : i32
            %47 = arith.addi %43, %46 : i32
            %48 = arith.divsi %47, %c870_i32 : i32
            %49 = arith.muli %48, %c86130_i32 : i32
            %50 = arith.addi %9, %49 : i32
            %51 = arith.remsi %47, %c870_i32 : i32
            %52 = arith.addi %50, %51 : i32
            %53 = arith.index_cast %52 : i32 to index
            %reinterpret_cast_22 = memref.reinterpret_cast %arg2 to offset: [%53], sizes: [1], strides: [1] : memref<?xf16> to memref<1xf16, strided<[1], offset: ?>>
            %54 = memref.load %reinterpret_cast_22[%c0] : memref<1xf16, strided<[1], offset: ?>>
            %inserted = tensor.insert %54 into %arg22[%arg19, %c0, %arg21] : tensor<2x1x480xf16>
            scf.yield {DiscreteMemAccess} %inserted : tensor<2x1x480xf16>
~~~

优化后，每个块只需一次 `x1_loop_offset // 29` 定位首行。`memref.copy` 按 `[86130, 1]` 的步长
读取 `[16, 870]`，再由 `tensor.reshape` 恢复形状。原先逐元素执行的除法、取余和标量读均已消失。

~~~mlir
      scf.for %arg18 = %c0_i32 to %arg8 step %c29_i32  : i32 {
        %13 = arith.index_cast %arg18 : i32 to index
        %14 = arith.divsi %arg18, %c29_i32 : i32
        %15 = arith.muli %14, %c16_i32 : i32
        %16 = arith.index_cast %15 : i32 to index
        %17 = arith.muli %16, %c86130 : index
        %18 = arith.addi %10, %17 : index
        %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%18], sizes: [16, 870], strides: [86130, 1] : memref<?xf16> to memref<16x870xf16, strided<[86130, 1], offset: ?>>
        %alloc = memref.alloc() : memref<16x870xf16>
        memref.copy %reinterpret_cast, %alloc : memref<16x870xf16, strided<[86130, 1], offset: ?>> to memref<16x870xf16>
        %19 = bufferization.to_tensor %alloc restrict writable : memref<16x870xf16>
        %reshape = tensor.reshape %19(%cst_1) : (tensor<16x870xf16>, tensor<3xi64>) -> tensor<29x1x480xf16>
~~~

`aiv_scalar_time(us)` 衡量向量核标量流水线的时间，包含地址计算和循环控制等工作。
基线该指标约为融合核耗时的 99.1%，优化后降到 1.58 µs。结合上面的 IR 可以定位瓶颈，
单凭流水线时间无法把这些开销全部归因于访存。

### 3.3 只换执行模式能否解决问题

另取上游原始 DSL，固定 `Y0BLOCK=2`、`Y0BLOCK_SUB=1`、`X1BLOCK_SUB=16` 和单缓冲，
只切换执行模式及对应的 `num_warps`。仍用同一组输入，每路各采集 64 次 forward。
这里固定的行数与主实验自动选中的 2 行不同，表内数据只做同轮比较。

| 路径 | `num_warps` | 设备耗时中位数 (µs) | 融合核标量流水线时间中位数 (µs) |
| --- | ---: | ---: | ---: |
| Eager | — | 20.6010 | — |
| SIMD 索引读 | 1 | 831.5775 | 827.4720 |
| SIMT_ONLY 索引读 | 32 | 42.2005 | 0.9485 |

`SIMT_ONLY` 把离散地址计算分摊给多个线程，标量流水线耗时显著下降，整核仍约为 eager 的 2.05 倍。
它的 Triton IR 仍为每个元素计算源行和列。主实验保留 SIMD，直接改变了读取方式。

~~~mlir
        %tmp0_23 = arith.divsi %tmp0_22, %cst_5 : tensor<16x1x480xi32> loc(#loc87)
        %tmp0_26 = arith.remsi %tmp0_22, %cst_5 : tensor<16x1x480xi32> loc(#loc89)
~~~

### 3.4 GPU 风格 fallback 与融合边界对照

使用相同的 FP16 输入和 `fullgraph=True`。两种断融合实验分别在 clone 或 Add 的输出上调用
`realize()`，将对应缓冲区加入 `no_fuse_buffer_names`，并从调度 IR 和完整 wrapper 核对两段任务。
表内为 A5 物理卡 6 和 4 各自同轮每路 64 次 forward 的设备耗时中位数。

| 路径 | 设备任务 | 卡 6 (µs) | 卡 4 (µs) |
| --- | --- | ---: | ---: |
| Eager | 拷贝、Add、LayerNormV4 | 20.5395 | 20.6235 |
| 原全融合 | SIMD 跨行索引读和 Welford | 772.6560 | 773.0900 |
| GPU 风格 fallback | 上游循环归约，Ascend SIMT_ONLY | 33.8295 | 33.8325 |
| GPU 风格 fallback，强制常驻归约 | 上游常驻归约，Ascend SIMD/SIMT 混合 | 49.3580 | 49.3465 |
| Add 前断融合 | 独立 permute/clone，保留 Add + Welford LayerNorm 融合 | 28.1150 | 27.7035 |
| LayerNorm 前断融合，保留 Welford | permute/clone/reshape/Add 融合，独立 Welford LayerNorm | 26.7600 | 27.3800 |
| 全融合 + 整周期块读 | 一个融合核 | 16.5730 | 16.5925 |
| LayerNorm 前断融合，原生 LayerNormV4 | permute/clone/reshape/Add 融合，独立 LayerNormV4 | **14.7005** | **15.2475** |

GPU 风格 fallback 触发 `NPUCombinedScheduling.codegen_node` 原有的 `NPUNoLinearTritonScheduling`
分支。`NPUTritonKernel` 使用上游 `TritonKernel.load` 和 `TritonKernel.reduction`，设备编译和调优仍在 A5 上
完成。默认选中 `XBLOCK=128`、`R0_BLOCK=16` 和 32 个 warp，归约与后处理都保留跨行的商余索引。
强制常驻时选中 `XBLOCK=16`、`R0_BLOCK=512`，加载一次后在块内计算均值和方差，读取仍跨物理行。

两种断融合都让 Welford 核读取连续的中间张量。卡 6 上，Add 前的独立拷贝为 4.5765 µs，后续融合核为
23.5835 µs。LayerNorm 前的点算子核按长为 870 的源行读取，前缀耗时 5.4455 µs，独立 Welford
LayerNorm 为 21.4005 µs。这两条 Welford 路径都复用了中间缓冲区，生成的 DSL 在归约和后处理间重新读入。

原生 LayerNormV4 路径在同一张编译图里保留 `aten.native_layer_norm.default`，由 lowering 发出外部调用。
卡 6 上前缀 Triton 核为 5.4105 µs，LayerNormV4 为 9.1400 µs。该路径在两张卡上比整周期块读
少用 8.1%–11.3% 的设备时间，输出与 eager 逐元素相等。其余路径也通过第 6 节的数值校验。

若要精确识别可尝试 LayerNormV4 的形态，可在 `native_layer_norm` 分解前定位它的 Add 输入，再回溯
`view/reshape → contiguous clone → permute`。用静态 shape 和 stride 验证同组内完整 reshape，
要求源行列步长为 1、物理行间步长大于源行宽 `P`、源行宽 `P` 不能被归约行宽 `R` 整除。
在这个布局里，`P % R != 0` 表示源行边界落在某条归约行的内部。FX 原型命中本例和另一组跨行输入，
排除了行边界对齐、物理行连续、普通 Add + LayerNorm、FP32 和均值也被消费的图。
匹配能识别这种访问形态。LayerNormV4 的收益还取决于前缀和中间张量大小，目前的设备结论对应本例。

## 4. Codegen 如何控制影响范围

### 4.1 只在能够证明等价的读取上生成块读

`torch_npu/_inductor/codegen/triton.py` 的 `NPUIndexTritonKernel._select_vectorized_welford_axis`
选择常驻 Welford 的向量化行轴。`finalize_indexing` 检查缓冲区复用和原地修改风险。
`load` 只把含归约索引且满足 `full_static_welford_reduction` 的普通读取交给
`_codegen_periodic_welford_load`。以下条件需要同时成立。

| 检查 | 允许生成的情形 | 原因 |
| --- | --- | --- |
| 硬件和类型 | A5、SIMD、32 位索引、FP16 或 BF16 输入 | 限制到已验证的访存路径 |
| 轴布局 | 三条静态轴，单个标量外轴分核，向量化行轴从 0 开始，唯一归约轴在末维 | 保证分块起点和 reshape 顺序 |
| 地址表达式 | `B + S × (t // P) + t % P`，`t = R × x + r`，`S > P`，列步长为 1 | 商、余数共享被除数和行宽，基址只含外轴的常系数项和常量 |
| 访问范围 | 无额外掩码或填充值，无统一坐标变换，排除组合核子核 | 防止无掩码读取跳过原有的有效性判定 |
| 分块 | `M > 1`、`L > 1`、行数能被 `L` 整除，且 `L × R × 4 ≤ UB / 4` | 排除退化周期、尾块和过大的候选 |

UB 是向量核的片上缓冲区。实现按提升为 FP32 后的大小估算单个输入块，
本例 `29 × 480 × 4 = 55,680` 字节，低于 A5 的四分之一 UB 预算 `65,536` 字节。
这是候选筛选条件。其他输入、临时量和缓冲方式仍会影响整核能否编译。

### 4.2 为什么增加 `WELFORD_BLOCK_LOAD`

**分块大小决定每次处理几行，读取方式决定如何把这些行取进来。** 两者需要能独立选择。
`WELFORD_BLOCK_LOAD` 是调优器为命中的核填写的 `tl.constexpr`，调用者无需设置新的环境变量
或 `torch.compile` 选项。未命中的核保持原来的签名。

以第 3 节的 `tmp0` 为例，编译器判断 `WELFORD_BLOCK_LOAD and X1BLOCK_SUB == 29`。
两个条件分别解决不同的问题。

| 条件 | 只保留这个条件会怎样 |
| --- | --- |
| `X1BLOCK_SUB == 29` | 任何恰好分成 29 行的候选都会改用块读，无法在相同分块下保留索引读作对照。 |
| `WELFORD_BLOCK_LOAD` | 同一个核里可能有多个输入，各自周期不同。只看核级标志会把不匹配的输入也切到块读。 |

**相同分块可以有两种读法。** 在 A5 的 FP16 对照中，源行宽 432，归约宽 224，周期为 27 行。
我们固定 `Y0BLOCK=2`、`Y0BLOCK_SUB=1`、`X1BLOCK_SUB=27`、`R2BLOCK_SUB=224` 和单缓冲，
仅切换这个编译期常量。两次运行记录的分块完全相同，输出逐元素相等。

| `WELFORD_BLOCK_LOAD` | 此次编译保留的读取 |
| --- | --- |
| `False` | 对 27 条逻辑行逐元素计算原始索引 |
| `True` | 读入 `[14, 432]`，再重排为 `[27, 1, 224]` |

这是固定分块的对照实验。正常调优只增加一个块读候选，无需把每个分块都编译两遍。

**同周期分块会出现在普通候选中。** 主用例的 68 个普通候选中恰好没有 29 行分块。
换成源张量 `[6, 99, 512]`、归约形状 `[99, 8, 384]` 后，A5 实际生成了 4 行周期的 DSL。
普通候选中有 10 个使用 `X1BLOCK_SUB=4`，其中 5 个启用双缓冲。另有一个单缓冲索引读候选，
和新增块读候选的配置除 `WELFORD_BLOCK_LOAD` 外完全相同。只按 `X1BLOCK_SUB == 4` 选择，
就会让这 10 个普通候选全走块读。

当前方案复用一份 DSL，由编译期常量区分两种读法，并让每个输入检查自己的周期。
若将两种读法各生成一份专门化 DSL，调优器也可以通过选择核函数来区分，这时函数签名可以省去该常量。
当前常量由调优配置填充，设备代码在编译时已经选定分支。

**同一核内的不同输入还要分别判断周期。** 另一组实测中，两个输入的周期分别为 27 行和 9 行。
调优器使用最小周期生成 9 行块读候选。此时选择器为 `True`，第一个输入的 `9 == 27` 不成立，
仍按索引读 9 行。第二个输入的 `9 == 9` 成立，读取 `[7, 288]` 并重排为 `[9, 1, 224]`。
这样两路相加时具有相同的逻辑形状。

### 4.3 调优器如何生成和区分候选

`torch_npu/_inductor/runtime/triton_heuristics.py` 的 `_triton_config_npu_index_legacy`
读取 `welford_load_period`。只有存在完整周期的合格读取时，才执行以下配置逻辑。

- 普通候选全部显式设置 `WELFORD_BLOCK_LOAD=False`。旧版启动器的 `filter_launcher_def_args`
  按候选配置中的键过滤编译期参数，解释执行也直接读取 `cfg.kwargs`。若省略这个键，
  旧版启动器会把它当成运行时参数，解释执行则缺少该参数的值。
- 新增候选设置 `WELFORD_BLOCK_LOAD=True` 和 `multibuffer=False`，使用单缓冲。
  目标机有 56 个向量核，故 `Y0BLOCK=ceil(99/56)=2`，`Y0BLOCK_SUB=1`，
  `X1BLOCK_SUB=29`，`R2BLOCK_SUB=480`。

`build_candidate_plan` 将运行时分块参数与编译配置分开。本例 `runtime_block_arg_names`
只包含 `Y0BLOCK`，选择器仍参与编译配置的去重。即使其他参数全部相同，`True` 与 `False`
也会生成两个不同的编译版本。编译器在生成设备代码时就已选定读法，设备执行时无需判断这个开关。

主实验的候选从 **68 个增至 69 个**。去掉选择器后，68 个普通候选的参数和顺序与基线一致。
用实际核元数据重建的两套候选哈希均与各自 `.best_config` 的 `configs_hash` 一致。
对 69 个配置调用启动器参数过滤函数，均未漏掉编译期参数，也未将其作为运行时实参。

调优增加了一个待编译的选择，未测量首次编译耗时。`FAST_RUN_WITH_MAX_TILING_NUM` 从列表末尾截取候选。
新候选插在末项之前，上限为 1 时仍只保留原末项，上限更大时可能挤掉一个普通候选。
启用确定性归约时，`_deterministic_candidate_key` 优先选已编译候选中的最大分块，性能需要单独评估。

## 5. 其他 Welford 场景的验证

匹配条件取决于输入的索引和归约布局，因此其他满足条件的算子也可能获得块读候选。
以下分别检查命中时的读取结果和未命中时的生成代码。

### 命中的 6 组对照

固定相同分块和缓冲设置，分别强制执行块读与索引读，并在运行时记录实际使用的编译配置。
6 组的两条路径输出均逐元素相等，且分别通过与 eager 的精度检查。
FP16 使用 `rtol=atol=5e-3`，BF16 使用 `rtol=atol=3e-2`。

| 场景 | 源行宽 `P` | 归约宽 `R` | 实际分块行数 | 检查点 |
| --- | ---: | ---: | ---: | --- |
| FP16 LayerNorm | 432 | 224 | 27 | 54 行正好两个周期 |
| BF16 LayerNorm | 432 | 224 | 27 | BF16 读取与转换 |
| 关闭两遍方差计算 | 432 | 224 | 27 | `_acc_sum_sq` 路径 |
| 归约行宽于源行 | 224 | 432 | 14 | 一条逻辑行可覆盖多条源行 |
| 两个输入周期不同 | 432 和 288 | 224 | 9 | 同核分别执行索引读和块读 |
| `var_mean(correction=0)` | 432 | 224 | 27 | 方差和均值两个输出 |

### 未命中的 8 组对照

在上游和优化分支分别编译下表输入。固定 `PYTHONHASHSEED=0`，
使用 `FAST_RUN_WITH_MAX_TILING_NUM=1` 使两边都只保留原末项。逐个比较从 `@triton.jit` 开始的核函数源码，
8 组均逐字一致，未生成 `welford_load_period` 或 `WELFORD_BLOCK_LOAD`，输出均通过 eager 校验。

| 场景 | 检查点 |
| --- | --- |
| 连续输入 `[400, 512]`，静态和 `dynamic=True` 各 1 组 | 常规读取不需要跨行块读 |
| 54 行裁至 53 行 | 最后一个周期不完整 |
| 取 `[1:28]` 共 27 行 | 长度够一个周期，起点却与源行错位 |
| FP32 输入 | 超出允许的数据类型 |
| `P=864, R=496` | 一块需 `54 × 496 × 4 = 107,136` 字节，超出预算 |
| `[381, 8, 80, 8]` 转置后归一化 | 生成两个归约轴 |
| 关闭 Welford | 其他归约路径 |

另在 A5 上运行 `test/_inductor/test_welford_persistent_accuracy.py`，18 项常驻归约和 7 项循环归约
全部通过。新增两项检查 54 行与 53 行的生成代码和精度。
`test/_inductor/test_autotune_switch.py` 的 `TestAutotuneCandidateGeneration` 共 9 项通过，
包含普通候选保留和编译期参数过滤检查。

上述结果覆盖生成代码和数值正确性。性能数字只对应第 1 节的输入，其他形状和整网吞吐量尚未计时。

## 6. A5 环境与计时口径

### 软件版本与编译参数

2026-12-12 在 NPU_A5 容器中使用 Python 3.11.15、CANN `9.3.0-beta.1`、
PyTorch `2.10.0+cpu`。通过 torch-learn 的下载工具安装 torch_npu `2.10.0.post8.dev20261212`
（daily `20261212.3`）和 Triton Ascend `3.6.0+dev20261211`（nightly `20261211`）。
torch_npu wheel 的源码提交与上游基线一致。优化环境只覆盖 codegen 和调优的两个 Python 文件。

启用 `TORCHINDUCTOR_ENABLE_WELFORD=1`，两遍方差计算和 LayerNorm V4 开关均为 1。
主实验使用 `torch.compile(fullgraph=True, dynamic=False, mode="max-autotune-no-cudagraphs")`。
先生成上游 wrapper，再在优化环境中加载它进行同轮对照。两套独立的生成代码均只有一个融合核。

### 性能与精度采集

同卡同流复用种子 `20261209` 的四个输入。各预热 40 次，正序、逆序各采 32 次。
从 `torch_npu.profiler` 导出的 `kernel_details.csv` 按 `aclnnNeg` 分隔每次 forward，排除分隔任务，
先累加单次 forward 所有任务的 `Duration(us)`，再取 64 次的中位数。耗时不含编译、主机调度和任务间隙。

优化前后输出逐元素相等，与 eager 的最大绝对误差均为 `0.0078125`，
通过 `assert_close(rtol=5e-3, atol=5e-3)`。该判据同时考虑相对和绝对误差。
采集前后四个输入的值、shape、stride、dtype 及 storage offset 一致。

主实验使用物理卡 4。执行模式对照和默认模式复测使用物理卡 6。每轮只映射一张卡到 `npu:0`。
纳入统计的采集均通过前后无其他进程检查。
设备记录了互联告警 `8F180A00`，实验限于单卡单流，不涉及跨卡通信。

默认模式复测保留相同 Welford 开关、输入和采集方式，改用
`mode="default"`。调优仍选中 29 行单缓冲块读，编译后为 **16.586 µs**，同轮 eager 为 **20.848 µs**。

### master 同步情况

已核对 `perf/inductor-welford-block-load-master` 的 `6352fe0052`。
两分支的改写和候选逻辑一致，统一坐标变换字段和测试元数据按各分支接口适配。
该分支在 A5 通过 10 项候选测试和 2 项跨行回归。本文性能表均使用 `v2.10.0`。

**TODO** 后续单独适配和验证 `FASTAUTOTUNE`。本次结果不覆盖该模式。

[复现脚本与完整命令](https://github.com/limbochao/torch-learn/tree/main/scripts/repro/welford_periodic_load_a5)
