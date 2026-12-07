---
title: NPU 统一轴修复方案的设备耗时对比
published: false
---

# NPU 统一轴修复方案的设备耗时对比

## 结果

| 用例和统计范围 | !51001 统一轴 | !50921 融合重检 | !51049 no-linear fallback |
| --- | ---: | ---: | ---: |
| `mean + cat`，一次 forward | 26.5253 µs | **18.9487 µs** | 46.5227 µs |
| DenseNet `repro_model_y4.py`，一次 forward + backward | 1827.5141 µs | 编译失败 | **1800.0493 µs** |

表中的时间先对 profiler 每个完整 step 的 `kernel_details.csv` **`Duration(us)` 逐 kernel 求和**，再对各 step 取平均。
采样在编译、autotune 和预热结束后开始，求和只计入 kernel 的设备执行时间。
[一键测试脚本用法](../../../scripts/tests/README.md#统一轴性能对比)

## 代码版本和实验条件

以 Ascend/pytorch `78f17607ac` 为共同基线。三个方案使用同一个 torch-npu 安装包，在独立进程中加载对应的
`torch_npu/_inductor` 源码，各自从空缓存开始编译。

| 方案 | 应用的生产改动 |
| --- | --- |
| !51001 | 使用提交 `3835da23f1`，在 NPU index codegen 中迁移 split 轴并修正 mask |
| !50921 | 应用 `5a305cc6d9` 的 scheduler 改动，最终重检调用 `self.can_fuse(node1, node2)` |
| !51049 | 应用 `dd453df4ec` 在 PR 中的 guard，统一轴改写将移除 split 轴时触发已有 no-linear fallback |

[!51001 diff](https://gitcode.com/Ascend/pytorch/pull/51001/diffs) ·
[!50921 diff](https://gitcode.com/Ascend/pytorch/pull/50921/diffs) ·
[!51049 diff](https://gitcode.com/Ascend/pytorch/pull/51049/diffs)

2026-12-07 在 Ascend950PR 上运行，torch 为 `2.13.0+cpu`，torch-npu 为 `2.13.0.dev20261129`，
Triton 为 `3.6.0`，CANN 为 `9.3.0-beta.1`。`mean + cat` 的三个方案在同一张共享卡上串行测试。
在首次编译和预热之后，用一次 profile 外的执行记录 autotuner 的最终配置和实际传入的 runtime BLOCK，
随后在同一进程中采集 profile。

## mean + cat

输入是 CPU seed 0 生成的三份连续 FP16 张量。编译启用 `combo_kernels`、
`combo_kernel_per_subkernel_blocks` 和 `max_autotune`，关闭 `cpp_wrapper`，使用
`torch.compile(..., fullgraph=True, dynamic=False)`。三组的 `a`、`b`、`joined` 与 eager 逐元素一致。
[复现脚本](../../../scripts/repro/npu_unified_axis_mean_cat.py) ·
[索引及融合分析](npu-unified-axis-block-mismatch-rewritten.md)

```python
def eager_forward(x, y, pad):
    aten = torch.ops.aten
    a = aten.reshape.default(aten.mean.dim(x, [2]), [199, 640])
    b = aten.reshape.default(aten.mean.dim(y, [2]), [199, 640])
    return a, b, aten.cat.default([pad, a, b, pad, pad], 1)
```

| 输入 | Shape | Stride |
| --- | --- | --- |
| `x` | `(199, 10, 6, 64)` | `(3840, 384, 64, 1)` |
| `y` | `(199, 10, 10, 64)` | `(6400, 640, 64, 1)` |
| `pad` | `(199, 640)` | `(640, 1)` |

### kernel_details

每组 3 段 profile，每段取中间 30 个完整 forward。按 `trace_view.json` 的 HostToDevice 事件与 step
对齐 `kernel_details.csv`，同一方案的 90 个 forward 都有相同的 kernel 序列。下表按 wrapper 的 launch 顺序列出。
全部记录的 `Accelerator Core` 都是 `AI_VECTOR_CORE`，`Mix Block Num` 都是 0。

| 方案 | 顺序 | Kernel | Block Num | 平均 Duration (µs) | 中位 Duration (µs) |
| --- | ---: | --- | ---: | ---: | ---: |
| !51001 | 1 | `triton_poi_fused_0` | 56 | 22.4128 | 22.4430 |
| !51001 | 2 | `triton_for_fused_1` | 21 | 2.3657 | 2.3085 |
| !51001 | 3 | `triton_poi_fused_cat_mean_view_2` | 17 | 1.7468 | 1.7440 |
| !50921 | 1 | `triton_poi_fused_0` | 56 | 14.2370 | 14.2880 |
| !50921 | 2 | `triton_for_fused_1` | 31 | 2.4690 | 2.4355 |
| !50921 | 3 | `triton_poi_fused_2` | 14 | 2.2426 | 2.2270 |
| !51049 | 1 | `triton_poi_fused_mean_0` | 56 | 4.2531 | 4.1755 |
| !51049 | 2 | `triton_per_fused_cat_mean_view_1` | 56 | 37.9066 | 37.9060 |
| !51049 | 3 | `triton_for_fused_2` | 31 | 2.6952 | 2.6330 |
| !51049 | 4 | `triton_poi_fused_cat_mean_view_3` | 17 | 1.6678 | 1.6420 |

| 方案 | 每次 forward 的 kernel 数 | 三段 profile 的均值 (µs) | forward 中位数 (µs) | forward P95 (µs) |
| --- | ---: | --- | ---: | ---: |
| !51001 | 3 | 26.5863 / 26.5112 / 26.4783 | 26.4990 | 27.2150 |
| !50921 | 3 | 18.8846 / 18.9443 / 19.0171 | 18.9775 | 19.6100 |
| !51049 | 4 | 46.2091 / 46.7600 / 46.5991 | 46.4570 | 47.8740 |

!50921 的设备时间比 !51001 少 28.6%，两者的差距主要来自第一条归约 ComboKernel，分别为 14.2370 µs 和
22.4128 µs。!51049 单独执行的 `triton_per_fused_cat_mean_view_1` 耗时 37.9066 µs，占本方案设备时间的 81.5%。

### 实际选中的 tiling

NPU index 路径的 `BLOCK` 是 launch 时传入的分块长度，`BLOCK_SUB` 是块内循环用的 tile 长度。ComboKernel 参数末尾的
`_0`、`_1`、`_2` 表示成员编号，实测 launch 都用 `NPU_SUBKERNEL=-1` 执行整个 kernel。
`Grid1D` 的 `XBLOCK` 是编译期常量。表中同时保留关键 DSL 内固定的 tile 长度。

| 方案 / 顺序 | Grid | 选中的分块和固定 tile | compile_mode | multibuffer | num_warps / num_stages |
| --- | --- | --- | --- | --- | --- |
| !51001 / 1 | SequentialComboKernelGrid | `Y0BLOCK_0=128`、`Y0BLOCK_SUB_0=64`、`X3BLOCK_1=512`、`X3BLOCK_SUB_1=512`、`R2BLOCK_SUB=10` | simd_simt_template | false | 1 / 2 |
| !51001 / 2 | SequentialComboKernelGrid | 成员 0、1、2 的 `Y0BLOCK` 和 `Y0BLOCK_SUB` 均为 32 | simd_simt_template | false | 1 / 2 |
| !51001 / 3 | GridNpu | `Y0BLOCK=12`、`Y0BLOCK_SUB=12`、`X1BLOCK_SUB=640` | simd_simt_template | true | 1 / 2 |
| !50921 / 1 | SequentialComboKernelGrid | `Y0BLOCK_0=48`、`Y0BLOCK_SUB_0=48`、`X1BLOCK_1=36`、`X1BLOCK_SUB_1=4`、`X0BLOCK_SUB=64`、`R2BLOCK_SUB=10` | simd_simt_template | true | 1 / 2 |
| !50921 / 2 | SequentialComboKernelGrid | 成员 0、1、2 的 `Y0BLOCK` 和 `Y0BLOCK_SUB` 依次为 12、32、32 | simd_simt_template | false | 1 / 2 |
| !50921 / 3 | SequentialComboKernelGrid | 成员 0、1 的 `Y0BLOCK` 和 `Y0BLOCK_SUB` 均为 32，段内 tile `X1BLOCK_SUB=640` | simd_simt_template | false | 1 / 2 |
| !51049 / 1 | Grid1D | `XBLOCK=2048` | simt_only | true | 32 / 2 |
| !51049 / 2 | Grid1D | `XBLOCK=128`、`R0_BLOCK=16` | simt_only | true | 64 / 2 |
| !51049 / 3 | SequentialComboKernelGrid | 成员 0、1、2 的 `Y0BLOCK` 为 32、12、32，`Y0BLOCK_SUB` 为 32、6、32 | simd_simt_template | true | 1 / 2 |
| !51049 / 4 | GridNpu | `Y0BLOCK=12`、`Y0BLOCK_SUB=12`、`X1BLOCK_SUB=640` | simd_simt_template | true | 1 / 2 |

### 生成 DSL

**!51001** 的第一个 ComboKernel 使用 `X3BLOCK_1` 划分 `b` 的 127360 个输出位置。成员 1 按 `x3` 计算
输入地址，在同一循环中写 `b` 和 `joined[:, 1280:1920]`，三处访存共享 `x3_mask`。

```python
    num_blocks_1 = num_blocks_0 + tl.cdiv(127360, X3BLOCK_1)
    # ...
        x3_offset = pid_offset_x3 * X3BLOCK_1
        base_x3= tl.arange(0, X3BLOCK_SUB_1)
        loops_x3 = (X3BLOCK_1 + X3BLOCK_SUB_1 - 1) // X3BLOCK_SUB_1
        # ...
        for loop_x3 in range(loops_x3):
            x3 = x3_offset + (loop_x3 * X3BLOCK_SUB_1) + base_x3[None,:]
            x3_mask = x3 < min(X3BLOCK_1+x3_offset, x3_numel)
            # ...
            x5 = x3 // 640
            x4 = (x3 % 640)
            tmp20 = tl.load(in_ptr1 + (x0 + 64*r2 + 640*x1), r2_mask & x3_mask, other=0.0).to(tl.float32)
            # ...
            tmp25 = tl.sum(tmp24, 0).reshape(1, X3BLOCK_SUB_1)
            # ...
            tl.store(out_ptr2 + (x3), tmp28, x3_mask)
            tl.store(out_ptr3 + (x4 + 3200*x5), tmp28, x3_mask)
```

**!50921** 的第一个 ComboKernel 按 `X1BLOCK_1` 划分 1990 组，成员 1 的每组有 64 列。归约只写 `b`，
第三个 kernel 再按 640 列一行读取 `b`，按 3200 的行 stride 写入 `joined`。

```python
    num_blocks_1 = num_blocks_0 + tl.cdiv(1990, X1BLOCK_1)
    # ...
        x1_offset = pid_offset_x1 * X1BLOCK_1
        base_x1= tl.arange(0, X1BLOCK_SUB_1)
        loops_x1 = (X1BLOCK_1 + X1BLOCK_SUB_1 - 1) // X1BLOCK_SUB_1
        # ...
            tmp25 = tl.sum(tmp24, 1).reshape(X1BLOCK_SUB_1, 1, X0BLOCK_SUB)
            # ...
            tl.store(out_ptr2 + (x0 + 64*x1), tmp28, x1_mask)
```

```python
            tmp1 = tl.load(in_ptr1 + (x1 + 640*y0), y0_mask)
            tl.store(out_ptr1 + (x1 + 3200*y0), tmp1, y0_mask)
```

**!51049** 把失败的归约 Combo 分区退回逐个成员生成。第二个 kernel 使用面向 NPU 的上游
`Grid1D` / `xindex` 写法，一次处理 `XBLOCK` 个输出。归约轴 tile 是 16，有效输入长度是 10。
`xmask` 保护两处 store。

```python
def triton_per_fused_cat_mean_view_1(in_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 127360
    r0_numel = 10
    R0_BLOCK: tl.constexpr = 16
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_2 = r0_index
    x0 = (xindex % 64)
    x1 = xindex // 64
    x3 = xindex
    x4 = (xindex % 640)
    x5 = xindex // 640
    tmp0 = tl.load(in_ptr0 + (x0 + 64*r0_2 + 640*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.where(r0_mask & xmask, tmp2, 0)
    tmp5 = tl.sum(tmp4, 1)[:, None].to(tl.float32)
    tmp6 = tl.full([1, 1], 10.0, tl.float32)
    tmp7 = (tmp5 / tmp6)
    tmp8 = tmp7.to(tl.float32)
    tl.store(out_ptr1 + (x3), tmp8, xmask)
    tl.store(out_ptr2 + (x4 + 3200*x5), tmp8, xmask)
```

## DenseNet `repro_model_y4.py`

使用 `Fragment(1).eval()`、连续 FP32 输入 `(128, 144, 16, 16)` 和 `torch.compile(..., dynamic=False)`。
输入 stride 为 `(36864, 256, 16, 1)`。
每次执行 `out.sum().backward()`，输出 shape 为 `(128, 104, 4, 4)`。`eval()` 固定 BatchNorm 的统计量，
前向仍构建梯度图，反向计算输入和参数梯度。三组使用 seed 0，清空输入和参数的 `.grad` 后再执行下一次。
沿用复现脚本的 `default` NPU 后端和编译设置，`combo_kernels`、`max_autotune` 和 cudagraphs 为关闭状态。
[复现脚本](https://gitcode.com/jimmycao9929/inductor-feature-cases/blob/67547e27be91e345e90732cfa170eb8c9ba41109/phlippe_densenet_static_train/repro_model_y4.py)

!51001 和 !51049 的输出与 eager 逐元素一致，输入梯度和参数梯度通过 `atol=rtol=1e-3` 检查。
两组分别在两张 Ascend950PR 上采样，每组取一段 profile 中间 12 个完整 step。
每个 step 有 120 条 kernel 记录，其中 46 条来自 Inductor 生成的 Triton kernel。
统计用 `Step Id` 归组，并核对 kernel 开始和结束时间落在对应的 `ProfilerStep` 内。
profiler 会保留部分长 Triton 名称的末尾 49 个字符，汇总时用唯一后缀对应回完整名称，再核对每 step 的 launch 次数。

### kernel_details

| 方案 | Forward 均值 (µs) | Loss + backward 均值 (µs) | 整步均值 (µs) | 整步最小值 / 最大值 (µs) |
| --- | ---: | ---: | ---: | ---: |
| !51001 | 464.7002 | 1362.8138 | 1827.5141 | 1819.7940 / 1835.0680 |
| !51049 | 436.7187 | 1363.3307 | 1800.0493 | 1793.9040 / 1806.5750 |

前向和反向的归属按 `HostToDevice` 事件对应到各阶段。CSV 按 profiler 的 kernel 名称、`Accelerator Core`、
`Block Num` 和 `Mix Block Num` 聚合，保留 launch 次数、每条 `Duration(us)` 的均值和中位数、每步耗时贡献，
以及同名 Triton kernel 观测到的配置。[DenseNet kernel_details 与 tiling 汇总](assets/npu-unified-axis/densenet-kernel-details-summary.csv)

### 问题子图的 kernel 和实际 tiling

下面两条 kernel 都执行第二个 transition 的平均池化、BatchNorm、ReLU 和拼接切片写回，每步各 launch 一次。
两组的整步平均耗时相差 27.4648 µs，其中这条前向 kernel 的实测耗时相差 24.2618 µs。

| 方案 | Kernel 的 profiler 名称 | Block Num | 平均 Duration (µs) | 中位 Duration (µs) |
| --- | --- | ---: | ---: | ---: |
| !51001 | `triton_poi_fused__native_batch_norm_legit_no_t_18` | 56 | 32.1046 | 32.0485 |
| !51049 | `tch_norm_legit_no_training_avg_pool2d_cat_relu_18` | 56 | 7.8428 | 7.8775 |

| 方案 | Grid | 选中的 tiling | compile_mode | multibuffer | num_warps / num_stages |
| --- | --- | --- | --- | --- | --- |
| !51001 | GridNpu | `Y0BLOCK=808`、`Y0BLOCK_SUB=808`、`X1BLOCK_SUB=4` | simd_simt_template | true | 1 / 2 |
| !51049 | Grid1D | `XBLOCK=512`，`split_blocks=[8192]` | simt_only | true | 16 / 2 |

### 生成 DSL

**!51001** 的前向 `triton_poi_fused__native_batch_norm_legit_no_t_18` 将第二个 transition 的 `avg_pool2d_1`
与下游 BatchNorm、ReLU 和 `cat_7` 的部分写回融合。`y0` 枚举 `128 × 88 × 4 = 45056` 行，`x1` 枚举行内
四列。`Y0BLOCK` 控制分块，`y4 = y0 // 352` 从统一轴算出 batch 坐标。三个 store 依次写池化结果、ReLU 结果和
拼接输出的池化切片。后两个 store 使用不同的 batch stride `1408` 和 `1664`，沿用统一轴的 `y0_mask`。
运行时分块参数变为 `('Y0BLOCK',)`，与 `axis_names=['y0', 'x1']` 对齐。

```python
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    base_x1= tl.arange(0, X1BLOCK_SUB)
    for loop_y0 in range(loops_y0):
        y0_0 = y0_offset + (loop_y0 * Y0BLOCK_SUB) + base_y0[:,None]
        y0 = y0_offset + (loop_y0 * Y0BLOCK_SUB) + base_y0[None,:]
        y0_mask = y0 < min(Y0BLOCK+y0_offset, y0_numel)
        y0_0_mask = y0_0 < min(Y0BLOCK+y0_offset, y0_numel)
        x1_1 = base_x1[None,:]
        x1 = base_x1[:,None]
        # Coordinate transformation for different expansion patterns
        # Transform for index_6
        y4 = y0 // 352
        y3 = (y0 % 352) // 4
        y2 = ((y0 % 352) % 4)
        # Transform for index_7
        y4 = y0 // 352
        y5 = (y0 % 352)
        # ...
        tl.store(out_ptr0 + (x1_1 + 4*y0_0), tmp8.permute([1, 0]), y0_0_mask)
        tl.store(out_ptr1 + (x1 + 4*y2 + 16*y3 + 1408*y4), tmp23, y0_mask)
        tl.store(out_ptr2 + (x1 + 4*y5 + 1664*y4), tmp8, y0_mask)
```

**!51049** 对同一子图用 `Grid1D`。`xindex` 一次枚举 `XBLOCK` 个位置，覆盖 `128 × 88 × 4 × 4 = 180224`
个元素。其余坐标由 `xindex` 直接计算，三个 store 都使用 `xmask`。拼接输出仍按 batch stride 1664 写回。

```python
def triton_poi_fused__native_batch_norm_legit_no_training_avg_pool2d_cat_relu_18(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 180224
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 4)
    x1 = xindex // 4
    x6 = xindex
    x3 = ((xindex // 16) % 88)
    x4 = xindex // 1408
    x5 = (xindex % 1408)
    tmp0 = tl.load(in_ptr0 + (2*x0 + 16*x1), xmask, eviction_policy='evict_last')
    # ...
    tl.store(out_ptr0 + (x6), tmp8, xmask)
    tl.store(out_ptr1 + (x6), tmp23, xmask)
    tl.store(out_ptr2 + (x5 + 1664*x4), tmp8, xmask)
```
