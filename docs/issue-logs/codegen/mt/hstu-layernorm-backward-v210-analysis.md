---
title: MT HSTU LayerNorm Backward 在 torch_npu v2.10.0 上的性能差距分析与用例整改
---

# MT HSTU LayerNorm Backward 在 torch_npu v2.10.0 上的性能差距分析与用例整改

[返回 MT 单步性能总结](index.html)

## 当前结论

**建议优先修复外归约 split 的线性化和索引化简，保留转置内联与默认 KernelType。**
这个结论针对 MT 的两个形状和适配后的 NPU 路径。`torch_npu 2.10.0.post8.dev20261219`、
`torch 2.10.0+cpu`、`Triton-Ascend 3.6.0+dev20261217`、`CANN 9.2.0`。
在 Ascend950PR_9579 上用进程内实验验证，未修改安装包。第 5.10 节给出同卡实测。

- **物化的净收益由内联核的索引代码改变。** 同为 400 段，修正前物化令 self / cross 的
  dx + dw + db 分别减少 90.57 / 100.61 µs，修正并重新调优后，物化反而增加 12.56 / 13.27 µs。
  两种情况下两类图均为 12 轮方向一致。物化不会消除投影梯度核等其余开销。
- **KernelType 的效果取决于拆分状态。** 未拆分时请求 MIX 能选中更快的 SIMT。
  索引修正并拆分后，两组都选中相同的模板与分块，请求 MIX 后参数归约分别多耗时 2.05 / 1.33 µs。
- 第 5.6 节的原八组对照中，内联拆分核仍有冗余整除，FX + S 优于仅 S。
  第 5.10 节在同一基线上补了索引修正对照。按 MT 每步 8 次 self 和 8 次 cross 外推，
  修正内联相较物化并拆 400 或 480 段，分别少 0.21 或 0.23 ms 设备任务时间。
  **整网数据为理论外推，尚未运行完整 MT 训练。**

本例属于多轴融合归约。输出投影的双输出融合、输入投影的连续列求和及四类编译器问题见
[MT 外归约问题总览](mt-non-layernorm-hotspots.html)。其中四组投影的收益估算未计入 LayerNorm。

## 1. MT 原始 Trace 性能差距拆解

基于 MT 实采 Profiler（`eager/kernel_details.csv` 与 `inductor/kernel_details.csv`，Step 10–14 平均每步）：

| 指标 / 算子组 | Eager (ms/step) | Inductor (ms/step) | 差值 (ms/step) | 占比 / 备注 |
| --- | ---: | ---: | ---: | --- |
| 整网单步总设备耗时 | 108.482 | 145.521 | +37.038 (+34.14%) | Kernel 调用数 `2202 -> 2074 (-128)` |
| HSTU LN 参数梯度 4 组 `ba_*` | — | 31.096 | — | 见下表，全部 `Block Num=64, mte2=0.986~0.991` |
| HSTU LN 完整反向（含 `dx`） | 1.180（Q=192 `LayerNormGradV3`） | 33.033（含 `1.937` `dx`） | +31.854 | 占整网净劣化 **86.0%** |
| 输出投影反向转置与偏置求和 | 0.405 | 3.890 | +3.485 | 16 次/step，已扣除 Eager 转置和求和 |

输出投影的 `red_fused__unsafe_view_clone_sum_transpose_view_0` 同时写出转置结果和偏置梯度，
原始计数器为 `Block Num=64, mte2=0.0, vec=0.993`。它与 LayerNorm 的参数梯度核分别统计。

4 组主热点参数梯度核在原始 MT trace 中的硬件计数器：

| Kernel | 耗时 (ms/step) | Block Num | `aiv_mte2_ratio` | `aiv_vec_ratio` |
| --- | ---: | ---: | ---: | ---: |
| `model_1 / ba_1`（`dweight`, self） | 9.349 | 64 | 0.986 | 0.055 |
| `model_1 / ba_2`（`dbias`, self） | 6.168 | 64 | 0.991 | 0.040 |
| `model_0 / ba_2`（`dweight`, cross） | 9.499 | 64 | 0.986 | 0.055 |
| `model_0 / ba_3`（`dbias`, cross） | 6.081 | 64 | 0.991 | 0.040 |

原始 MT 的 `fx_graph_runnable.py` 包含 `NPU_INDUCTOR_SKIP_AUTOTUNE=1` 和
`TORCHINDUCTOR_PERSISTENT_REDUCTIONS=0`，与最小图的调优环境不同。

### 1.1 两类最小图在原始 MT 中的对应关系

最小图从注意力输出和投影结果两个 BF16 输入开始，保留 `SiLU → view → transpose → chunk`
以及 `LayerNorm(attn_out) × u` 的前反向。统计包括前向、输入梯度 dx、权重梯度 dw、偏置梯度 db、
清零和投影结果的梯度。投影矩阵乘和注意力计算都在最小图之外。

| 最小图 | 原始 MT 反向图 | Q / KV 长度 | 门控所在投影 | 门控分段 | dw / db |
| --- | --- | --- | --- | --- | --- |
| self 自注意力 | `model__1_backward_6.2` | 192 / 192 | `[38400,1024]`，Q、K、V、u | `split[3]` | ba_1 / ba_2 |
| cross 交叉注意力 | `model__0_backward_7.3` | 192 / 300 | `[38400,512]`，Q、u | `split[1]` | ba_2 / ba_3 |

cross 的 K、V 来自另一条投影。两类 LayerNorm 的输入均为 `[200,2,192,128]`，归约长度均为
`200 × 2 × 192 = 76800`。原始前向图第一次 bmm 输出分别为 `[400,192,192]` 和 `[400,192,300]`。
最小图 `--split-num 4` 和 `--split-num 2` 控制投影分段数。第 5 节的 480 是单独计算的归约分段数。

逐项核对原始图和最小图的默认 `output_code.py`，两类 dw、db 的归约轴序和投影地址分别一致。
例如 dw 的投影地址在 self 中为 `384 + x0 + 512*r2 + 1024*r1 + 196608*r3`，
cross 中为 `128 + x0 + 256*r2 + 512*r1 + 98304*r3`。
统计时需同时看投影宽度和输入个数。`ba_2` 在 self 中有 2 个输入，计算 db，在 cross 中有 5 个输入，计算 dw。

## 2. 默认路径的归约布局与并行度

### 2.1 未拆分时的转置内联和共享梯度

以 self 为例，门控分支 `u` 由投影的最后一段得到。

~~~python
mlp_out = F.silu(proj_out)  # proj_out: bf16[38400, 1024]
multi_head = mlp_out.view(200, 192, 2, 512).transpose(1, 2).contiguous()
u = multi_head.chunk(4, dim=-1)[-1]  # 逻辑 shape [200, 2, 192, 128]
out = self.layer_norm(attn_out) * u
~~~

在 Inductor IR 构建阶段出现两条关键机制叠加：

1. `torch/_inductor/lowering.py` 中 `clone` 默认延迟物化（保持为指向转置视图的 `Pointwise` loader），因此 `addmm/proj_out -> silu -> view -> permute([0,2,1,3]) -> clone -> split` 整条链直接沿 loader 穿透到下游 `native_layer_norm_backward`。
2. `torch/_inductor/ir.py:10093` 的 `StorageBox.should_realize_on_reuse` 虽然已经实现了“多用户重算节点（含 `exp`/`sigmoid` 等）自动物化”的启发式，但该逻辑被限制在 `if is_cpu(self.data):` 分支下。在 NPU 设备上直接返回 `False`。

共同使用的梯度是 `G = float(dy × u)`。在原始反向 FX 图中，self 对应 `convert_element_type_12`，
cross 对应 `convert_element_type_14`。self 中的 `convert_element_type_14` 仅转换长度为 128 的权重。
匹配时应看数据依赖、形状和用途，节点编号会随图改变。

- 内联时，dw 核的 dy 地址为 `x0 + 128*r1 + 24576*r2 + 49152*r3`，与投影的 H、Q 步长次序相反。
  未拆分时 dw 和 db 的 R 轴分别排成 `(200,2,192)` 和 `(200,192,2)`，生成两个独立的四维归约核。
  两个核各读取一次投影并执行 SiLU，核内还有 `permute` 与 `reshape`。
- 物化时，dx 核额外写出连续的 FP32 梯度 G。后续 dw 和 db 可共用它，合并成二维归约。
  本例 G 占 `200 × 2 × 192 × 128 × 4 = 37.5 MiB`。实际峰值还取决于缓冲区生命周期。
- 拆分后，即使保留内联，第一阶段也能同时计算 dw 和 db、共享一次 SiLU。不能据此把未拆分时的
  全部差距归因于非连续访存，也不能从多用户条件直接推出物化收益。

#### 生成 DSL 对照（保持原始缩进与行宽）

原生 `v2.10.0` 下（`hstu_layernorm_backward_repro.py --mode fused_silu_u`），`dweight`（`_1`）与 `dbias`（`_2`）拆成两个 4D 归约核，轴序互反且均内联 `tl.sigmoid`：

~~~python
@triton_heuristics.reduction(
    size_hints={'x0': 128, 'r3': 200, 'r2': 2, 'r1': 192},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*bf16', 'x0_numel': 'i32', 'r3_numel': 'i32', 'r2_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv'},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_clone_mul_native_layer_norm_b_1', 'mutated_arg_names': [], 'backend_hash': '016BE6B93D0F7F922D701793E8A47651210C806806051FD50DEB543DF103DDD9', 'split_axis': [0], 'tiling_axis': [0, 1, 2, 3], 'no_loop_axis': [], 'axis_names': ['x0', 'r3', 'r2', 'r1'], 'axis_static_values': (('x0', 128), ('r3', 200), ('r2', 2), ('r1', 192)), 'low_dims': {0}, 'numof_reduction_axis': 3, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'inductor_ascend_linear_mode': 'linear', 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused_clone_mul_native_layer_norm_b_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, x0_numel, r3_numel, r2_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr, R3BLOCK_SUB : tl.constexpr, R2BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
                    tmp0 = tl.load(in_ptr0 + (x0 + 128*r1 + 24576*r2 + 49152*r3), r1_mask & r2_mask & r3_mask & x0_mask, other=0.0).to(tl.float32)
                    tmp1 = tl.load(in_ptr1 + (384 + x0 + 512*r2 + 1024*r1 + 196608*r3), r1_mask & r2_mask & r3_mask & x0_mask, other=0.0).to(tl.float32)
                    ...
                    tmp3 = tl.sigmoid(tmp2)
                    tmp4 = tmp2 * tmp3
                    ...
                    tmp15 = tl.reshape(tmp14.permute([3, 0, 1, 2]), [X0BLOCK_SUB, R3BLOCK_SUB * R2BLOCK_SUB * R1BLOCK_SUB])
                    tmp17 = _tmp16 + tmp15
                    _tmp16 = tl.where((r1_mask & r2_mask & r3_mask & x0_mask).permute([3, 0, 1, 2]).reshape([X0BLOCK_SUB, R3BLOCK_SUB * R2BLOCK_SUB * R1BLOCK_SUB]), tmp17, _tmp16)
~~~

同时 `dbias` 核的轴序翻转为 `size_hints={'x0': 128, 'r3': 200, 'r2': 192, 'r1': 2}`：

~~~python
    size_hints={'x0': 128, 'r3': 200, 'r2': 192, 'r1': 2},
                    tmp0 = tl.load(in_ptr0 + (x0 + 128*r2 + 24576*r1 + 49152*r3), r1_mask & r2_mask & r3_mask & x0_mask, other=0.0).to(tl.float32)
                    tmp1 = tl.load(in_ptr1 + (384 + x0 + 512*r1 + 1024*r2 + 196608*r3), r1_mask & r2_mask & r3_mask & x0_mask, other=0.0).to(tl.float32)
~~~

开启重算多用户物化（`--realize-heavy-reuse`）后，上游在 `triton_per_fused_clone_mul_native_layer_norm_b_0` 顺带写出 `buf0 = (tangents_1 * u).float()`，下游 `dweight` 与 `dbias` 自动合并为单个 2D 融合核（`dual_reduction=False`，无 `tl.sigmoid` 与 4D `permute`）：

~~~python
@triton_heuristics.reduction(
    size_hints={'x0': 128, 'r1': 76800},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*bf16', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr2': '*bf16', 'out_ptr3': '*bf16', 'x0_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv'},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_native_layer_norm_backward_1', 'mutated_arg_names': [], 'backend_hash': '016BE6B93D0F7F922D701793E8A47651210C806806051FD50DEB543DF103DDD9', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['x0', 'r1'], 'axis_static_values': (('x0', 128), ('r1', 76800)), 'low_dims': {0}, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'inductor_ascend_linear_mode': 'linear', 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused_native_layer_norm_backward_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, out_ptr3, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
        for loop_r1 in range(loops_r1):
            r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[:,None]
            r1_mask = r1 < r1_numel
            tmp0 = tl.load(in_ptr0 + (x0 + 128*r1), r1_mask & x0_mask, other=0.0)
            tmp1 = tl.load(in_ptr1 + (x0 + 128*r1), r1_mask & x0_mask, other=0.0).to(tl.float32)
            tmp3 = tl.load(in_ptr2 + (r1), r1_mask, other=0.0)
            tmp5 = tl.load(in_ptr3 + (r1), r1_mask, other=0.0)
            tmp2 = tmp1.to(tl.float32)
            tmp4 = tmp2 - tmp3
            tmp6 = tmp4 * tmp5
            tmp7 = tmp0 * tmp6
            tmp8 = tl.reshape(tmp7, [R1BLOCK_SUB, X0BLOCK_SUB])
            tmp10 = _tmp9 + tmp8
            _tmp9 = tl.where((r1_mask & x0_mask).reshape([R1BLOCK_SUB, X0BLOCK_SUB]), tmp10, _tmp9)
            tmp11 = tl.reshape(tmp0, [R1BLOCK_SUB, X0BLOCK_SUB])
            tmp13 = _tmp12 + tmp11
            _tmp12 = tl.where((r1_mask & x0_mask).reshape([R1BLOCK_SUB, X0BLOCK_SUB]), tmp13, _tmp12)
        tmp9 = tl.sum(_tmp9, 0).reshape(1, X0BLOCK_SUB)
        tmp12 = tl.sum(_tmp12, 0).reshape(1, X0BLOCK_SUB)
        tmp14 = tmp9.to(tl.float32)
        tmp15 = tmp12.to(tl.float32)
        tl.store(out_ptr2 + (x0), tmp14, x0_mask)
        tl.store(out_ptr3 + (x0), tmp15, x0_mask)
~~~

### 2.2 旧版未拆分的二维外归约与独立微基准

在 `Triton-Ascend 3.6.0` 的二维融合核中，`split_axis=[0]` 只对 128 个输出列分块。
当 `X0BLOCK=3` 时共有 43 个块，每行连续读取 3 个元素，BF16 为 6 字节，FP32 为 12 字节。
`--realize-heavy-reuse` 下参数梯度为 923.19 µs，`aiv_mte2_ratio=0.962`，`aiv_vec_ratio=0.072`。

以下为 `two_stage_outer_reduction_bench.py` 手写两阶段归约的历史数据。第一阶段输出 `[S,128]`，
第二阶段合并为 `[128]`。表中 `materialized` 指提前准备归一化后的 `x_hat`，与第 5 节的 FX 物化 G 有别。

| 模式 | `RBLOCK` | `S=14` (µs) | `S=28` (µs) | `S=32` (µs) | `S=48` (µs) | `S=56` (µs) | `S=64` (µs) | 精度 (`dw/db rel_l2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw`（输入 `dy, x, mean, rstd`） | 16 | 149.16 | 76.15 | 66.76 | 46.55 | 40.97 | 67.75 | 0.0 / 0.0 (PASS) |
| `materialized`（输入 `dy, x_hat`） | 16 | 102.68 | 53.69 | 46.84 | 32.72 | 43.65 | 47.25 | 0.0 / 0.0 (PASS) |
| `raw`（输入 `dy, x, mean, rstd`） | 64 | — | 53.08 | — | **32.85** | 33.00 | 48.46 | 0.0 / 0.0 (PASS) |
| `materialized`（输入 `dy, x_hat`） | 64 | — | 34.66 | — | **22.34** | 22.57 | 31.55 | 0.0 / 0.0 (PASS) |

这组微基准没有覆盖完整门控链、dx 和生产中间结果的成本。22–33 µs 只描述上述两个手写归约核，
不能直接作为编译器生成的完整反向路径的性能目标。

## 3. 小模型复现用例审计与整改

### 3.1 原 `repro_hstu_gap.py` 的问题

1. 旧脚本默认 `--ln-config-mode original` 会劫持 `triton_config_npu_index`，把 `ba_2` 固定在
   `X0BLOCK=2, R2BLOCK_SUB=192`。旧版实测 3076 µs，`Block Num=56`，与原生调优结果不同。
2. **粒度偏粗，迭代慢**：单个完整 HSTU block 含注意力矩阵乘与长反向图，在 `INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1` 下冷编译常超过 8–15 分钟，不利于高频调试 LN backward 自身的 IR / codegen 行为。
3. **缺少关键硬件指标与干净启动器**：未汇总 `Block Num`、`aiv_mte2_ratio`、`aiv_vec_ratio`，且外层脚本硬编码了 `TORCHINDUCTOR_PERSISTENT_REDUCTIONS=0` 与 trace 特化开关。

### 3.2 整改方案（已归档至 `scripts/repro/hstu_layernorm_backward/`）

- `hstu_layernorm_backward_repro.py`：最小化 LN backward 复现（只保留 `proj_out -> silu -> view -> transpose -> contiguous -> chunk -> layer_norm * u`），支持 `--mode fused_silu_u`、`--realize-heavy-reuse`、`--mode contiguous_u` 与 `--split-num 4/2`（覆盖 self 与 cross）。默认不打任何 monkey-patch，输出完整精度表与 `Block Num / mte2 / vec`。
- `hstu_block_inductor_repro.py`：整改后的单块 HSTU（`--kind self` / `--kind cross`）复现。默认走原生 autotune，仅显式传 `--match-trace-config` 才复现原 trace 固定分块。
- `two_stage_outer_reduction_bench.py`：两阶段外归约微基准，专门量化 split-reduction 收益上限。
- `run_npu_perf.sh`：统一封装 `INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1` 与 `LD_PRELOAD=.../libmspti.so`。

---

## 4. 旧版 Triton-Ascend 3.6.0 的历史结果

测试环境：Ascend 950PR (`Ascend950PR_9579`, 56 核)，`torch 2.10.0+cpu`，`torch_npu 2.10.0.post7`，`Triton-Ascend 3.6.0`，`CANN 9.2.0`，统一经 `run_npu_perf.sh` 开启 `INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1` + `libmspti.so`。

### 4.1 最小化 LN Backward 复现（`hstu_layernorm_backward_repro.py`）

| 配置 | Eager 总耗时 (µs) | Inductor 总耗时 (µs) | 参数梯度核耗时 (µs) | Block Num | `mte2` / `vec` | `grad_layer_norm.bias` 精度 (`max_abs / rel_l2`) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `fused_silu_u` | 709.84 | 3466.75 | 3092.44（两个 4D 核） | 16 / 16 | 0.213/0.789 与 0.157/0.995 | 277.46 / 0.8078（未通过） |
| `fused_silu_u` + `--realize-heavy-reuse` | 721.81 | 1298.38 | `923.19`（1 个 2D 融合核） | 43 | `0.962 / 0.072` | `2.0 / 0.00369`（PASS） |
| `contiguous_u`（无上游转置视图） | 151.70 | 1366.15 | `1281.34`（1 个 2D 融合核） | 43 | `0.972 / 0.057` | `2.0 / 0.00286`（PASS） |

注：上述 `Eager` 中单次 `aclnnLayerNormBackward_LayerNormGradV3_LayerNormGradV3` 耗时为 `89.76 µs`（`Block Num=56, mte2=0.645, vec=0.747`）。`fused_silu_u + --realize-heavy-reuse` 相比 `contiguous_u` 更短（`923.19 µs` vs `1281.34 µs`），因为前者上游已顺带写出 `buf0 = (dy * u).float()`，减少了归约核内的一次 `bf16 -> f32` 读取与乘法。

### 4.2 整改后单块 HSTU 复现（`hstu_block_inductor_repro.py --kind self`）

| 配置 | Eager 总耗时 (ms) | Inductor 总耗时 (ms) | 差值 (ms) | LN 参数梯度核耗时 (µs) | 同源次热核 `red_fused__unsafe_view_..._0` (µs) | 精度状态 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 原生 `v2.10.0` | 1.763 | 5.003 | +3.239 | `1987.88 + 1095.89 = 3083.77`（2 个 4D 核, `blk=16/16`, `vec=0.795/0.995`） | `228.49`（`blk=32, mte2=0.000, vec=0.996`） | **FAIL**（`grad_layer_norm.bias max_abs=79.625, rel_l2=0.6086`） |
| `--realize-heavy-reuse` | 1.763 | 2.871 | +1.108 | `927.13`（1 个 2D 融合核, `blk=43, mte2=0.962, vec=0.072`） | `230.26`（`blk=32, mte2=0.000, vec=0.997`） | 全项 **PASS**（`dweight rel_l2=0.00506`, `dbias rel_l2=0.00327`） |

## 5. 拆分归约与线性化失败定位

第 5.1 至 5.5 节的设备实验使用 `torch_npu 2.10.0.post7` 和 `Triton-Ascend 3.6.0+dev20261217`。self 的 db 使用
`X0BLOCK=8`、`R3/R2/R1BLOCK_SUB=(4,192,1)`、`simd_simt_template`，
相对 BF16 eager 的 L2 误差为 0.003689，原始选块通过。无需在 Inductor 中过滤该配置。
验证范围为独立 db 和两类最小图，未在新基线上重跑完整 MT 或第 4 节的单块 HSTU。

### 5.1 前期三因素对照（post7，含回退，仅用于诊断）

表中 split 表示复用 PyTorch 上游的归约拆分算法。执行代码由哪个后端生成，需要逐个检查生成物。
表中标有“跳过线性化”和“调度回退”的行不计入目标路径性能。

使用 `hstu_layernorm_backward_repro.py` 的 `fused_silu_u` 模式，按下述条件做进程内对照。
仅用于验证优化方向，未改安装源码。`torch_npu` 的相关 codegen 源码与 `3363ea59d49` 一致。

- **FX** 在 post-grad 图对 G 标记 `inductor_realize_to_strides`，确认生成代码中 dx 同时写出 G。
  匹配 NPU 连续 FP32 转换节点、至少三个用户、上游保留末维的转置和 sigmoid，以及下游
  两个对前三维求和的归约和至少一个末维归约。该规则与旧实验的 `--realize-heavy-reuse` 不同。
- **split** 在注册 NPU 前保存 PyTorch 2.10 的 `Reduction.num_splits`，注册后将
  `sum(X=128,R=76800)` 和派生的第一阶段归约交给上游函数，其他归约保持 NPU 默认。
  `torch_npu/_inductor/ir.py` 默认在本例返回 1，仅打开 `config.split_reductions` 不会拆分。
- **MIX** 在 `NPUIndexTritonKernel.__init__` 完成后，单独给目标参数归约请求 `SIMD_SIMT_MIX`。
  拆分时对两个阶段都请求混合搜索。最终编译模式由调优选择，dx 仍走默认路径。

启用 aggressive autotune 和 MSPTI，预热 5 轮，每组统计 12 轮单流设备任务的耗时之和，表内为均值，单位 µs。
调优与编译时间不计入稳态。全部 16 组的前向输出、dx、投影梯度、dw 和 db 均通过与 eager 的精度对照。
测试为单卡，设备有 UB Link 告警，没有跨卡通信。另一次有外部负载及温度告警的性能试跑已剔除。

| 启用项 | self dw + db | cross dw + db | self 最小图 | cross 最小图 |
| --- | ---: | ---: | ---: | ---: |
| 默认 | 3123.67 | 3091.82 | 3500.71 | 3306.77 |
| FX | 912.19 | 927.88 | 1326.33 | 1174.07 |
| MIX | 788.19 | 760.77 | 1165.24 | 972.09 |
| split（跳过线性化） | 236.15 | 235.61 | 624.46 | 446.94 |
| FX + MIX | 278.65 | 276.71 | 693.01 | 529.63 |
| FX + split（调度回退） | 115.75 | 115.07 | 540.73 | 357.06 |
| split + MIX（跳过线性化） | 85.07 | 86.85 | 467.68 | 305.53 |
| FX + split + MIX | 45.45 | 42.42 | 474.80 | 289.16 |

### 5.2 上游默认切成 480 段时的归约轴

只切换 KernelType 时，dw、db 保留第 2 节的三个 R 轴。打开上游 split 后，两者的日志均为
`CHOICE [128] [200, 2, 192] ReductionHint.OUTER 480`。
`torch/_inductor/ir.py` 的 `Reduction.create_multilayer` 先将三维归约域相乘，再计算段长
`ceil(76800 / 480) = 160`。`_multilayer_wrap_loader` 把每段的局部行号映射回原输入坐标。

| 阶段 | 非归约轴 | R 轴 | 生成结果 |
| --- | --- | --- | --- |
| 部分和 | `y0=480, x1=128` | `r2=160` | 一次计算两份 FP32 `[128,480]` 部分和，共 480 KiB |
| 合并 | `x0=128` | `r1=480` | 同一合并核分别对 dw 和 db 调用一次，均已计时 |

第一阶段中 `y0` 是段号，`x1` 是通道，只有 `r2` 参与归约。即使不物化 G，仍需保存上述部分和。
对原始投影的读取可等价写为以下坐标。两类图均保留转置布局。

~~~python
t = 160 * y0 + r2
b, h, q = t // 384, (t // 192) % 2, t % 192
offset_self = 196608 * b + 1024 * q + 512 * h + 384 + x1
offset_cross = 98304 * b + 512 * q + 256 * h + 128 + x1
~~~

### 5.3 线性化在哪一步失败

#### 先判定实际执行路径

在 `torch_npu/_inductor/codegen` 记录第一阶段的索引变换、调度器 `codegen_node` 的异常和生成代码。

| 触发点 | 实际路径 | 判定依据 |
| --- | --- | --- |
| `ir.py::transform_dims_in_indexing` 提前返回 | 仍用 `NPUIndexTritonKernel`，跳过访存线性化 | `GridNpu` 和 `linear`，投影地址保留整除、取余 |
| `NPUTritonScheduling` 抛异常 | `NPUCombinedScheduling` 捕获后改用 `NPUNoLinearTritonScheduling` | `Grid1D` 和 `no_linear` |
| 完整 NPU 路径 | 索引变换和模板检查都通过 | 无上述跳过或异常，`GridNpu` 和 `linear`，本例投影地址仅含乘加 |

仅 split 和 split + MIX 的两阶段函数体在同一类图中逐字相同，第一阶段都在索引分析处提前返回。
MIX 改变了允许搜索的模式，未修复索引。FX + split 在默认模板下实际进入了第二条路径，
FX + split + MIX 的原始测试通过了线性化。不能从最终精度通过推断编译过程没有回退。

#### 1. 每段 160 行时确实存在跨边界进位

第 5.2 节的 self 第一阶段使用下列投影读取地址。日志报
`Skip memory access linearization due to can not split expression`。

~~~python
            tmp1 = tl.load(in_ptr1 + (384 + x1 + 512*((((r2 + 160*y0) // 192) % 2)) + 1024*(((r2 + 160*y0) % 192)) + 196608*((r2 + 160*y0) // 384)), r2_mask & x1_mask & y0_mask, other=0.0).to(tl.float32)
~~~

`analyze_expression` 要证明可以把整除、取余分别分配到段号和段内行号上。以 batch 坐标为例，
`(r2 + 160*y0) // 384` 中两项的最大余数为 159、352，和为 511，不能证明无进位。
例如 `y0=2, r2=64` 时，`(320 + 64) // 384 = 1`，但 `320 // 384 + 64 // 384 = 0`。
枚举全部 76800 行，480 段中有 320 段跨越 head 的 192 行边界，160 段跨越 batch 的 384 行边界。
若强制按项拆开，batch 坐标会有 12800 行错误。不能强行置 `can_split_all=True`。

另有一处分析器问题。PyTorch 2.10 的 `ModularIndexing(t,192,2)` 表示 `(t // 192) % 2`。
`analyze_modular_expression` 把后两项按区间上下界计算，日志出现 `mod = 2 - 192 + 1 = -189`。
需要分别推导整除进位和商取余的条件。仅修正这个负值仍无法消除上述真实进位。

#### 2. 对齐 Q 轴后，静态常量误入符号分支

实验保留上游 `create_multilayer`，在 `num_splits` 返回后仅对目标 dw、db 将段数改成
`B × H = 400`，每段包含完整的 `Q = 192` 行。此时 `0 ≤ r2 < 192`，
`b = (r2 + 192*y0) // 384 = y0 // 2`、`h = y0 % 2`、`q = r2`。
枚举全部 76800 行，原始坐标、两种投影地址和切分后的坐标逐项一致。

仅改变段长仍会跳过线性化。`ir.py::analyze_floordiv_expression` 的现场日志如下。

~~~text
expr can not split, max_remainder_sum 383 and divisor 384 have symbols, cannot compare
~~~

最大余数和为 `191 + 192 = 383`。这两个常量的实际类型都是 `sympy.Integer`，都有 `free_symbols` 属性，
但集合为空。源码用 `hasattr` 提前进入符号分支，执行字符串包含判断，数值比较分支没有执行。
实验为这个静态正整数场景优先比较 `383 < 384`。在 post7 中，`split_expression` 随后拆开整除。
post8 还有一次余数检查，见第 5.9 节。以下是 post7 的行为。
`rebuild_flattened_dims` 将 `y0 // 2` 与 `y0 % 2` 还原为 `y3=B`、`y4=H`，
`r2=Q` 仍是唯一归约轴。以下为修正后 self 第一阶段 MIX 的原始读取语句。

~~~python
            tmp1 = tl.load(in_ptr1 + (384 + x1 + 512*y4 + 1024*r2 + 196608*y3), r2_mask & x1_mask & y3_mask & y4_mask, other=0.0).to(tl.float32)
~~~

第一阶段实际调用参数为 `(200,2,128,192)`，其中 200、2、128 均为非归约维。
两份 FP32 部分和的逻辑形状是 `[128,400]`，合计 400 KiB。第二阶段对 400 段分别合并 dw、db。

#### 3. 索引成功后，默认模板在 mask 处回退

`triton.py::NPUIndexTritonKernel.filter_masks` 可以省略静态满块维的边界判断。
在默认模板中，`y4_mask` 和 `x1_mask` 被省略。此时 `reduction` 生成的语句如下。

~~~python
            _tmp16 = tl.where((r2_mask & y3_mask).reshape([Y3BLOCK_SUB, Y4BLOCK_SUB, R2BLOCK_SUB, X1BLOCK_SUB]), tmp17, _tmp16)
~~~

失败配置的目标形状为 `[4,2,3,128]`，mask 为 `[4,1,3,1]`。reshape 无法把 12 个元素改成 3072 个。
`make_ttir_for_check` 抛出 `NoTritonConfigsError`，实际捕获到 `NO_LINEAR op2_op4`，
最终生成 `Grid1D`。第 5.1 节 FX + split 的失败也来自同一语句，其元素数为 24 和 3072。
单 R 轴的值和 mask 保留相同维序，可用 `tl.broadcast_to` 扩展缺少的维度。
首次对照使用的开发分支 `c7a1038941` 已对单 R 轴广播。第 5.4 节实测的 `2.10.0.post7` 仍使用 reshape。
重新核对官方 `v2.10.0` 分支 `98a3580d18` 和日构建 `20261219.3` 的 `codegen/triton.py`，
二者均仅在 `self.persistent_reduction and num_reduction_axes == 1` 时广播。
本例部分和核是非持久化归约，仍需检查省略满块 mask 后的形状。
另外从日构建 wheel 直接提取 `analyze_floordiv_expression` 等分析函数，在本地用相同静态范围重放。
`383 < 384` 仍被误拒，`ModularIndexing(t,192,2)` 仍被算出 `mod=-189`。该检查不涉及设备执行。

### 5.4 逐步排除失败路径

使用同一 self 最小图、默认 KernelType，除指定因素外不改变程序。下表只对最后一行做目标路径验收。
`dw + db` 为第一阶段及两次合并之和，数据来自 12 轮单流设备任务均值。

| 内联实验 | 索引分析 | 第一阶段生成路径 | dw + db |
| --- | --- | --- | ---: |
| 上游 480 段，每段 160 行 | 真实进位 | GridNpu，跳过线性化 | 236.15 µs |
| 改为 400 段，每段 192 行 | 误拒绝 383 < 384 | GridNpu，跳过线性化 | 151.42 µs |
| 再修正静态整数比较 | 通过 | mask reshape 异常，回退 Grid1D | 138.44 µs |
| 再补单 R 轴 mask 广播 | 通过 | GridNpu，全程通过 | 58.48 µs |

最终第一阶段包含以下语句。`tl.broadcast_to` 在两个被省略的维度重复同一个有效性判断，保留原有边界语义。

~~~python
            _tmp16 = tl.where(tl.broadcast_to((r2_mask & y3_mask), [Y3BLOCK_SUB, Y4BLOCK_SUB, R2BLOCK_SUB, X1BLOCK_SUB]), tmp17, _tmp16)
~~~

单独验证原始 FX + split 的调度回退时，保持 480 段、物化 G 和默认 KernelType，只改广播。
self 和 cross 第一阶段均从 `no_linear / Grid1D` 恢复到 `linear / GridNpu`，dw + db 分别为 44.35 和 44.32 µs。
该场景的部分和核已经从连续 G 读数，没有内联投影的跨界问题。

### 5.5 前期完整 NPU 路径实测（post7）

沿用第 5.1 节计时口径。下列结果均为本次进程内试验，未合入生产代码。检查每个目标核的生成代码、
索引、异常日志和调优选块。没有跳过线性化，没有触发 `NPUNoLinearTritonScheduling`，
五项精度均通过。时间单位为 µs，括号内为中位数。合计基于每轮原始时长，分项单独四舍五入。

| 方案 | 分段数 | self dw + db | cross dw + db |
| --- | ---: | ---: | ---: |
| 内联，默认模板 | 400 | 58.48（58.65） | 57.17（56.98） |
| 内联，MIX | 400 | 60.41（60.38） | 67.56（57.74） |
| 物化，默认模板 | 480 | 44.35（44.52） | 44.32（44.47） |
| 物化，MIX | 480 | 45.45（45.52） | 42.42（42.30） |

默认内联第一阶段在 self、cross 上分别为 48.99、47.67 µs，两次合并合计 9.48、9.51 µs。
MIX 第一阶段也选到 `simd_simt_template`。cross 的 MIX 组有一轮参数梯度耗时达到 177.18 µs。
保留这轮数据，并用固定选块复核，避免用独立进程的平均值判断 MIX 优劣。
早期配对对照中的内联分支跳过了线性化，相关增益不再使用。

#### 固定选块后交替执行四种方案

self 和 cross 各用一个进程，每个进程重放四组生成代码，各组沿用自己的调优结果，逐核核对最终选块。
四组共用前向、清零和投影梯度核，同一布局的两组还共用 dx 核。每轮按
`ABDC / BCAD / CDBA / DACB` 顺序执行，平衡各组在序列中的位置。预热 5 轮，统计 12 轮，
每组共 48 次。所有组的五项精度对照均通过。下表为每次的平均设备任务时长，单位 µs。

| 方案 | 分段数 | self dw + db | cross dw + db | self 最小图 | cross 最小图 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 内联，默认模板 | 400 | 58.21 | 57.20 | 443.94 | 269.28 |
| B 内联，MIX | 400 | 60.49 | 57.89 | 445.24 | 270.15 |
| C 物化，默认模板 | 480 | 44.56 | 44.21 | 468.83 | 291.39 |
| D 物化，MIX | 480 | 45.86 | 44.82 | 469.26 | 292.61 |

默认模板下，物化方案的 dw + db 在 self、cross 上分别节省 13.66、12.99 µs，
但 dx 同时写出 G，耗时分别从 78.37、73.20 µs 升到 102.41、102.05 µs。
仅算 dx + dw + db，物化方案已经更慢。相同投影梯度核在两种执行序列中的耗时也有差异，
self 为 217.09 和 230.55 µs，cross 为 75.50 和 80.76 µs，尚未隔离该差异的成因。

以每轮内的均值比较，默认模板和 MIX 下，self、cross 的 12 轮最小图均为内联方案更快。
默认模板下，物化方案的最小图平均多耗时 24.89、22.12 µs。两种布局采用的段数不同，
该差值只代表上述完整方案的差异，不能单独归因于 FX。内联时请求 MIX 也没有显示出稳定收益。

### 5.6 三项开关的整网理论收益对比（保留冗余整除）

本表保留首轮适配实现。内联拆分组仍包含第 5.9 节的冗余整除。修正后的同卡复测见第 5.10 节。
MT 原始记录给出的设备任务耗时和为 **145.521 ms**，相邻两步首个设备任务的平均起始间隔为 **187.447 ms**。
下表替换了原始参数归约耗时，包括默认组。表中 **192.41 ms 是推算值**，不能当作 MT 实测步间隔。

下表使用第 5.8 节的实测数据。FX 表示物化共享梯度，K 表示把参数归约的 KernelType 改为
`SIMD_SIMT_MIX`，S 表示按访存布局适配 split reduction。默认组关闭三项实验开关，照常自动调优。
时间单位为 ms/步。吞吐提升以新包默认组为基线。步间隔列按节省时间全部转化计算。

| 方案 | 估算设备任务耗时和 | 每步节省 | 估算步间隔 | 吞吐提升，转化 50% | 吞吐提升，转化 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认 | 150.46 | 0.00 | 192.41 | 0.00% | 0.00% |
| FX | 129.90 | 20.56 | 171.85 | 5.64% | 11.96% |
| K | 126.86 | 23.61 | 168.80 | 6.54% | 13.98% |
| S | 117.07 | 33.39 | 159.02 | 9.50% | 21.00% |
| FX + K | 119.29 | 31.18 | 161.23 | 8.82% | 19.34% |
| FX + S | 115.54 | 34.92 | 157.49 | 9.98% | 22.17% |
| K + S | 117.07 | 33.39 | 159.01 | 9.50% | 21.00% |
| FX + K + S † | 116.57 | 33.89 | 158.52 | 9.66% | 21.38% |

† 三项全开的 cross 首次独立运行精度失败。原配置重放与交替实测均通过，这一行仅供诊断，见第 5.8 节。

#### 怎样复算

原始 MT 第 10 至 14 步的设备任务时长之和平均为 145.521 ms，其中 dw + db 占 31.096 ms。
五个起点只能得到四个完整步间隔。第 10 至 13 步的间隔平均为 187.447 ms，dw + db 占 31.077 ms。
其他任务保留原始 MT 耗时。只有物化组加上实测的 dx 写出 G 的额外时间。
计算时不把整个最小图乘 16，以免重复计算未改动的前向、清零和投影梯度。

~~~text
P = 8 × (self 的 dw + db 耗时 + cross 的 dw + db 耗时) / 1000
D = 物化时 8 × (self 的 dx 增量 + cross 的 dx 增量) / 1000，内联时为 0
设备任务耗时和 = 145.521 − 31.096 + P + D
新包默认步间隔 T0 = 187.447 − 31.077 + P默认 = 192.41 ms
每步节省 Δ = P默认 − P − D
转化比例为 p 时的步间隔 = T0 − p × Δ
等批量吞吐提升 = T0 / (T0 − p × Δ) − 1
~~~

P、D 中的单次输入值为 µs，换算后为 ms。FX + S 组的 P 为 0.709 ms，D 为 0.410 ms。
默认组也用新包的实测 P 替换了原始 trace 的参数梯度耗时，因此表中 192.41 ms 是估计值。
此前单独 split 的 17.89% 直接相对历史 trace 的 187.45 ms 计算，不能与本表的同包收益混用。
50% 和 100% 是两种时间重叠假设。实际端到端吞吐还会受负载、图融合和设备型号影响。

### 5.7 GPU 和 NPU 的 R 轴对应关系

原图中 dw 和 db 都对 `[200,2,192,128]` 的前三维求和。应区分求和的逻辑维度、调度分组和实际的归约循环。
下面对照 PyTorch `v2.10.0` 源码 `449b176841` 和 torch_npu `v2.10.0` 源码 `98a3580d18`。

| 层次 | CUDA | NPU |
| --- | --- | --- |
| lowering | `[128]` 输出和 `[200,2,192]` 归约域 | 相同 |
| 拆分决策 | `Reduction.num_splits` 通过读地址判定 OUTER，再按设备并行度、输出数和总 R 选 S | NPU 接管 `num_splits`，原生实现对本例返回 1 |
| 调度分组 | `SIMDScheduling.group_fn` 对每组取乘积 | `NPUTritonScheduling.group_fn` 用 `NumelList` 保留各维长度 |
| 未拆分、未做混合顺序融合的内联核 | 一个 `R=76800` 循环，在循环内还原 B、H、Q | 一个归约范围树，树中有三个参与分块的变量，分别是 B、H、Q |

PyTorch `lowering.py::_make_reduction_inner` 按输入维度收集 `reduced_sizes`，
`ir.py::Reduction.create_multilayer` 在 `S > 1` 的普通拆分路径把归约总长切成 S 段。
NPU 的 `_inductor/ir.py::num_splits` 仅在输出数为 1 时尝试拆分。本例有 128 个输出，因此返回 1。
`codegen/scheduling.py::create_tiling` 也创建单个 `r` 根。
`codegen/triton.py::numof_reduction_axis` 返回 `len(root.var_list)`，统计的是根下的变量数。
因此一个归约范围树可以对应多个 R 轴。原图 dw 保留 `B,H,Q`，db 保留 `B,Q,H`。

#### 为什么三个逻辑轴能在 CUDA 上合成一个循环

在 RTX 4090（128 个 SM）用 `torch 2.10.0+cu126` 和 `triton 3.6.0` 运行第 1.1 节的两类最小图。
每类各测默认融合、普通 split、关闭两项优化、先 reshape 再做普通 split 四组。
8 组均通过前向及四项梯度的 eager 对照，最大相对 L2 为 0.003935。这里只核对实际生成代码和精度。
另外从原始 self、cross 的 `fx_graph_transformed.py` 提取投影、门控和 dx、dw、db 的依赖，
用 CUDA FakeTensor 和同版 `GraphLowering.codegen` 离线改变 SM 数和分段条件。

- 关闭 `triton.mix_order_reduction` 和 split 时，dw 的 `r0_numel=76800`。
  `r0_index % 192`、`(r0_index // 192) % 2` 和 `r0_index // 384` 仍然出现在读取地址计算中。
  三个坐标从同一个循环变量派生，各自没有独立的循环和分块参数。
- 保持混合顺序融合关闭，仅打开普通 split，`S=600`，两个阶段各有一个 R 轴，长度依次是 128 和 600。
  离线将并行度参数改为 56，得到 `S=480` 和 `R=160`，复现了第 5.2 节中的跨界索引。
  CUDA 直接保留整除和取余。NPU 的访存线性化需要继续把这些表达式拆成可独立分块的坐标。
- CUDA 默认启用 `triton.mix_order_reduction`。该子图将沿通道的 dx 和沿行的 dw、db 部分和融合，
  出现 `MixOrderReductionGrid`。虽然 lowering 初选 `S=600`，最终生成的 `RSPLIT_SIZE=64`，
  即每个程序处理 64 行，写出两份 `[1200,128]` 部分和，分别沿第 0 维求和。
  这里的 `r0_numel=128` 表示 dx 的通道维。dw、db 通过 `tl.sum(..., 0)` 和循环累加处理行维。

最后一种调整发生在 `codegen/simd.py::_codegen_mix_order_reduction`。
`scheduler.py::MixOrderReduction.can_fuse` 将支持设备限定为 CUDA 和 XPU 的 Triton 路径。
`torch_npu/_inductor/config.py` 关闭该融合。第 5.1 节中的 MIX 仅控制 NPU 编译模式搜索，
与这里的混合顺序归约融合相互独立。

#### S 的计算是否只面向多个 R 轴

`S` 是第一阶段输出的部分和份数。普通 split 中每份处理 `ceil(R / S)` 行。
选择是否拆分要看并行度、归约长度和额外读写，单 R 轴同样可能需要拆分。
`choices.py::reduction_split_factor` 只接收设备、归约总长、输出总数和是否为内归约。
用连续输入分别对 `[76800]`、`[400,192]`、`[200,2,192]` 做外归约，均保留 128 个输出。
离线实测三者在 128 个 SM 下都选 600 段，在 56 个 SM 下都选 480 段。

段长是否需要对齐原始维度取决于地址表达式。self 的 dy 和内联投影沿 `(B,H,Q)` 的步长分别为
`(49152,24576,128)` 和 `(196608,512,1024)`。把 H 和 Q 合为一个等步长维度时，
dy 满足 `24576 = 192 × 128`，投影不满足 `512 = 192 × 1024`。合并后投影仍需还原 H、Q。

- 反例一，物化连续 G 后，原始求和仍有三个维度，NPU 未拆分核已经能用一个 `R=76800`。无需为轴数强制对齐。
- 反例二，在两项求和前分别插入 `reshape([76800,128])`，改成沿第 0 维求和。
  在 4090 上，lowering 确实只收到一个 `[76800]` 归约轴，但仍选择 600 段。
  逐字比较 self 和 cross 各自的普通 split 与预先合轴组，两阶段的归约函数体均完全相同，整除和取余仍在。

#### 直接展平的含义

为检查逻辑轴数对 codegen 的影响，曾单独改写两处求和。以 db 为例，改写前后等价于以下表达式。

~~~python
db = G.sum(dim=(0, 1, 2))
db_flat = G.reshape(76800, 128).sum(dim=0)
~~~

这个诊断只改变求和的输入形状与维号，未要求写出共享梯度 G。新包上 lowering 收到一个 R，分段数仍为 1。
NPU 将两项求和融合，再把 R 拆成 `(38400,2)`。投影地址依然通过 `t = 2*r2 + r3` 计算
`t // 384`、`(t // 192) % 2` 和 `t % 192`。self 和 cross 的 dw + db 耗时均超过 6 ms。
该诊断不参加三项开关的整网收益对比。FX 物化实际写出 G，详见第 5.8 节。

本例应保留 B、H、Q 的边界信息供分段时使用，第一阶段按 `B × H` 分派 400 份工作，段内只归约 Q。
第二阶段沿 400 份部分和归约。选择 S 时尚未生成 kernel，不能依赖最终 `numof_reduction_axis`。
可先针对存在跨界投影读取的静态外归约引入对齐候选，验证段内地址、部分和开销和设备并行度。
本例未证明所有可对齐段长中 192 最优，也没有证据支持在所有归约中强制保留或合并原始轴。

### 5.8 当前日构建的三项开关与实测

通过 `scripts/tools/download_torch_npu_daily.py` 下载 `v2.10.0` 的 `20261219.3` 日构建。
wheel 提交为 `aac743d702`，本地官方分支 `98a3580d18` 仅多一次 op-plugin 引用更新。
对比 wheel、设备安装目录与本地的 `_inductor/ir.py`、`codegen/ir.py`、`codegen/triton.py`、
`codegen/scheduling.py` 和 `codegen/npu_combined_scheduling.py`，五份代码一致。

#### 三项开关分别改变什么

- **FX 物化**。沿用第 5.1 节的 post-grad 匹配规则，对共享梯度 `G = float(dy × u)` 设置
  `inductor_realize_to_strides`。生成代码分配 `[200,2,192,128]` 的 FP32 缓冲区。
  核对 dx 写出 G、dw 和 db 从该缓冲读取，两个求和仍然对前三维归约。匹配条件只表明可以复用 G。
- **K 修改 KernelType**。仅对参数归约的所有阶段请求 `SIMD_SIMT_MIX`。
  `runtime/triton_heuristics.py::_triton_config_npu_index_legacy` 依次为 `SIMT_ONLY` 和
  `SIMT_TEMPLATE` 枚举选块，再由设备调优选择。dx 的 KernelType 保持默认。下表记录最终编译模式。
- **S 适配 split reduction**。复用上游普通外归约拆分。内联读投影时按 Q 对齐到 400 段，每段 192 行。
  物化后部分和核读取连续 G，沿用上游的 480 段，每段 160 行。两者的部分和核都同时计算 dw 和 db，
  再分别合并，包含第 5.3 节的静态整数判断和按需广播 mask 处理。相关调整只在试验进程内生效。

这些开关保留现有的转置内联。FX 改变 G 的保存位置，K 改变可搜索模板，S 改变并行工作量。
不同布局采用不同段数，开关组合的差额包含这部分交互，不能据此承诺所有同类图物化都会加速。

#### 同包交替复测

对 self 和 cross 分别编译全部八组，启用 aggressive autotune、MSPTI。目标核均为 `GridNpu` 和
`linear`，未记录线性化跳过或 `NPUNoLinearTritonScheduling` 回退。内联拆分组保留新包的索引处理。
各组参数归约沿用原来选中的配置。同类图共用前向、清零和投影梯度核，布局相同的组共用 dx 核。
逐核检查共享前的函数体及重放选块。预热 5 轮，统计 12 轮。每轮每组在 8 个执行位置各运行一次，
共 96 次。表中单次耗时取 12 个轮均值的中位数。若改用全部 96 次的均值，FX + S 的理论吞吐提升仍为 22.17%。

下表前两列为单次 dw + db 的核耗时之和，单位 µs。P、D 为第 5.6 节使用的每步耗时，单位 ms。
“模板”表示 `simd_simt_template`，“SIMT”表示 `simt_only`。双值依次对应 dw、db 两个独立核，
或拆分后的部分和核、合并核。物化且不拆分时两项梯度融合成一个核。

| 方案 | self | cross | 每步 P | 每步 D | self 实际模式 | cross 实际模式 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 默认 | 2278.91 | 2225.69 | 36.037 | 0.000 | 模板 / 模板 | 模板 / 模板 |
| FX | 917.62 | 965.96 | 15.069 | 0.410 | 模板 | 模板 |
| K | 749.52 | 804.41 | 12.431 | 0.000 | SIMT / SIMT | SIMT / SIMT |
| S | 158.87 | 172.09 | 2.648 | 0.000 | 模板 / 模板 | 模板 / 模板 |
| FX + K | 278.94 | 277.42 | 4.451 | 0.410 | SIMT | SIMT |
| FX + S | 44.96 | 43.63 | 0.709 | 0.410 | 模板 / 模板 | 模板 / 模板 |
| K + S | 158.94 | 171.72 | 2.645 | 0.000 | 模板 / 模板 | 模板 / 模板 |
| FX + K + S † | 46.03 | 171.29 | 1.739 | 0.410 | 模板 / 模板 | SIMT / SIMT |

同一物化状态的四组共用 dx 实现。每轮在两种状态下分别求平均，取 12 个配对差值的中位数，
得到 self、cross 的 dx 分别增加 24.14、27.14 µs。逐轮比较实测 dx + dw + db，
FX + S 在两类图各 12 轮中都快于仅 S。K + S 与仅 S 的最终模式相同，整网估算差异不足 0.01 ms。
三项全开的 cross 最终两个阶段都选中 SIMT，参数梯度为 171.29 µs，FX + S 为 43.63 µs。

第一张卡重放 self 时，共用前向任务 768 次中有 115 次时长超过其中位数的 1.5 倍。
在另一张空闲同型号卡上，保持相同代码与选块对两类图完整复测。相同检查下，两类图均为 0 次。
两张卡上最快的组合相同。表中统一采用第二张卡的全部样本，未对单一方案筛掉慢样本。

#### 精度范围

16 次独立编译中，三项全开的 cross 首次出现 dx 含 NaN 和梯度偏差，未采用这次性能数据。
不改生成代码与任何选块，连续重放原配置 3 次，每次五项均通过。两张卡的交替试验也逐组核对前向、
dx、投影梯度、dw、db，均通过，主表所用的 80 项对照最大相对 L2 为 0.003689。
首次异常原因尚未确定，不能据此认定某个选块有误。未在 Inductor 过滤配置。

### 5.9 为什么物化与 KernelType 的结论发生变化

复核从 A5 的 `kernel_details.csv` 逐项读取 `Duration(us)`。本节统一用算术均值，便于把各阶段相加。
第 5.8 节取 12 个轮均值的中位数。两种算法下，物化对两类图的影响方向一致。
post7 仅用于追溯历史判断，当前基线仍是 post8。以下均为最小图中单次调用的设备时间，单位 µs。

#### 同一条路径上更换 KernelType

每行只切换参数归约的 KernelType。箭头左侧为默认，右侧为请求 MIX。表中统计 dw + db，含全部阶段。
MIX 增加调优候选，最终执行模式看 `selected_config.compile_mode`。不同的图可以选出相反的结果。

| 实测条件 | self | cross | 第一阶段或未拆分核的最终模式 |
| --- | ---: | ---: | --- |
| post7 未拆分，内联 | 3123.67 → 788.19 | 3091.82 → 760.77 | 模板 → SIMT |
| post7 内联拆 480 段，跳过线性化 | 236.15 → 85.07 | 235.61 → 86.85 | SIMT → 模板 |
| post7 内联拆 400 段，正常线性化 | 58.21 → 60.49 | 57.20 → 57.89 | 模板 → 模板 |
| post8 未拆分，内联 | 2278.57 → 749.74 | 2226.21 → 804.38 | 模板 → SIMT |
| post8 未拆分，物化 | 916.78 → 279.08 | 966.02 → 277.37 | 模板 → SIMT |
| post8 内联拆 400 段，正常线性化 | 158.94 → 158.95 | 172.05 → 171.75 | 模板 → 模板 |
| post8 物化拆 480 段，正常线性化 † | 44.98 → 46.05 | 43.54 → 171.17 | self 模板 → 模板，cross 模板 → SIMT |

第 5.1 节内联拆 480 段的两组都记录了 `Skip memory access linearization`，不作为正常路径的收益证据。
前后两次正常内联拆分，均未观察到请求 MIX 的稳定增益。post8 的两组部分和核及合并核最终选块逐项相同，
但部分和核的 mask 写法有差异。按轮计算 MIX 减默认的参数耗时差，self 范围为 −0.96 至 +0.96，
cross 为 −1.07 至 +0.30。† 三项全开的 cross 取精度通过的交替复测，首次独立异常见第 5.8 节。

#### 同一轮、默认 KernelType 下加入物化

以下把每个方案的 dx 和全部参数归约相加。正值表示物化后更慢。差值按未舍入原数计算。
内联用 400 段，物化用 480 段，比较的是两个完整方案。每次都包含部分和核与两次合并。

| 试验 | dw + db 内联 → 物化 | dx 增量 | dx + dw + db 内联 → 物化 | 净变化 | 物化更快的轮数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| post7 self | 58.21 → 44.56 | +24.04 | 136.59 → 146.97 | +10.39 | 0 / 12 |
| post7 cross | 57.20 → 44.21 | +28.85 | 130.40 → 146.26 | +15.86 | 0 / 12 |
| post8 self | 158.94 → 44.98 | +24.19 | 233.19 → 143.42 | −89.78 | 12 / 12 |
| post8 cross | 172.05 → 43.54 | +26.61 | 245.06 → 143.15 | −101.90 | 12 / 12 |

post7 每组 48 次，post8 主对照每组 96 次。post8 另一张卡上，dx + dw + db 也都是 12 轮物化更快。
这里 dx 增量仅取 S 与 FX + S 两组逐轮相减。第 5.8 节外推使用所有同布局组的 dx，故数字略有差异。
计入前向、清零及投影梯度后，post7 的 self / cross 最小图分别多耗时 24.89 / 22.12，
post8 则分别节省 71.82 / 92.03。两轮内部的 self、cross 方向均一致。

#### 变化集中在内联部分和核

| 试验 | 内联部分和 | 内联合并 | 物化部分和 | 物化合并 | 内联 `Y3BLOCK_SUB / R2BLOCK_SUB` |
| --- | ---: | ---: | ---: | ---: | --- |
| post7 self | 48.59 | 9.62 | 35.37 | 9.19 | 1 / 16 |
| post7 cross | 47.90 | 9.30 | 34.94 | 9.27 | 1 / 16 |
| post8 self | 149.68 | 9.26 | 35.67 | 9.31 | 4 / 4 |
| post8 cross | 162.82 | 9.23 | 34.19 | 9.35 | 4 / 6 |

两轮的物化归约都在 44 µs 左右，写出 G 都会增加 dx 耗时。内联第一阶段在两轮间相差 101.09 / 114.92 µs。
该核的 `Block Num` 都为 50。self 的 `aiv_mte2_ratio` 从 0.889 到 0.944，cross 从 0.873 到 0.911。
这个计数器反映搬入数据的时间占比，仅凭占比无法区分索引、选块和实际访存行为的影响。

逐行比较同类图默认内联部分和核的 Triton 函数体，除函数名外只有投影读地址一处差异。
post8 多了 `stride * ((r2 + 192*y4) // 384)`，self 的 stride 为 196608，cross 为 98304。
重建后 `r2` 为 0 到 191，`y4` 为 0 或 1，商恒为零。枚举 76800 行验证了这一点。

用 torch 2.10 的 `SizeVarAllocator` 重放 `codegen/ir.py::split_expression`，
并核对两类图的 `REBUILD_IN` 和 `FINAL_INDEX`。在轴重建前，段号 `y0` 的范围为 0 到 399。
post8 的 `_floor_div_terms_do_not_carry` 调用 `bound_sympy`，得到 `(192*y0) % 384` 的上界 383。
真实余数只有 0 和 192。保守上界让 `191 + 383 < 384` 判定失败，保留了复合整除。
post7 在相同输入下得到 `y0 // 2`。该简化在本例成立，跨界时仍需拒绝，不能直接去掉进位检查。

两轮使用了不同物理卡，选块和表达式也同时变化。第 5.10 节在 post8 同一张卡上把这两个因素分开验证。

### 5.10 同一基线上分离索引、选块和物化

保持 post8 和 Triton-Ascend 不变。两类图在同一张 A5 上各用一个进程。
每个进程按平衡顺序交替执行八组，每轮每组八次，预热五轮后统计 12 轮。每组 96 次，合计 1536 次。
逐组核对实际选块，逐次核对执行顺序和核名。所有组均完成 NPU 线性化，均未触发调度回退。
按组对照 eager 的前向输出、dx、投影梯度、dw 和 db，80 项全部通过，最大相对 L2 为 0.003689。
下列时间为单次设备耗时的算术均值，单位 µs。配对差由未舍入的原始样本计算。

#### 固定分块，核对地址表达式的影响

都使用 400 段内联、默认 KernelType。每组只调整第一阶段部分和核，其余核保持不变。
原分块 `(Y3BLOCK_SUB,R2BLOCK_SUB)` 为 self 的 `(4,4)` 和 cross 的 `(4,6)`。
对照分块均为 `(1,16)`。两种分块都在当前模板枚举的候选集合中。

| 组别 | 投影读取中的恒零整除 | 分块 | self 部分和 | cross 部分和 |
| --- | --- | --- | ---: | ---: |
| A | 保留 | 原分块 | 151.31 | 162.30 |
| B | 消去 | 原分块 | 77.88 | 65.12 |
| C | 保留 | 1 / 16 | 407.84 | 417.94 |
| D | 消去 | 1 / 16 | 47.61 | 48.11 |

A → B 只消去 `stride * ((r2 + 192*y4) // 384)`，每轮都快，平均节省 73.43 / 97.18 µs。
C → D 在另一分块下也每轮都快。保留冗余项时，仅换成 1 / 16 会大幅变慢。
消去后换成同一分块又能节省 30.27 / 17.01 µs。**分块的优劣随索引表达式变化。**
两个版本在所有有效位置访问相同地址。设备结果能确认生成表达式影响性能，尚未区分后端指令和搬运策略的代价。

#### 让 codegen 化简后重新调优

在 `_floor_div_terms_do_not_carry` 中仅为本例的静态正整数项增加验证。
对非负整数 `x` 和正整数 `a,d`，余数 `(a*x) % d` 是 `gcd(a,d)` 的倍数。
可用 `min(a*(length-1), d-gcd(a,d))` 作为上界。由此两项分别为 191、192，合计 383 小于 384。
本次只处理已核对的两项系数、轴长与除数，其他输入保留原判断。保留第 5.3 节的静态比较与 mask 广播。
从图重新生成代码，默认模板自动选到 1 / 16，部分和函数体与 D 一致，实测为 47.95 / 48.33 µs。
无需强制选块。下表 G 组使用该路径，H 组在此基础上请求 MIX。E、F 组都把共享梯度写入连续缓冲区。

| 方案 | self / cross 的 dx | self / cross 的 dw + db | self / cross 的三项合计 | self / cross 最小图 |
| --- | ---: | ---: | ---: | ---: |
| A 原内联 400 段 | 66.96 / 75.73 | 160.46 / 171.55 | 227.42 / 247.29 | 541.32 / 386.52 |
| E 物化 480 段 | 93.64 / 104.40 | 45.00 / 43.56 | 138.64 / 147.97 | 465.64 / 294.05 |
| F 物化 400 段 | 93.68 / 104.35 | 43.17 / 42.32 | 136.85 / 146.68 | 463.45 / 291.28 |
| G 修正内联 400 段 | 67.04 / 75.84 | 57.26 / 57.57 | 124.29 / 133.41 | 438.80 / 272.16 |
| H 修正内联加 MIX | 67.07 / 75.64 | 59.31 / 58.90 | 126.37 / 134.54 | 440.86 / 273.07 |

- A → F，同为 400 段，物化使三项合计减少 90.57 / 100.61 µs，12 轮全部更快。
- G → F，同为 400 段，物化让参数归约节省 14.09 / 15.25 µs，dx 却增加 26.64 / 28.52 µs。
  三项合计反而增加 12.56 / 13.27 µs。12 轮分别增加 12.12 至 13.58、12.42 至 14.21 µs。
  完整最小图也分别多耗时 24.66 / 19.12 µs。
- G → E，换回 480 段物化，三项合计仍增加 14.35 / 14.56 µs。段数差异无法解释收益翻转。
- G → H，两阶段的最终编译模式均为 `simd_simt_template`，选块相同，部分和核的 mask 写法不同。
  请求 MIX 后，参数归约在两类图上均为 12 轮全部更慢，平均增加 2.05 / 1.33 µs。

按 MT 原始 trace 的次数，令单次差值为 `Δ = 方案的三项合计 − G 的三项合计`。
每步额外设备任务时间为 `8 × (Δself + Δcross) / 1000` ms。A、E、F、H 分别约为
1.736、0.231、0.207、0.026 ms。只用了本轮同卡差值，未把最小图其余核或理论步间隔计入实测。

## 6. 当前建议

1. 优先适配外归约 split。按实际读取地址保留拆分边界，保留对真实进位的拒绝。
   回归覆盖 `511 ≥ 384` 和 `383 < 384`，核查 `ModularIndexing` 的除数与模数及缺维 mask 广播。
2. 在确认无进位时化简投影地址，保留内联、默认 KernelType 和正常自动调优。
   这两个形状不建议默认物化共享梯度。对其他形状，需单独验证 dw + db 的节省能否覆盖 dx 的额外耗时，
   并计入临时缓冲区占用。本例为 37.5 MiB。
3. 整网验收保留默认、内联 split、修正索引后的内联 split 及 FX 加 split 对照。
   复核实际生成路径、精度、显存和训练步间隔。三项全开的 cross 需保留首次失败证据，
   单独交给下层组件定位，不通过限制 Inductor 选块绕过。
