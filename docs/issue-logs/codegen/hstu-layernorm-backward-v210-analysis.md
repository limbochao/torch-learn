---
title: MT HSTU LayerNorm Backward 在 torch_npu v2.10.0 上的性能差距分析与用例整改
---

# MT HSTU LayerNorm Backward 在 torch_npu v2.10.0 上的性能差距分析与用例整改

在 Ascend 950PR（A5，56 核）上基于 `torch 2.10.0`、`torch_npu 2.10.0.post7`、`Triton-Ascend 3.6.0`、`CANN 9.2.0` 对 MT 模型 Inductor 相比 Eager 的性能差距进行正向定位。
本记录聚焦 `torch_npu v2.10.0` 当前真实代码路径，不依赖未合入特性（`feat/npu-num-splits` 等无关分支不纳入合入范围；split-reduction 仅通过独立 Triton 微基准评估收益上限）。
LayerNorm 以外的 MT 热点和新增 Cast/稀疏复现数据另见[独立记录](mt-non-layernorm-hotspots.html)。

## 结论速览

1. **主瓶颈定位**：MT 原始 trace（Step 10–14）中，Inductor 相比 Eager 单步劣化 **+37.038 ms（+34.14%）**。其中 4 组 HSTU LayerNorm 参数梯度核（`ba_1`/`ba_2`/`ba_3`）合计占 **31.096 ms/step**；算上完整 LN backward 后，Inductor（33.033 ms）相对 Eager Q=192 `LayerNormGradV3`（1.180 ms）净增 **+31.854 ms/step**，占整网性能差距的 **86.0%**。
2. **是否需要新增图优化 PASS？不需要**：上游转置视图被内联进归约并非缺图优化 PASS，而是 `torch/_inductor/ir.py` 的既有物化启发式 `StorageBox.should_realize_on_reuse` 仅在 `if is_cpu(self.data):` 分支对多用户重算算子（`exp`/`sigmoid` 等）执行提前物化。在 NPU 侧补齐面向重算多用户 / 归约前转置视图的局部物化条件，即可把 4D 非融合双核（`ba_1` + `ba_2`）坍缩为单个 2D 融合核（`size_hints={'x0': 128, 'r1': 76800}`），消除 4 倍 SiLU 重算、4D `permute([3,0,1,2])` 和轴序翻转；最小化用例上该项单独把参数梯度耗时从 **3092.44 µs 降至 923.19 µs（-70.1%）**，并规避了原生 4D 核在 A5 56 核上的 `grad_layer_norm.bias` 严重精度错算。
3. **第二层瓶颈与 split-reduction 收益上限（仅评估）**：解除上游内联后，2D 融合核 `triton_red_fused_native_layer_norm_backward`（`[76800, 128] -> [128]`）仍需 **923.19 µs**（`Block Num=43`, `aiv_mte2_ratio=0.962`, `aiv_vec_ratio=0.072`），原因在于 `v2.10.0` 外归约仅沿极短的 `x0=128` 切核（`split_axis=[0]`），为凑核数被迫令 `X0BLOCK=3`，每行仅读 6–12 字节且跨 256 字节跳读。独立 Triton 两阶段微基准实测表明：沿 `R=76800` 切分（`S=48~56`, `RBLOCK=64`）可将双输出归约压到 **32.85 µs（raw） / 22.34 µs（materialized）**，大幅优于 Eager `LayerNormGradV3` 的 **89.76 µs**。
4. **小模型复现用例整改**：原 `repro_hstu_gap.py` 默认 monkey-patch `triton_config_npu_index` 强行固定 `X0BLOCK=2, R2BLOCK_SUB=192`，既掩盖了原生 56 核下 `grad_layer_norm.bias` 的精度 bug，又把瓶颈特征扭曲为 Vector-bound，且冷编译耗时过长。整改后拆分为 **最小 LN backward 复现**、**去 monkey-patch 的单块 HSTU 复现** 与 **两阶段外归约微基准** 三套脚本，归档于 `scripts/repro/hstu_layernorm_backward/`。

---

## 1. MT 原始 Trace 性能差距拆解

基于 MT 实采 Profiler（`eager/kernel_details.csv` 与 `inductor/kernel_details.csv`，Step 10–14 平均每步）：

| 指标 / 算子组 | Eager (ms/step) | Inductor (ms/step) | 差值 (ms/step) | 占比 / 备注 |
| --- | ---: | ---: | ---: | --- |
| 整网单步总设备耗时 | 108.482 | 145.521 | +37.038 (+34.14%) | Kernel 调用数 `2202 -> 2074 (-128)` |
| HSTU LN 参数梯度 4 组 `ba_*` | — | 31.096 | — | 见下表，全部 `Block Num=64, mte2=0.986~0.991` |
| HSTU LN 完整反向（含 `dx`） | 1.180（Q=192 `LayerNormGradV3`） | 33.033（含 `1.937` `dx`） | +31.854 | 占整网净劣化 **86.0%** |
| 同源次热核 `red_fused__unsafe_view_clone_sum_transpose_view_0` | — | 3.890 | — | 16 calls/step，`Block Num=64, mte2=0.0, vec=0.993` |

4 组主热点参数梯度核在原始 MT trace 中的硬件计数器：

| Kernel | 耗时 (ms/step) | Block Num | `aiv_mte2_ratio` | `aiv_vec_ratio` |
| --- | ---: | ---: | ---: | ---: |
| `model_1 / ba_1`（`dweight`, self） | 9.349 | 64 | 0.986 | 0.055 |
| `model_1 / ba_2`（`dbias`, self） | 6.168 | 64 | 0.991 | 0.040 |
| `model_0 / ba_2`（`dweight`, cross） | 9.499 | 64 | 0.986 | 0.055 |
| `model_0 / ba_3`（`dbias`, cross） | 6.081 | 64 | 0.991 | 0.040 |

注：原始 MT `fx_graph_runnable.py` 环境中还包含 `NPU_INDUCTOR_SKIP_AUTOTUNE=1` 和 `TORCHINDUCTOR_PERSISTENT_REDUCTIONS=0`；同时 `torch_npu/_inductor/config.py:160-161` 默认关闭 `coalesce_tiling_analysis=False` 和 `mix_order_reduction=False`。

---

## 2. 两层根因分析（基于 `torch_npu v2.10.0`）

### 2.1 第一层：上游 `silu + transpose` 被内联进外归约（无需新增图优化 PASS）

MT HSTU 中 gating 分支 `u` 的计算链为：

~~~python
mlp_out = F.silu(proj_out)  # proj_out: bf16[38400, 1024]
multi_head = mlp_out.view(200, 192, 2, 512).transpose(1, 2).contiguous()
u = multi_head.chunk(4, dim=-1)[-1]  # 逻辑 shape [200, 2, 192, 128]
out = self.layer_norm(attn_out) * u
~~~

在 Inductor IR 构建阶段出现两条关键机制叠加：

1. `torch/_inductor/lowering.py` 中 `clone` 默认延迟物化（保持为指向转置视图的 `Pointwise` loader），因此 `addmm/proj_out -> silu -> view -> permute([0,2,1,3]) -> clone -> split` 整条链直接沿 loader 穿透到下游 `native_layer_norm_backward`。
2. `torch/_inductor/ir.py:10093` 的 `StorageBox.should_realize_on_reuse` 虽然已经实现了“多用户重算节点（含 `exp`/`sigmoid` 等）自动物化”的启发式，但该逻辑被限制在 `if is_cpu(self.data):` 分支下。在 NPU 设备上直接返回 `False`。

于是 `u`（及其中间的 `convert_element_type_2 = (tangents_1 * u).float()`）没有被提前落盘，而是同时被内联进 4 个下游消费者（`dx`、`dweight`、`dbias`、`silu_backward`），带来四重连锁劣化：

- **归约循环无法合并**：在 `dweight` 核中，`tangents_1` 偏移为 `x0 + 128*r1 + 24576*r2 + 49152*r3`，而内联进来的 `proj_out` 偏移为 `384 + x0 + 512*r2 + 1024*r1 + 196608*r3`，两者在 `(r2=2, r1=192)` 上互为转置。`simplify_and_reorder` / `merge_loops` 无法把 `(200, 2, 192)` 压平为单轴 `76800`，被迫生成 4D 循环和 `dual_reduction=True`。
- **`dweight` 与 `dbias` 轴序翻转、融合失效**：因为内联后两个归约对 `r1`/`r2` 的 stride 排序不同，`dweight` 排成 `(x0=128, r3=200, r2=2, r1=192)`，而 `dbias` 排成 `(x0=128, r3=200, r2=192, r1=2)`，调度器因此无法把两者融合，只能拆成两个独立的大归约核，重复扫描全部输入。
- **重型 4D 搬运与 4 倍 SiLU 重算**：内联核内部每步迭代都要执行 `tl.sigmoid`（`mul + sigmoid`）以及 4D `permute([3, 0, 1, 2]).reshape([X0BLOCK_SUB, R3*R2*R1])` + `tl.where`。
- **触发 A5 56 核原生精度 Bug**：原生 4D `dbias` 核在 `Block Num=16` 下实测出现 `grad_layer_norm.bias max_abs=277.46, rel_l2=0.8078`（而坍缩为 2D 融合核后 `rel_l2` 立刻恢复到 `0.00369`）。

因此，解决第一层问题**不需要新增独立图优化 PASS**，而应在 NPU 侧扩展 `should_realize_on_reuse` 风格的局部物化启发式（收敛至多用户含 `sigmoid`/`exp` 重算或被外归约消费的转置视图，避免全局盲目物化增加普通 pointwise 的内存流量）。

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

### 2.2 第二层：2D 外归约的 `split_axis=[0]` 并行度与访存合并冲突（Split-Reduction 收益上限评估）

即便彻底消除上游内联（无论是 `--realize-heavy-reuse` 还是 `--mode contiguous_u`），2D 融合外归约核 `[76800, 128] -> [128]` 在 A5 56 核上依然需要 **923–1281 µs**（`Block Num=43`, `aiv_mte2_ratio=0.962~0.972`, `aiv_vec_ratio=0.057~0.072`），仍慢于 Eager 整算子 `LayerNormGradV3`（`89.76 µs`）一个数量级。

根因非常明确：`v2.10.0` 外归约仅支持沿非归约轴 `x0=128` 切核（`split_axis=[0]`）。为了把 56 个核尽量用满，autotune 被迫将 `X0BLOCK` 切到 `3`（`ceil(128 / 3) = 43` 核），导致每个核每行只连续读 6 字节（BF16）或 12 字节（FP32），然后跨 256 / 512 字节跳读下一行，有效内存带宽利用率极低（`mte2=0.962` 而 `vec=0.072`）。

由于 split-reduction 由其他同学另行开发、当前不考虑合入，这里通过 `two_stage_outer_reduction_bench.py` 在 A5 上实测沿 `R=76800` 切分的两阶段归约收益上限（保持整行 `X=128` 连续读取，Stage 1 输出 `[S, 128]`，Stage 2 合并为 `[128]`）：

| 模式 | `RBLOCK` | `S=14` (µs) | `S=28` (µs) | `S=32` (µs) | `S=48` (µs) | `S=56` (µs) | `S=64` (µs) | 精度 (`dw/db rel_l2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw`（输入 `dy, x, mean, rstd`） | 16 | 149.16 | 76.15 | 66.76 | 46.55 | 40.97 | 67.75 | 0.0 / 0.0 (PASS) |
| `materialized`（输入 `dy, x_hat`） | 16 | 102.68 | 53.69 | 46.84 | 32.72 | 43.65 | 47.25 | 0.0 / 0.0 (PASS) |
| `raw`（输入 `dy, x, mean, rstd`） | 64 | — | 53.08 | — | **32.85** | 33.00 | 48.46 | 0.0 / 0.0 (PASS) |
| `materialized`（输入 `dy, x_hat`） | 64 | — | 34.66 | — | **22.34** | 22.57 | 31.55 | 0.0 / 0.0 (PASS) |

可见：在 `v2.10.0` 当前架构下，仅靠解耦上游转置视图即可拿回 **~70%** 的参数梯度耗时（`3092 µs -> 923 µs`）；后续当 split-reduction 特性落地后，该核还能进一步从 **923 µs 压到 ~22–33 µs**（约 **28–41×** 额外收益），彻底反超 Eager `LayerNormGradV3`（`89.76 µs`）。

---

## 3. 小模型复现用例审计与整改

### 3.1 原 `repro_hstu_gap.py` 的问题

1. **默认 monkey-patch 扭曲瓶颈并掩盖原生精度 Bug**：旧脚本默认 `--ln-config-mode original` 会劫持 `triton_config_npu_index`，强行把 `ba_2` 锁死在 `X0BLOCK=2, R2BLOCK_SUB=192`。这在 A5 上把 `ba_2` 推高到 `3076 µs`（`Block Num=56, mte2=0.168, vec=0.994`），人为把瓶颈从 MTE2 翻转成 Vector，同时掩盖了原生 autotune 下 `grad_layer_norm.bias` 的真实精度错误。
2. **粒度偏粗，迭代慢**：单个完整 HSTU block 含注意力矩阵乘与长反向图，在 `INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1` 下冷编译常超过 8–15 分钟，不利于高频调试 LN backward 自身的 IR / codegen 行为。
3. **缺少关键硬件指标与干净启动器**：未汇总 `Block Num`、`aiv_mte2_ratio`、`aiv_vec_ratio`，且外层脚本硬编码了 `TORCHINDUCTOR_PERSISTENT_REDUCTIONS=0` 与 trace 特化开关。

### 3.2 整改方案（已归档至 `scripts/repro/hstu_layernorm_backward/`）

- `hstu_layernorm_backward_repro.py`：最小化 LN backward 复现（只保留 `proj_out -> silu -> view -> transpose -> contiguous -> chunk -> layer_norm * u`），支持 `--mode fused_silu_u`、`--realize-heavy-reuse`、`--mode contiguous_u` 与 `--split-num 4/2`（覆盖 self 与 cross）。默认不打任何 monkey-patch，输出完整精度表与 `Block Num / mte2 / vec`。
- `hstu_block_inductor_repro.py`：整改后的单块 HSTU（`--kind self` / `--kind cross`）复现。默认走原生 autotune，仅显式传 `--match-trace-config` 才复现原 trace 固定分块。
- `two_stage_outer_reduction_bench.py`：两阶段外归约微基准，专门量化 split-reduction 收益上限。
- `run_npu_perf.sh`：统一封装 `INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1` 与 `LD_PRELOAD=.../libmspti.so`。

---

## 4. A5 实测验证结果汇总

测试环境：Ascend 950PR (`Ascend950PR_9579`, 56 核)，`torch 2.10.0+cpu`，`torch_npu 2.10.0.post7`，`Triton-Ascend 3.6.0`，`CANN 9.2.0`，统一经 `run_npu_perf.sh` 开启 `INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1` + `libmspti.so`。

### 4.1 最小化 LN Backward 复现（`hstu_layernorm_backward_repro.py`）

| 配置 | Eager 总耗时 (µs) | Inductor 总耗时 (µs) | 参数梯度核耗时 (µs) | Block Num | `mte2` / `vec` | `grad_layer_norm.bias` 精度 (`max_abs / rel_l2`) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `fused_silu_u`（原生 `v2.10.0`） | 709.84 | 3466.75 | `1996.27 + 1096.16 = 3092.44`（2 个 4D 核） | 16 / 16 | `0.213/0.789` & `0.157/0.995` | `277.46 / 0.8078`（**原生 Bug**） |
| `fused_silu_u` + `--realize-heavy-reuse` | 721.81 | 1298.38 | `923.19`（1 个 2D 融合核） | 43 | `0.962 / 0.072` | `2.0 / 0.00369`（PASS） |
| `contiguous_u`（无上游转置视图） | 151.70 | 1366.15 | `1281.34`（1 个 2D 融合核） | 43 | `0.972 / 0.057` | `2.0 / 0.00286`（PASS） |

注：上述 `Eager` 中单次 `aclnnLayerNormBackward_LayerNormGradV3_LayerNormGradV3` 耗时为 `89.76 µs`（`Block Num=56, mte2=0.645, vec=0.747`）。`fused_silu_u + --realize-heavy-reuse` 相比 `contiguous_u` 更短（`923.19 µs` vs `1281.34 µs`），因为前者上游已顺带写出 `buf0 = (dy * u).float()`，减少了归约核内的一次 `bf16 -> f32` 读取与乘法。

### 4.2 整改后单块 HSTU 复现（`hstu_block_inductor_repro.py --kind self`）

| 配置 | Eager 总耗时 (ms) | Inductor 总耗时 (ms) | 差值 (ms) | LN 参数梯度核耗时 (µs) | 同源次热核 `red_fused__unsafe_view_..._0` (µs) | 精度状态 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 原生 `v2.10.0` | 1.763 | 5.003 | +3.239 | `1987.88 + 1095.89 = 3083.77`（2 个 4D 核, `blk=16/16`, `vec=0.795/0.995`） | `228.49`（`blk=32, mte2=0.000, vec=0.996`） | **FAIL**（`grad_layer_norm.bias max_abs=79.625, rel_l2=0.6086`） |
| `--realize-heavy-reuse` | 1.763 | 2.871 | +1.108 | `927.13`（1 个 2D 融合核, `blk=43, mte2=0.962, vec=0.072`） | `230.26`（`blk=32, mte2=0.000, vec=0.997`） | 全项 **PASS**（`dweight rel_l2=0.00506`, `dbias rel_l2=0.00327`） |

## 5. 后续建议

1. **近期（`v2.10.0` 可直接落地）**：在 `torch_npu` 侧为 `StorageBox.should_realize_on_reuse` 增加受控 NPU 分支（针对多用户含 `sigmoid`/`exp` 等重算或被外归约消费的转置视图提前物化），可消除 4D 非融合核、4× SiLU 重算以及 56 核原生 `dbias` 精度问题，直接拿回约 70% 的 LN 参数梯度劣化。
2. **并行追踪原生精度 Bug**：基于 `hstu_layernorm_backward_repro.py --mode fused_silu_u` 单独定位 `triton_red_fused_clone_mul_native_layer_norm_b_2` 在 `Block Num=16` 下 `dbias` 算错（`rel_l2=0.8078`）的 BiShengIR / SIMT codegen 根因。
3. **中长期（配合 split-reduction 特性）**：待其他同学的 split-reduction 特性就绪后，使用本目录 `hstu_layernorm_backward_repro.py --mode contiguous_u` 与 `two_stage_outer_reduction_bench.py` 验收 2D 外归约 `[76800, 128] -> [128]` 是否接近 `22–33 µs` 的收益上限。
