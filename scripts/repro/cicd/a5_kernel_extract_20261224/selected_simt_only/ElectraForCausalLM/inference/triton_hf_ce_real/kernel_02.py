"""Standalone ElectraForCausalLM inference selected-SIMT eager kernel.

Original metadata npu_kernel_type is simd_simt_mix; the selected configuration
and compiler metadata both report compile_mode=simt_only. This source preserves
the original DSL and actual final-store eager boundary."""

import argparse
import json
import operator
import os

import torch


ARTIFACT = {'kernel_name': 'triton_red_fused__log_softmax_nll_loss_forward_5',
 'model': 'ElectraForCausalLM',
 'scenario': 'inference',
 'variant': 'triton_hf_ce_real',
 'category': 'acc_runs',
 'npu_kernel_type': 'simd_simt_mix',
 'selected_compile_mode': 'simt_only',
 'compiler_mode': 'simt_only',
 'selected_config': {'X0BLOCK': 16,
                     'X0BLOCK_SUB': 8,
                     'R1BLOCK_SUB': 256,
                     'compile_mode': 'simt_only',
                     'multibuffer': False,
                     'split_axis': [0],
                     'split_blocks': [16],
                     'num_warps': 8,
                     'num_stages': 2,
                     'configs_hash': '77ae1aa35899b379b7514eb28c4471b5621d096c18a06aceefb0e1118959abfb',
                     'found_by_coordesc': False,
                     'time_taken_ms': 0,
                     'triton_cache_hash': 'NUAFYCIJLT6SALAIQCPLSIXU6GDDEOYXJABB33U5IWT5VSGOFH7A'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/ElectraForCausalLM_inference_triton_hf_ce_real/inductor/zh/czh4tfjqlhph5kegfehukec2s5pji426ihi32jklth4k3a4nn6cz.py',
 'wrapper_sha256': 'e72fa73d581fc10bdbd3ef0694288dd1146dd2373394ed7aaa7e73d3604a40fe',
 'dsl_sha256': 'f8b2a7eee8102f5a016c67f4048a8f059140753d00d334a0c223103f505c3370',
 'function_body_sha256': '4d2a8ccf97342d025c102fb60e5faa51f261544d6ce1314e282d6ad90fa9b784',
 'compiler_source_sha256': '28c9c882ff759593698a3bbce4cabcdeb24538ff88b48963f91add71bd2a3b62',
 'original_launch': 'triton_red_fused__log_softmax_nll_loss_forward_5.run(buf304, '
                    'buf300, arg0_1, buf307, 511, 30522, stream=raw_stream0)',
 'original_stores': ['tl.store(in_out_ptr0 + x0, tmp2, x0_mask)',
                     'tl.store(in_out_ptr0 + x0, tmp23, x0_mask)',
                     'tl.store(out_ptr1 + x0, tmp24, x0_mask)'],
 'size_hints': {'x0': 511, 'r1': 30522},
 'heuristic': 'triton_heuristics.reduction',
 'persistent_reductions': False,
 'inputs': ['addmm_74', 'arg0_1'],
 'input_specs': {'addmm_74': {'shape': [512, 30522],
                              'stride': [30522, 1],
                              'dtype': 'torch.float32'},
                 'arg0_1': {'shape': [1, 512],
                            'stride': [512, 1],
                            'dtype': 'torch.int64'}},
 'eager_outputs': ['per_token_loss', 'valid_indicator'],
 'output_buffers': ['buf304', 'buf307'],
 'boundary_notes': ['Actual final stores are per-token losses (float32) and validity '
                    'indicators (int64), not scalar mean loss or a full log_softmax '
                    'matrix. The next kernel performs scalar loss reduction.',
                    'The in_out buffer is overwritten: its transient amax does not '
                    'survive the kernel. Duplicate amax/sum placeholders and '
                    'neighboring scalar sum nodes are excluded.',
                    'Eager preserves the ATen amax/sub/exp/sum/log/gather/where '
                    'decomposition; cross_entropy is not used in the compiled graph.',
                    'Synthetic targets contain valid vocabulary indices and an '
                    'ignore_index=-100 entry every 17 tokens; the original tensor '
                    'shapes and strides are preserved.',
                    'Causal shift is retained: logits rows [0,511) pair with target '
                    'positions [1,512). The original logits pointer retains its '
                    '512-row allocation.',
                    'All sources are accuracy-run small-batch captures, not the '
                    'performance-run batch. This standalone eager compile '
                    're-autotunes; the stored winner config is provenance, not an '
                    'enforced direct launch.'],
 'input_source': 'deterministic_synthetic',
 'provenance': [{'variant': 'triton_hf_ce_real',
                 'kernel_name': 'triton_red_fused__log_softmax_nll_loss_forward_5',
                 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/ElectraForCausalLM_inference_triton_hf_ce_real/inductor/zh/czh4tfjqlhph5kegfehukec2s5pji426ihi32jklth4k3a4nn6cz.py',
                 'wrapper_sha256': 'e72fa73d581fc10bdbd3ef0694288dd1146dd2373394ed7aaa7e73d3604a40fe',
                 'dsl_sha256': 'f8b2a7eee8102f5a016c67f4048a8f059140753d00d334a0c223103f505c3370',
                 'function_body_sha256': '4d2a8ccf97342d025c102fb60e5faa51f261544d6ce1314e282d6ad90fa9b784',
                 'selected_config': {'X0BLOCK': 16,
                                     'X0BLOCK_SUB': 8,
                                     'R1BLOCK_SUB': 256,
                                     'compile_mode': 'simt_only',
                                     'multibuffer': False,
                                     'split_axis': [0],
                                     'split_blocks': [16],
                                     'num_warps': 8,
                                     'num_stages': 2,
                                     'configs_hash': '77ae1aa35899b379b7514eb28c4471b5621d096c18a06aceefb0e1118959abfb',
                                     'found_by_coordesc': False,
                                     'time_taken_ms': 0,
                                     'triton_cache_hash': 'NUAFYCIJLT6SALAIQCPLSIXU6GDDEOYXJABB33U5IWT5VSGOFH7A'},
                 'compiler_mode': 'simt_only',
                 'compiler_source_sha256': '28c9c882ff759593698a3bbce4cabcdeb24538ff88b48963f91add71bd2a3b62',
                 'best_config_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/ElectraForCausalLM_inference_triton_hf_ce_real/inductor/x2/f7e382cbd3fe4e43c15ce4d7244518deed5b31953a8bf002b3df2255ad003503.best_config',
                 'compiler_meta_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/ElectraForCausalLM_inference_triton_hf_ce_real/triton/NUAFYCIJLT6SALAIQCPLSIXU6GDDEOYXJABB33U5IWT5VSGOFH7A/triton_red_fused__log_softmax_nll_loss_forward_5.json',
                 'original_launch': 'triton_red_fused__log_softmax_nll_loss_forward_5.run(buf304, '
                                    'buf300, arg0_1, buf307, 511, 30522, '
                                    'stream=raw_stream0)'}]}

ORIGINAL_DSL = r"""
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

@triton_heuristics.reduction(
    size_hints={'x0': 511, 'r1': 30522},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'out_ptr1': '*i64', 'x0_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__log_softmax_nll_loss_forward_5', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['x0', 'r1'], 'axis_static_values': (('x0', 511), ('r1', 30522)), 'low_dims': {1}, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simd_simt_mix', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': True, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__log_softmax_nll_loss_forward_5(in_out_ptr0, in_ptr0, in_ptr1, out_ptr1, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for loop_x0 in range(loops_x0):
        x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[:,None]
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        _tmp2 = tl.full([X0BLOCK_SUB, R1BLOCK_SUB], float("-inf"), tl.float32)
        for loop_r1 in range(loops_r1):
            r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
            r1_mask = r1 < r1_numel
            tmp0 = tl.load(in_ptr0 + (r1 + 30522*x0), r1_mask & x0_mask, other=0.0)
            tmp1 = tl.reshape(tmp0, [X0BLOCK_SUB, R1BLOCK_SUB])
            tmp3 = triton_helpers.maximum(_tmp2, tmp1)
            _tmp2 = tl.where(tl.reshape((r1_mask & x0_mask), [X0BLOCK_SUB, R1BLOCK_SUB]), tmp3, _tmp2)
        tmp2 = tl.max(_tmp2, 1, propagate_nan=True).reshape(X0BLOCK_SUB, 1)
        tl.store(in_out_ptr0 + (x0 ), tmp2, x0_mask)
        _tmp8 = tl.full([X0BLOCK_SUB, R1BLOCK_SUB], 0, tl.float32)
        for loop_r1 in range(loops_r1):
            r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[None,:]
            r1_mask = r1 < r1_numel
            tmp4 = tl.load(in_ptr0 + (r1 + 30522*x0), r1_mask & x0_mask, other=0.0)
            tmp5 = tmp4 - tmp2
            tmp6 = libdevice.exp(tmp5)
            tmp7 = tl.reshape(tmp6, [X0BLOCK_SUB, R1BLOCK_SUB])
            tmp9 = _tmp8 + tmp7
            _tmp8 = tl.where(tl.reshape((r1_mask & x0_mask), [X0BLOCK_SUB, R1BLOCK_SUB]), tmp9, _tmp8)
        tmp8 = tl.sum(_tmp8, 1).reshape(X0BLOCK_SUB, 1)
        tmp10 = tl.load(in_ptr1 + (1 + x0), x0_mask)
        tmp17 = tl.load(in_out_ptr0 + (x0), x0_mask)
        tmp11 = tl.full([1, 1], -100, tl.int64)
        tmp12 = tmp10 != tmp11
        tmp13 = tl.full([1, 1], 0, tl.int64)
        tmp14 = tl.where(tmp12, tmp10, tmp13)
        tl.device_assert(((0 <= tmp14) & (tmp14 < 30522)) | ~(x0_mask), "index out of bounds: 0 <= tmp14 < 30522")
        tmp16 = tl.load(in_ptr0 + (tmp14 + 30522*x0), x0_mask)
        tmp18 = tmp16 - tmp17
        tmp19 = tl_math.log(tmp8)
        tmp20 = tmp18 - tmp19
        tmp21 = -tmp20
        tmp22 = tl.full([1, 1], 0.0, tl.float32)
        tmp23 = tl.where(tmp12, tmp21, tmp22)
        tmp24 = tmp12.to(tl.int64)
        tl.store(in_out_ptr0 + (x0), tmp23, x0_mask)
        tl.store(out_ptr1 + (x0), tmp24, x0_mask)
"""

ORIGINAL_GRAPH_FRAGMENT = r"""# Graph fragment:
#   %addmm_74 : Tensor "f32[512, 30522][30522, 1]npu:0" = PlaceHolder[target=addmm_74]
#   %amax_12 : Tensor "f32[511, 1][1, 511]npu:0" = PlaceHolder[target=amax_12]
#   %arg0_1 : Tensor "i64[1, 512][512, 1]npu:0" = PlaceHolder[target=arg0_1]
#   %sum_13 : Tensor "f32[511, 1][1, 511]npu:0" = PlaceHolder[target=sum_13]
#   %slice_2 : Tensor "i64[1, 511][512, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg0_1, 1, 1, 9223372036854775807), kwargs = {})
#   %view_271 : Tensor "i64[511][1]npu:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_2, [-1]), kwargs = {})
#   %ne_1 : Tensor "b8[511][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%view_271, -100), kwargs = {})
#   %view_269 : Tensor "f32[1, 512, 30522][15627264, 30522, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_74, [1, 512, 30522]), kwargs = {})
#   %slice_1 : Tensor "f32[1, 511, 30522][15627264, 30522, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_269, 1, 0, -1), kwargs = {})
#   %view_270 : Tensor "f32[511, 30522][30522, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_1, [-1, 30522]), kwargs = {})
#   %amax_12 : Tensor "f32[511, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%view_270, [1], True), kwargs = {})
#   %sub_13 : Tensor "f32[511, 30522][30522, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_270, %amax_12), kwargs = {})
#   %exp_25 : Tensor "f32[511, 30522][30522, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_13,), kwargs = {})
#   %sum_13 : Tensor "f32[511, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%exp_25, [1], True), kwargs = {})
#   %log : Tensor "f32[511, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.log.default](args = (%sum_13,), kwargs = {})
#   %sub_14 : Tensor "f32[511, 30522][30522, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_13, %log), kwargs = {})
#   %ne : Tensor "b8[511][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%view_271, -100), kwargs = {})
#   %full_default_1 : Tensor "i64[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: npu:0, pin_memory: False})
#   %where : Tensor "i64[511][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne, %view_271, %full_default_1), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[511, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where, 1), kwargs = {})
#   %gather : Tensor "f32[511, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%sub_14, 1, %unsqueeze_2), kwargs = {})
#   %squeeze : Tensor "f32[511][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%gather, 1), kwargs = {})
#   %neg : Tensor "f32[511][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%squeeze,), kwargs = {})
#   %full_default_2 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %where_1 : Tensor "f32[511][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne_1, %neg, %full_default_2), kwargs = {})
#   %sum_15 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.default](args = (%where_1,), kwargs = {})
#   %ne_2 : Tensor "b8[511][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%view_271, -100), kwargs = {})
#   %sum_14 : Tensor "i64[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.default](args = (%ne_2,), kwargs = {})
#   return %amax_12,%sum_13,%buf304,%buf307
"""


def eager_forward(addmm_74, arg0_1):
    shifted_labels = torch.ops.aten.slice.Tensor(arg0_1, 1, 1, 9223372036854775807)
    targets = torch.ops.aten.reshape.default(shifted_labels, [-1])
    logits_view = torch.ops.aten.reshape.default(addmm_74, [1, 512, 30522])
    shifted_logits = torch.ops.aten.slice.Tensor(logits_view, 1, 0, -1)
    scores = torch.ops.aten.reshape.default(shifted_logits, [-1, 30522])
    row_max = torch.ops.aten.amax.default(scores, [1], True)
    centered = torch.ops.aten.sub.Tensor(scores, row_max)
    exponentials = torch.ops.aten.exp.default(centered)
    row_sum = torch.ops.aten.sum.dim_IntList(exponentials, [1], True)
    log_sum = torch.ops.aten.log.default(row_sum)
    log_probabilities = torch.ops.aten.sub.Tensor(centered, log_sum)
    valid = torch.ops.aten.ne.Scalar(targets, -100)
    zero_index = torch.ops.aten.full.default([], 0, dtype=torch.int64, layout=torch.strided, device=targets.device, pin_memory=False)
    safe_targets = torch.ops.aten.where.self(valid, targets, zero_index)
    target_column = torch.ops.aten.unsqueeze.default(safe_targets, 1)
    gathered = torch.ops.aten.gather.default(log_probabilities, 1, target_column)
    selected = torch.ops.aten.squeeze.dim(gathered, 1)
    negative = torch.ops.aten.neg.default(selected)
    zero_loss = torch.ops.aten.full.default([], 0.0, dtype=torch.float32, layout=torch.strided, device=scores.device, pin_memory=False)
    losses = torch.ops.aten.where.self(valid, negative, zero_loss)
    valid_count = torch.ops.aten._to_copy.default(valid, dtype=torch.int64)
    return losses, valid_count


def make_inputs(device):
    addmm_74 = _tensor((512, 30522), (30522, 1), torch.float32, device)
    arg0_1 = _tensor((1, 512), (512, 1), torch.int64, device, fill="indices", upper=30522)
    arg0_1.reshape(-1)[::17] = -100
    return addmm_74, arg0_1


def _tensor(shape, stride, dtype, device, fill="normal", upper=None):
    value = torch.empty_strided(tuple(shape), tuple(stride), dtype=dtype, device=device)
    if fill == "zeros":
        return value.zero_()
    if fill == "ones":
        return value.fill_(1)
    if fill == "positive":
        return value.uniform_(0.5, 1.5)
    if fill == "indices":
        if upper is None or upper <= 0:
            raise ValueError("indices need a positive exclusive upper bound")
        source = torch.arange(value.numel(), dtype=torch.int64, device=device)
        return value.copy_(source.remainder(upper).reshape(tuple(shape)))
    if dtype == torch.bool:
        source = torch.arange(value.numel(), dtype=torch.int64, device=device)
        return value.copy_(source.remainder(2).bool().reshape(tuple(shape)))
    if not dtype.is_floating_point:
        raise ValueError("integer inputs need an explicit fill policy")
    return value.normal_(mean=0.0, std=0.25)


def _prepare_device(device_name):
    if str(device_name).split(":", 1)[0] == "npu":
        os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "default")
        import torch_npu

    device = torch.device(device_name)
    if device.type == "npu":
        torch_npu.npu.set_device(device)
    elif device.type == "cuda":
        torch.cuda.set_device(device)
    return device


def _describe_outputs(outputs):
    flattened, _ = torch.utils._pytree.tree_flatten(outputs)
    descriptions = []
    for value in flattened:
        if isinstance(value, torch.Tensor):
            descriptions.append(
                {
                    "shape": list(value.shape),
                    "stride": list(value.stride()),
                    "dtype": str(value.dtype),
                    "device": str(value.device),
                }
            )
        else:
            descriptions.append({"value": value})
    return descriptions


def _assert_input_post_state(actual, expected, atol, rtol):
    actual_values, actual_tree = torch.utils._pytree.tree_flatten(actual)
    expected_values, expected_tree = torch.utils._pytree.tree_flatten(expected)
    if actual_tree != expected_tree:
        raise AssertionError("Input post-state tree structures differ")
    for position, (actual_value, expected_value) in enumerate(zip(actual_values, expected_values)):
        if isinstance(actual_value, torch.Tensor) and actual_value.numel() > 1048576:
            if (actual_value.shape, actual_value.dtype, actual_value.device, actual_value.layout) != (
                expected_value.shape, expected_value.dtype, expected_value.device, expected_value.layout
            ):
                raise AssertionError(f"Input {position} metadata differs after compilation")
            actual_flat = actual_value.reshape(-1)
            expected_flat = expected_value.reshape(-1)
            for start in range(0, actual_value.numel(), 1048576):
                torch.testing.assert_close(
                    actual_flat[start:start + 1048576], expected_flat[start:start + 1048576],
                    atol=atol, rtol=rtol,
                )
        else:
            torch.testing.assert_close(actual_value, expected_value, atol=atol, rtol=rtol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--dump-dsl", type=str)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--disable-persistent-reductions", action="store_true")
    parser.add_argument("--layout-optimization", type=int, choices=(0, 1))
    options = parser.parse_args()
    if options.dump_dsl:
        from pathlib import Path

        Path(options.dump_dsl).write_text(ORIGINAL_DSL, encoding="utf-8")
    if options.describe:
        print(json.dumps(ARTIFACT, ensure_ascii=False, indent=2))
        return
    device = _prepare_device(options.device)
    torch.manual_seed(options.seed)
    eager_inputs = make_inputs(device)
    with torch.no_grad():
        expected = eager_forward(*eager_inputs)
    result = {
        "kernel_name": ARTIFACT["kernel_name"],
        "device": str(device),
        "input_source": "deterministic_synthetic",
        "eager": "pass",
        "inputs": _describe_outputs(eager_inputs),
        "outputs": _describe_outputs(expected),
    }
    if options.compile:
        import torch._inductor.config as inductor_config

        layout_optimization = options.layout_optimization
        if layout_optimization is None:
            layout_optimization = ARTIFACT.get("layout_optimization")
        if layout_optimization is not None:
            inductor_config.layout_optimization = bool(layout_optimization)
        persistent = ARTIFACT.get("persistent_reductions")
        if options.disable_persistent_reductions:
            persistent = False
        if persistent is not None:
            inductor_config.triton.persistent_reductions = persistent
        torch.manual_seed(options.seed)
        compiled_inputs = make_inputs(device)
        compiled_forward = torch.compile(
            eager_forward, backend="inductor", fullgraph=True, dynamic=False
        )
        with torch.no_grad():
            actual = compiled_forward(*compiled_inputs)
        if device.type == "npu":
            torch.npu.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, atol=options.atol, rtol=options.rtol)
        _assert_input_post_state(compiled_inputs, eager_inputs, atol=options.atol, rtol=options.rtol)
        result["compile"] = "pass"
        result["input_post_state"] = "pass"
        result["input_comparison_chunk_numel"] = 1048576
        result["atol"] = options.atol
        result["rtol"] = options.rtol
        result["persistent_reductions"] = persistent
        result["layout_optimization"] = layout_optimization
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
