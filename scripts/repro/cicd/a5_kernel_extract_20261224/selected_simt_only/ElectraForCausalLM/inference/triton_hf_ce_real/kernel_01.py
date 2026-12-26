"""Standalone ElectraForCausalLM inference selected-SIMT eager kernel.

Original metadata npu_kernel_type is simd_simt_mix; the selected configuration
and compiler metadata both report compile_mode=simt_only. This source preserves
the original DSL and actual final-store eager boundary."""

import argparse
import json
import operator
import os

import torch


ARTIFACT = {'kernel_name': 'triton_per_fused_add_embedding_native_layer_no_0',
 'model': 'ElectraForCausalLM',
 'scenario': 'inference',
 'variant': 'triton_hf_ce_real',
 'category': 'acc_runs',
 'npu_kernel_type': 'simd_simt_mix',
 'selected_compile_mode': 'simt_only',
 'compiler_mode': 'simt_only',
 'selected_config': {'X0BLOCK': 16,
                     'X0BLOCK_SUB': 16,
                     'R1BLOCK_SUB': 128,
                     'compile_mode': 'simt_only',
                     'multibuffer': False,
                     'split_axis': [0],
                     'split_blocks': [16],
                     'num_warps': 8,
                     'num_stages': 2,
                     'configs_hash': '76d8066cbf2194e871aa3133eca2c241681c3c4b76ca1cd4943c91708d737595',
                     'found_by_coordesc': False,
                     'time_taken_ms': 0,
                     'triton_cache_hash': 'IYCOYM4ZFOJ3VFHRINXHQFD247YHVCA3ZZ7WZTURUEYXBJPQBW3Q'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/ElectraForCausalLM_inference_triton_hf_ce_real/inductor/zh/czh4tfjqlhph5kegfehukec2s5pji426ihi32jklth4k3a4nn6cz.py',
 'wrapper_sha256': 'e72fa73d581fc10bdbd3ef0694288dd1146dd2373394ed7aaa7e73d3604a40fe',
 'dsl_sha256': 'f8c436a7f3987e474182ab0b33876313d8586f7e8f2740406391246b25b96f1b',
 'function_body_sha256': 'ef6915f48d3c743d68076115c4214131bec2b5f93ef0bfb8788c4b33a5d2ec15',
 'compiler_source_sha256': '9b1006e2da721fb51c12e6db00a92fa202d6a3a7ae72fcdecce47f71cccf3f65',
 'original_launch': 'triton_per_fused_add_embedding_native_layer_no_0.run(arg1_1, '
                    'arg3_1, arg2_1, arg5_1, arg4_1, arg6_1, arg7_1, arg8_1, buf3, '
                    '512, 128, stream=raw_stream0)',
 'original_stores': ['tl.store(out_ptr1 + (r1 + 128 * x0), tmp29, x0_mask)'],
 'size_hints': {'x0': 512, 'r1': 128},
 'heuristic': 'triton_heuristics.persistent_reduction',
 'persistent_reductions': True,
 'inputs': ['arg1_1',
            'arg3_1',
            'arg2_1',
            'arg5_1',
            'arg4_1',
            'arg6_1',
            'arg7_1',
            'arg8_1'],
 'input_specs': {'arg1_1': {'shape': [1, 512],
                            'stride': [512, 1],
                            'dtype': 'torch.int64'},
                 'arg3_1': {'shape': [30522, 128],
                            'stride': [128, 1],
                            'dtype': 'torch.float32'},
                 'arg2_1': {'shape': [1, 512],
                            'stride': [512, 1],
                            'dtype': 'torch.int64'},
                 'arg5_1': {'shape': [2, 128],
                            'stride': [128, 1],
                            'dtype': 'torch.float32'},
                 'arg4_1': {'shape': [1, 512],
                            'stride': [512, 1],
                            'dtype': 'torch.int64'},
                 'arg6_1': {'shape': [512, 128],
                            'stride': [128, 1],
                            'dtype': 'torch.float32'},
                 'arg7_1': {'shape': [128], 'stride': [1], 'dtype': 'torch.float32'},
                 'arg8_1': {'shape': [128], 'stride': [1], 'dtype': 'torch.float32'}},
 'eager_outputs': ['normalized'],
 'output_buffers': ['buf3'],
 'boundary_notes': ['True inputs follow in_ptr arguments of the original launch; '
                    'output buffers and recomputed embedding-sum placeholders are not '
                    'function inputs.',
                    'Missing native_layer_norm getitem nodes are restored from its '
                    '(output, mean, rstd) tuple. Only values written by this kernel '
                    'are returned.',
                    'Training kernel names contain native_dropout, but the DSL has no '
                    'random operation: the separate NPU dropout call is outside this '
                    'eager boundary.',
                    'Inference DSL stores normalized output only; metadata mean/rstd '
                    'buffers are not returned.',
                    'All sources are accuracy-run small-batch captures, not the '
                    'performance-run batch. This standalone eager compile '
                    're-autotunes; the stored winner config is provenance, not an '
                    'enforced direct launch.'],
 'input_source': 'deterministic_synthetic',
 'provenance': [{'variant': 'triton_hf_ce_real',
                 'kernel_name': 'triton_per_fused_add_embedding_native_layer_no_0',
                 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/ElectraForCausalLM_inference_triton_hf_ce_real/inductor/zh/czh4tfjqlhph5kegfehukec2s5pji426ihi32jklth4k3a4nn6cz.py',
                 'wrapper_sha256': 'e72fa73d581fc10bdbd3ef0694288dd1146dd2373394ed7aaa7e73d3604a40fe',
                 'dsl_sha256': 'f8c436a7f3987e474182ab0b33876313d8586f7e8f2740406391246b25b96f1b',
                 'function_body_sha256': 'ef6915f48d3c743d68076115c4214131bec2b5f93ef0bfb8788c4b33a5d2ec15',
                 'selected_config': {'X0BLOCK': 16,
                                     'X0BLOCK_SUB': 16,
                                     'R1BLOCK_SUB': 128,
                                     'compile_mode': 'simt_only',
                                     'multibuffer': False,
                                     'split_axis': [0],
                                     'split_blocks': [16],
                                     'num_warps': 8,
                                     'num_stages': 2,
                                     'configs_hash': '76d8066cbf2194e871aa3133eca2c241681c3c4b76ca1cd4943c91708d737595',
                                     'found_by_coordesc': False,
                                     'time_taken_ms': 0,
                                     'triton_cache_hash': 'IYCOYM4ZFOJ3VFHRINXHQFD247YHVCA3ZZ7WZTURUEYXBJPQBW3Q'},
                 'compiler_mode': 'simt_only',
                 'compiler_source_sha256': '9b1006e2da721fb51c12e6db00a92fa202d6a3a7ae72fcdecce47f71cccf3f65',
                 'best_config_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/ElectraForCausalLM_inference_triton_hf_ce_real/inductor/a5/005ee9fe6d3f2563e07a9e623d808910f2f0c8ee053380bea811687bcf94d37d.best_config',
                 'compiler_meta_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/ElectraForCausalLM_inference_triton_hf_ce_real/triton/IYCOYM4ZFOJ3VFHRINXHQFD247YHVCA3ZZ7WZTURUEYXBJPQBW3Q/triton_per_fused_add_embedding_native_layer_no_0.json',
                 'original_launch': 'triton_per_fused_add_embedding_native_layer_no_0.run(arg1_1, '
                                    'arg3_1, arg2_1, arg5_1, arg4_1, arg6_1, arg7_1, '
                                    'arg8_1, buf3, 512, 128, stream=raw_stream0)'},
                {'variant': 'triton_hf_combo',
                 'kernel_name': 'triton_per_fused_add_embedding_native_layer_no_0',
                 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/ElectraForCausalLM_inference_triton_hf_combo/inductor/fe/cfekzxnvpqjqpe232ibur3iab6npkguusldlyf77fyxjtqfc5ffr.py',
                 'wrapper_sha256': 'd65febcf2e8938527ec0bb059bb105f1843f7a1178d2ed32888db58ce41ce704',
                 'dsl_sha256': 'f8c436a7f3987e474182ab0b33876313d8586f7e8f2740406391246b25b96f1b',
                 'function_body_sha256': 'ef6915f48d3c743d68076115c4214131bec2b5f93ef0bfb8788c4b33a5d2ec15',
                 'selected_config': {'X0BLOCK': 16,
                                     'X0BLOCK_SUB': 16,
                                     'R1BLOCK_SUB': 128,
                                     'compile_mode': 'simt_only',
                                     'multibuffer': False,
                                     'split_axis': [0],
                                     'split_blocks': [16],
                                     'num_warps': 8,
                                     'num_stages': 2,
                                     'configs_hash': '76d8066cbf2194e871aa3133eca2c241681c3c4b76ca1cd4943c91708d737595',
                                     'found_by_coordesc': False,
                                     'time_taken_ms': 0,
                                     'triton_cache_hash': 'IYCOYM4ZFOJ3VFHRINXHQFD247YHVCA3ZZ7WZTURUEYXBJPQBW3Q'},
                 'compiler_mode': 'simt_only',
                 'compiler_source_sha256': 'e80e7f3cd6ae9484b6410e9fd4cf16915f6a5a3c9bf4a546a6ceba189c6ed48c',
                 'best_config_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/ElectraForCausalLM_inference_triton_hf_combo/inductor/a5/005ee9fe6d3f2563e07a9e623d808910f2f0c8ee053380bea811687bcf94d37d.best_config',
                 'compiler_meta_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/ElectraForCausalLM_inference_triton_hf_combo/triton/IYCOYM4ZFOJ3VFHRINXHQFD247YHVCA3ZZ7WZTURUEYXBJPQBW3Q/triton_per_fused_add_embedding_native_layer_no_0.json',
                 'original_launch': 'triton_per_fused_add_embedding_native_layer_no_0.run(arg1_1, '
                                    'arg3_1, arg2_1, arg5_1, arg4_1, arg6_1, arg7_1, '
                                    'arg8_1, buf3, 512, 128, stream=raw_stream0)'}]}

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

@triton_heuristics.persistent_reduction(
    size_hints={'x0': 512, 'r1': 128},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*i64', 'in_ptr3': '*fp32', 'in_ptr4': '*i64', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_embedding_native_layer_no_0', 'mutated_arg_names': [], 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['x0', 'r1'], 'axis_static_values': (('x0', 512), ('r1', 128)), 'low_dims': {1}, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simd_simt_mix', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': True, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_per_fused_add_embedding_native_layer_no_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr1, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr):
    R1BLOCK_SUB: tl.constexpr = 128
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for loop_x0 in range(loops_x0):
        x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[:,None]
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        r1 = base_r1[None,:]
        r1_mask = True
        tmp0 = tl.load(in_ptr0 + (x0), x0_mask)
        tmp3 = tl.load(in_ptr2 + (x0), x0_mask)
        tmp7 = tl.load(in_ptr4 + (x0), x0_mask)
        tmp26 = tl.load(in_ptr6 + (r1), None)
        tmp28 = tl.load(in_ptr7 + (r1), None)
        tl.device_assert(((0 <= tmp0) & (tmp0 < 30522)) | ~(x0_mask), "index out of bounds: 0 <= tmp0 < 30522")
        tmp2 = tl.load(in_ptr1 + (r1 + 128*tmp0), x0_mask, other=0.0)
        tl.device_assert(((0 <= tmp3) & (tmp3 < 2)) | ~(x0_mask), "index out of bounds: 0 <= tmp3 < 2")
        tmp5 = tl.load(in_ptr3 + (r1 + 128*tmp3), x0_mask, other=0.0)
        tmp6 = tmp2 + tmp5
        tl.device_assert(((0 <= tmp7) & (tmp7 < 512)) | ~(x0_mask), "index out of bounds: 0 <= tmp7 < 512")
        tmp9 = tl.load(in_ptr5 + (r1 + 128*tmp7), x0_mask, other=0.0)
        tmp10 = tmp6 + tmp9
        tmp12 = tl.where(tl.broadcast_to((x0_mask.reshape([X0BLOCK_SUB, 1])), [X0BLOCK_SUB, R1BLOCK_SUB]), tmp10, 0)
        tmp13 = tl.sum(tmp12, 1).reshape(X0BLOCK_SUB, 1)
        tmp14 = tl.full([1, 1], 128.0, tl.float32)
        tmp15 = (tmp13 / tmp14)
        tmp16 = tmp10 - tmp15
        tmp17 = tmp16 * tmp16
        tmp19 = tl.where(tl.broadcast_to((x0_mask.reshape([X0BLOCK_SUB, 1])), [X0BLOCK_SUB, R1BLOCK_SUB]), tmp17, 0)
        tmp20 = tl.sum(tmp19, 1).reshape(X0BLOCK_SUB, 1)
        tmp21 = (tmp20 / tmp14)
        tmp22 = tl.full([1, 1], 1e-12, tl.float32)
        tmp23 = tmp21 + tmp22
        tmp24 = libdevice.rsqrt(tmp23)
        tmp25 = tmp16 * tmp24
        tmp27 = tmp25 * tmp26
        tmp29 = tmp27 + tmp28
        tl.store(out_ptr1 + (r1 + 128*x0), tmp29, x0_mask)
"""

ORIGINAL_GRAPH_FRAGMENT = r"""# Graph fragment:
#   %arg1_1 : Tensor "i64[1, 512][512, 1]npu:0" = PlaceHolder[target=arg1_1]
#   %arg3_1 : Tensor "f32[30522, 128][128, 1]npu:0" = PlaceHolder[target=arg3_1]
#   %arg2_1 : Tensor "i64[1, 512][512, 1]npu:0" = PlaceHolder[target=arg2_1]
#   %arg5_1 : Tensor "f32[2, 128][128, 1]npu:0" = PlaceHolder[target=arg5_1]
#   %arg4_1 : Tensor "i64[1, 512][512, 1]npu:0" = PlaceHolder[target=arg4_1]
#   %arg6_1 : Tensor "f32[512, 128][128, 1]npu:0" = PlaceHolder[target=arg6_1]
#   %buf0 : Tensor "f32[1, 512, 1][512, 1, 512]npu:0" = PlaceHolder[target=buf0]
#   %buf1 : Tensor "f32[1, 512, 1][512, 1, 512]npu:0" = PlaceHolder[target=buf1]
#   %buf2 : Tensor "f32[1, 512, 1][512, 1, 512]npu:0" = PlaceHolder[target=buf2]
#   %arg7_1 : Tensor "f32[128][1]npu:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[128][1]npu:0" = PlaceHolder[target=arg8_1]
#   %embedding : Tensor "f32[1, 512, 128][65536, 128, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg3_1, %arg1_1, 0), kwargs = {})
#   %embedding_1 : Tensor "f32[1, 512, 128][65536, 128, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg5_1, %arg2_1), kwargs = {})
#   %add : Tensor "f32[1, 512, 128][65536, 128, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %embedding_1), kwargs = {})
#   %embedding_2 : Tensor "f32[1, 512, 128][65536, 128, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg6_1, %arg4_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 512, 128][65536, 128, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %embedding_2), kwargs = {})
#   %native_layer_norm : [num_users=1] = call_function[target=torch.ops.aten.native_layer_norm.default](args = (%add_1, [128], %arg7_1, %arg8_1, 1e-12), kwargs = {})
#   return %buf0,%buf1,%buf2,%getitem
"""


def eager_forward(arg1_1, arg3_1, arg2_1, arg5_1, arg4_1, arg6_1, arg7_1, arg8_1):
    embedding = torch.ops.aten.embedding.default(arg3_1, arg1_1, 0)
    embedding_1 = torch.ops.aten.embedding.default(arg5_1, arg2_1)
    add = torch.ops.aten.add.Tensor(embedding, embedding_1)
    embedding_2 = torch.ops.aten.embedding.default(arg6_1, arg4_1)
    add_1 = torch.ops.aten.add.Tensor(add, embedding_2)
    native_layer_norm = torch.ops.aten.native_layer_norm.default(add_1, [128], arg7_1, arg8_1, 1e-12)
    normalized = operator.getitem(native_layer_norm, 0)
    return normalized


def make_inputs(device):
    arg1_1 = _tensor((1, 512), (512, 1), torch.int64, device, fill="indices", upper=30522)
    arg3_1 = _tensor((30522, 128), (128, 1), torch.float32, device)
    arg2_1 = _tensor((1, 512), (512, 1), torch.int64, device, fill="indices", upper=2)
    arg5_1 = _tensor((2, 128), (128, 1), torch.float32, device)
    arg4_1 = _tensor((1, 512), (512, 1), torch.int64, device, fill="indices", upper=512)
    arg6_1 = _tensor((512, 128), (128, 1), torch.float32, device)
    arg7_1 = _tensor((128,), (1,), torch.float32, device)
    arg8_1 = _tensor((128,), (1,), torch.float32, device)
    return (arg1_1, arg3_1, arg2_1, arg5_1, arg4_1, arg6_1, arg7_1, arg8_1,)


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
