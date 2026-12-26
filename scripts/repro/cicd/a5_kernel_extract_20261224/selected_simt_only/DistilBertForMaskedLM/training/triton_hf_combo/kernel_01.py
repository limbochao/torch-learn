"""Standalone DistilBertForMaskedLM training selected-SIMT eager kernel.

Original metadata npu_kernel_type is simd_simt_mix; the selected configuration
and compiler metadata both report compile_mode=simt_only. This source preserves
the original DSL and actual final-store eager boundary."""

import argparse
import json
import operator
import os

import torch


ARTIFACT = {'kernel_name': 'triton_per_fused_add_embedding_native_dropout__0',
 'model': 'DistilBertForMaskedLM',
 'scenario': 'training',
 'variant': 'triton_hf_combo',
 'category': 'acc_runs',
 'npu_kernel_type': 'simd_simt_mix',
 'selected_compile_mode': 'simt_only',
 'compiler_mode': 'simt_only',
 'selected_config': {'X0BLOCK': 4,
                     'X0BLOCK_SUB': 4,
                     'R1BLOCK_SUB': 512,
                     'compile_mode': 'simt_only',
                     'multibuffer': False,
                     'split_axis': [0],
                     'split_blocks': [4],
                     'num_warps': 8,
                     'num_stages': 2,
                     'configs_hash': 'd2aff5dbef2742988ba2461fa54355e85452635f7bd01670d3c7f65d511e534b',
                     'found_by_coordesc': False,
                     'time_taken_ms': 0,
                     'triton_cache_hash': 'W7BOFIKMYPJ777HFYHXVRJRP2IYXS5TUCHNU555EJNI2DJKJA6XQ'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/DistilBertForMaskedLM_training_triton_hf_combo/inductor/kg/ckgax47cz3rs5ybez75raafuuq6vq2kq3equizpeyhfg3yr5hpmt.py',
 'wrapper_sha256': 'c697c31b7c193ccda9ae8d6ac003740f8650b422573e756532c1486622aeb083',
 'dsl_sha256': '828f25ef10b186cf5b27f912b5ffc0340588337bf5d446a877496f3e47c447c2',
 'function_body_sha256': '1bb4be3a9da7c82870da20f2e0b8e5dc8eec30fead02f7ee8e15f19f8553baa5',
 'compiler_source_sha256': 'e1a58ff175f44af5627461333113a48ed08228078dee03cefa4f7f0563ed5210',
 'original_launch': 'triton_per_fused_add_embedding_native_dropout__0.run(buf2, '
                    'primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, '
                    'buf0, buf5, buf4, 128, 768, stream=raw_stream0)',
 'original_stores': ['tl.store(out_ptr0 + (r1 + 768 * x0), tmp6, r1_mask & x0_mask)',
                     'tl.store(in_out_ptr0 + x0, tmp11, x0_mask)',
                     'tl.store(out_ptr2 + (r1 + 768 * x0), tmp25, r1_mask & x0_mask)',
                     'tl.store(out_ptr3 + x0, tmp20, x0_mask)'],
 'size_hints': {'x0': 128, 'r1': 768},
 'heuristic': 'triton_heuristics.persistent_reduction',
 'persistent_reductions': True,
 'inputs': ['primals_1',
            'primals_2',
            'primals_3',
            'primals_4',
            'primals_5',
            'primals_6'],
 'input_specs': {'primals_1': {'shape': [1, 128],
                               'stride': [128, 1],
                               'dtype': 'torch.int64'},
                 'primals_2': {'shape': [30522, 768],
                               'stride': [768, 1],
                               'dtype': 'torch.float32'},
                 'primals_3': {'shape': [1, 512],
                               'stride': [512, 1],
                               'dtype': 'torch.int64'},
                 'primals_4': {'shape': [512, 768],
                               'stride': [768, 1],
                               'dtype': 'torch.float32'},
                 'primals_5': {'shape': [768], 'stride': [1], 'dtype': 'torch.float32'},
                 'primals_6': {'shape': [768],
                               'stride': [1],
                               'dtype': 'torch.float32'}},
 'eager_outputs': ['embedding_sum', 'mean', 'normalized', 'rstd'],
 'output_buffers': ['buf0', 'buf2', 'buf5', 'buf4'],
 'boundary_notes': ['True inputs follow in_ptr arguments of the original launch; '
                    'output buffers and recomputed embedding-sum placeholders are not '
                    'function inputs.',
                    'Missing native_layer_norm getitem nodes are restored from its '
                    '(output, mean, rstd) tuple. Only values written by this kernel '
                    'are returned.',
                    'Training kernel names contain native_dropout, but the DSL has no '
                    'random operation: the separate NPU dropout call is outside this '
                    'eager boundary.',
                    'All sources are accuracy-run small-batch captures, not the '
                    'performance-run batch. This standalone eager compile '
                    're-autotunes; the stored winner config is provenance, not an '
                    'enforced direct launch.'],
 'input_source': 'deterministic_synthetic',
 'provenance': [{'variant': 'triton_hf_combo',
                 'kernel_name': 'triton_per_fused_add_embedding_native_dropout__0',
                 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/DistilBertForMaskedLM_training_triton_hf_combo/inductor/kg/ckgax47cz3rs5ybez75raafuuq6vq2kq3equizpeyhfg3yr5hpmt.py',
                 'wrapper_sha256': 'c697c31b7c193ccda9ae8d6ac003740f8650b422573e756532c1486622aeb083',
                 'dsl_sha256': '828f25ef10b186cf5b27f912b5ffc0340588337bf5d446a877496f3e47c447c2',
                 'function_body_sha256': '1bb4be3a9da7c82870da20f2e0b8e5dc8eec30fead02f7ee8e15f19f8553baa5',
                 'selected_config': {'X0BLOCK': 4,
                                     'X0BLOCK_SUB': 4,
                                     'R1BLOCK_SUB': 512,
                                     'compile_mode': 'simt_only',
                                     'multibuffer': False,
                                     'split_axis': [0],
                                     'split_blocks': [4],
                                     'num_warps': 8,
                                     'num_stages': 2,
                                     'configs_hash': 'd2aff5dbef2742988ba2461fa54355e85452635f7bd01670d3c7f65d511e534b',
                                     'found_by_coordesc': False,
                                     'time_taken_ms': 0,
                                     'triton_cache_hash': 'W7BOFIKMYPJ777HFYHXVRJRP2IYXS5TUCHNU555EJNI2DJKJA6XQ'},
                 'compiler_mode': 'simt_only',
                 'compiler_source_sha256': 'e1a58ff175f44af5627461333113a48ed08228078dee03cefa4f7f0563ed5210',
                 'best_config_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/DistilBertForMaskedLM_training_triton_hf_combo/inductor/7y/21680cc28ed285847b9f02933f8b18b7bfbe4b96151d67301947d1504b7b51c7.best_config',
                 'compiler_meta_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/DistilBertForMaskedLM_training_triton_hf_combo/triton/W7BOFIKMYPJ777HFYHXVRJRP2IYXS5TUCHNU555EJNI2DJKJA6XQ/triton_per_fused_add_embedding_native_dropout__0.json',
                 'original_launch': 'triton_per_fused_add_embedding_native_dropout__0.run(buf2, '
                                    'primals_1, primals_2, primals_3, primals_4, '
                                    'primals_5, primals_6, buf0, buf5, buf4, 128, 768, '
                                    'stream=raw_stream0)'},
                {'variant': 'triton_baseline',
                 'kernel_name': 'triton_per_fused_add_embedding_native_dropout__0',
                 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/DistilBertForMaskedLM_training_triton_baseline/inductor/sj/csjfhelb5zd3zwxxwntgbn6kgwrpdohfjfyywipp3fmfyla65fr6.py',
                 'wrapper_sha256': '23ecb2ee058b95df929b3ac90eb618233a9be09c7057cdbe29797f2eab4015e2',
                 'dsl_sha256': '828f25ef10b186cf5b27f912b5ffc0340588337bf5d446a877496f3e47c447c2',
                 'function_body_sha256': '1bb4be3a9da7c82870da20f2e0b8e5dc8eec30fead02f7ee8e15f19f8553baa5',
                 'selected_config': {'X0BLOCK': 4,
                                     'X0BLOCK_SUB': 4,
                                     'R1BLOCK_SUB': 512,
                                     'compile_mode': 'simt_only',
                                     'multibuffer': False,
                                     'split_axis': [0],
                                     'split_blocks': [4],
                                     'num_warps': 8,
                                     'num_stages': 2,
                                     'configs_hash': 'd2aff5dbef2742988ba2461fa54355e85452635f7bd01670d3c7f65d511e534b',
                                     'found_by_coordesc': False,
                                     'time_taken_ms': 0,
                                     'triton_cache_hash': 'W7BOFIKMYPJ777HFYHXVRJRP2IYXS5TUCHNU555EJNI2DJKJA6XQ'},
                 'compiler_mode': 'simt_only',
                 'compiler_source_sha256': '14cc2ddaba63d75a05ec32fb7d1c5f194bacbd35072d1cc5c09320676ae14482',
                 'best_config_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/DistilBertForMaskedLM_training_triton_baseline/inductor/7y/21680cc28ed285847b9f02933f8b18b7bfbe4b96151d67301947d1504b7b51c7.best_config',
                 'compiler_meta_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/DistilBertForMaskedLM_training_triton_baseline/triton/W7BOFIKMYPJ777HFYHXVRJRP2IYXS5TUCHNU555EJNI2DJKJA6XQ/triton_per_fused_add_embedding_native_dropout__0.json',
                 'original_launch': 'triton_per_fused_add_embedding_native_dropout__0.run(buf2, '
                                    'primals_1, primals_2, primals_3, primals_4, '
                                    'primals_5, primals_6, buf0, buf5, buf4, 128, 768, '
                                    'stream=raw_stream0)'},
                {'variant': 'triton_nofma_nodiv',
                 'kernel_name': 'triton_per_fused_add_embedding_native_dropout__0',
                 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/DistilBertForMaskedLM_training_triton_nofma_nodiv/inductor/gm/cgmadumvit66gg2dtwyeclkzjqxtyqsgeui4xd2k7uhquscwll2v.py',
                 'wrapper_sha256': '2900f9ccb38bbfb2cfb94952ad1e4289a410a983d379d12aef36172ecbd81dee',
                 'dsl_sha256': '828f25ef10b186cf5b27f912b5ffc0340588337bf5d446a877496f3e47c447c2',
                 'function_body_sha256': '1bb4be3a9da7c82870da20f2e0b8e5dc8eec30fead02f7ee8e15f19f8553baa5',
                 'selected_config': {'X0BLOCK': 4,
                                     'X0BLOCK_SUB': 4,
                                     'R1BLOCK_SUB': 512,
                                     'compile_mode': 'simt_only',
                                     'multibuffer': False,
                                     'split_axis': [0],
                                     'split_blocks': [4],
                                     'num_warps': 8,
                                     'num_stages': 2,
                                     'configs_hash': 'd2aff5dbef2742988ba2461fa54355e85452635f7bd01670d3c7f65d511e534b',
                                     'found_by_coordesc': False,
                                     'time_taken_ms': 0,
                                     'triton_cache_hash': 'W7BOFIKMYPJ777HFYHXVRJRP2IYXS5TUCHNU555EJNI2DJKJA6XQ'},
                 'compiler_mode': 'simt_only',
                 'compiler_source_sha256': 'c70e494e054aa5587b8eaf2a7aabc18711580b755809ac58d2eaad3c3c9d9767',
                 'best_config_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/DistilBertForMaskedLM_training_triton_nofma_nodiv/inductor/7y/21680cc28ed285847b9f02933f8b18b7bfbe4b96151d67301947d1504b7b51c7.best_config',
                 'compiler_meta_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/DistilBertForMaskedLM_training_triton_nofma_nodiv/triton/W7BOFIKMYPJ777HFYHXVRJRP2IYXS5TUCHNU555EJNI2DJKJA6XQ/triton_per_fused_add_embedding_native_dropout__0.json',
                 'original_launch': 'triton_per_fused_add_embedding_native_dropout__0.run(buf2, '
                                    'primals_1, primals_2, primals_3, primals_4, '
                                    'primals_5, primals_6, buf0, buf5, buf4, 128, 768, '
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

@triton_heuristics.persistent_reduction(
    size_hints={'x0': 128, 'r1': 768},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*i64', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'x0_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_embedding_native_dropout__0', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['x0', 'r1'], 'axis_static_values': (('x0', 128), ('r1', 768)), 'low_dims': {1}, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simd_simt_mix', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': True, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_per_fused_add_embedding_native_dropout__0(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr2, out_ptr3, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr):
    R1BLOCK_SUB: tl.constexpr = 1024
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for loop_x0 in range(loops_x0):
        x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[:,None]
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        r1 = base_r1[None,:]
        r1_mask = r1 < r1_numel
        tmp0 = tl.load(in_ptr0 + (x0), x0_mask)
        tmp3 = tl.load(in_ptr2 + (x0), x0_mask)
        tmp22 = tl.load(in_ptr4 + (r1), r1_mask, other=0.0)
        tmp24 = tl.load(in_ptr5 + (r1), r1_mask, other=0.0)
        tl.device_assert(((0 <= tmp0) & (tmp0 < 30522)) | ~(x0_mask), "index out of bounds: 0 <= tmp0 < 30522")
        tmp2 = tl.load(in_ptr1 + (r1 + 768*tmp0), r1_mask & x0_mask, other=0.0)
        tl.device_assert(((0 <= tmp3) & (tmp3 < 512)) | ~(x0_mask), "index out of bounds: 0 <= tmp3 < 512")
        tmp5 = tl.load(in_ptr3 + (r1 + 768*tmp3), r1_mask & x0_mask, other=0.0)
        tmp6 = tmp2 + tmp5
        tmp8 = tl.where(tl.broadcast_to((x0_mask.reshape([X0BLOCK_SUB, 1]) & r1_mask.reshape([1, R1BLOCK_SUB])), [X0BLOCK_SUB, R1BLOCK_SUB]), tmp6, 0)
        tmp9 = tl.sum(tmp8, 1).reshape(X0BLOCK_SUB, 1)
        tmp10 = tl.full([1, 1], 768.0, tl.float32)
        tmp11 = (tmp9 / tmp10)
        tmp12 = tmp6 - tmp11
        tmp13 = tmp12 * tmp12
        tmp15 = tl.where(tl.broadcast_to((x0_mask.reshape([X0BLOCK_SUB, 1]) & r1_mask.reshape([1, R1BLOCK_SUB])), [X0BLOCK_SUB, R1BLOCK_SUB]), tmp13, 0)
        tmp16 = tl.sum(tmp15, 1).reshape(X0BLOCK_SUB, 1)
        tmp17 = (tmp16 / tmp10)
        tmp18 = tl.full([1, 1], 1e-12, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp12 * tmp20
        tmp23 = tmp21 * tmp22
        tmp25 = tmp23 + tmp24
        tl.store(out_ptr0 + (r1 + 768*x0), tmp6, r1_mask & x0_mask)
        tl.store(in_out_ptr0 + (x0), tmp11, x0_mask)
        tl.store(out_ptr2 + (r1 + 768*x0), tmp25, r1_mask & x0_mask)
        tl.store(out_ptr3 + (x0), tmp20, x0_mask)
"""

ORIGINAL_GRAPH_FRAGMENT = r"""# Graph fragment:
#   %primals_1 : Tensor "i64[1, 128][128, 1]npu:0" = PlaceHolder[target=primals_1]
#   %primals_2 : Tensor "f32[30522, 768][768, 1]npu:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "i64[1, 512][512, 1]npu:0" = PlaceHolder[target=primals_3]
#   %primals_4 : Tensor "f32[512, 768][768, 1]npu:0" = PlaceHolder[target=primals_4]
#   %add : Tensor "f32[1, 128, 768][98304, 768, 1]npu:0" = PlaceHolder[target=add]
#   %buf1 : Tensor "f32[1, 128, 1][128, 1, 128]npu:0" = PlaceHolder[target=buf1]
#   %buf2 : Tensor "f32[1, 128, 1][128, 1, 128]npu:0" = PlaceHolder[target=buf2]
#   %buf3 : Tensor "f32[1, 128, 1][128, 1, 128]npu:0" = PlaceHolder[target=buf3]
#   %primals_5 : Tensor "f32[768][1]npu:0" = PlaceHolder[target=primals_5]
#   %primals_6 : Tensor "f32[768][1]npu:0" = PlaceHolder[target=primals_6]
#   %embedding : Tensor "f32[1, 128, 768][98304, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_2, %primals_1, 0), kwargs = {})
#   %slice_1 : Tensor "i64[1, 128][512, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_3, 1, 0, 128), kwargs = {})
#   %embedding_1 : Tensor "f32[1, 128, 768][98304, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_4, %slice_1), kwargs = {})
#   %add : Tensor "f32[1, 128, 768][98304, 768, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %embedding_1), kwargs = {})
#   %native_layer_norm : [num_users=3] = call_function[target=torch.ops.aten.native_layer_norm.default](args = (%add, [768], %primals_5, %primals_6, 1e-12), kwargs = {})
#   %getitem_2 : Tensor "f32[1, 128, 1][128, 1, 1]npu:0"[num_users=1] = call_function[target=operator.getitem](args = (%native_layer_norm, 2), kwargs = {})
#   %_npu_dropout : [num_users=3] = call_function[target=torch.ops.npu._npu_dropout.default](args = (%getitem, 0.1), kwargs = {})
#   return %add,%buf1,%buf2,%buf3,%buf5,%getitem_2
"""


def eager_forward(primals_1, primals_2, primals_3, primals_4, primals_5, primals_6):
    embedding = torch.ops.aten.embedding.default(primals_2, primals_1, 0)
    slice_1 = torch.ops.aten.slice.Tensor(primals_3, 1, 0, 128)
    embedding_1 = torch.ops.aten.embedding.default(primals_4, slice_1)
    add = torch.ops.aten.add.Tensor(embedding, embedding_1)
    native_layer_norm = torch.ops.aten.native_layer_norm.default(add, [768], primals_5, primals_6, 1e-12)
    normalized = operator.getitem(native_layer_norm, 0)
    mean = operator.getitem(native_layer_norm, 1)
    rstd = operator.getitem(native_layer_norm, 2)
    return add, mean, normalized, rstd


def make_inputs(device):
    primals_1 = _tensor((1, 128), (128, 1), torch.int64, device, fill="indices", upper=30522)
    primals_2 = _tensor((30522, 768), (768, 1), torch.float32, device)
    primals_3 = _tensor((1, 512), (512, 1), torch.int64, device, fill="indices", upper=512)
    primals_4 = _tensor((512, 768), (768, 1), torch.float32, device)
    primals_5 = _tensor((768,), (1,), torch.float32, device)
    primals_6 = _tensor((768,), (1,), torch.float32, device)
    return (primals_1, primals_2, primals_3, primals_4, primals_5, primals_6,)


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
