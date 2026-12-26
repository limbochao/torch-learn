"""Standalone LayoutLMForMaskedLM training selected-SIMT eager kernel.

Original metadata npu_kernel_type is simd_simt_mix; the selected configuration
and compiler metadata both report compile_mode=simt_only. This source preserves
the original DSL and actual final-store eager boundary."""

import argparse
import json
import operator
import os

import torch


ARTIFACT = {'kernel_name': 'triton_per_fused_add_embedding_native_dropout__2',
 'model': 'LayoutLMForMaskedLM',
 'scenario': 'training',
 'variant': 'triton_hf_ce_real',
 'category': 'acc_runs',
 'npu_kernel_type': 'simd_simt_mix',
 'selected_compile_mode': 'simt_only',
 'compiler_mode': 'simt_only',
 'selected_config': {'X0BLOCK': 16,
                     'X0BLOCK_SUB': 2,
                     'R1BLOCK_SUB': 512,
                     'compile_mode': 'simt_only',
                     'multibuffer': False,
                     'split_axis': [0],
                     'split_blocks': [16],
                     'num_warps': 8,
                     'num_stages': 2,
                     'configs_hash': '05197f6678edc676acef901a988b042f155494b37f235ff2aca4852969820500',
                     'found_by_coordesc': False,
                     'time_taken_ms': 0,
                     'triton_cache_hash': 'BFZXKCNSKWG7Y5CRJRRRASOE3FL4UYYZFNGXKQRFGADRMJFOV2IA'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/LayoutLMForMaskedLM_training_triton_hf_ce_real/inductor/xn/cxn4dtuw2e2rjwcfkqjc6ejqtyfolbxkwzv3ieinpsrp37ndprq5.py',
 'wrapper_sha256': 'a8a2f5ba0424c1b50492ae6d67ed7252561b46656d182c804ccb614a352b0958',
 'dsl_sha256': 'fd0b6078d1b49e90fd7ce143eb7c080edb40e43ae906453ed145d5bea7941596',
 'function_body_sha256': '972b6ce2c83d1096606db43bc85cbeb875eded972700d4ed5bbaf658c3f12b80',
 'compiler_source_sha256': '691008789cbe0da70921b1b98279bdc1febaa403a297651104f664965af40cd0',
 'original_launch': 'triton_per_fused_add_embedding_native_dropout__2.run(buf5, buf7, '
                    'buf1, primals_1, primals_2, primals_3, primals_4, primals_5, '
                    'primals_6, primals_7, primals_8, primals_9, primals_10, '
                    'primals_11, buf2, buf3, buf10, buf9, 512, 768, '
                    'stream=raw_stream0)',
 'original_stores': ['tl.store(out_ptr0 + x0, tmp2, x0_mask)',
                     'tl.store(out_ptr1 + x0, tmp5, x0_mask)',
                     'tl.store(in_out_ptr0 + (r1 + 768 * x0), tmp32, r1_mask & '
                     'x0_mask)',
                     'tl.store(in_out_ptr1 + x0, tmp37, x0_mask)',
                     'tl.store(out_ptr3 + (r1 + 768 * x0), tmp51, r1_mask & x0_mask)',
                     'tl.store(out_ptr4 + x0, tmp46, x0_mask)'],
 'size_hints': {'x0': 512, 'r1': 768},
 'heuristic': 'triton_heuristics.persistent_reduction',
 'persistent_reductions': True,
 'inputs': ['full_default_1',
            'primals_1',
            'primals_2',
            'primals_3',
            'primals_4',
            'primals_5',
            'primals_6',
            'primals_7',
            'primals_8',
            'primals_9',
            'primals_10',
            'primals_11'],
 'input_specs': {'full_default_1': {'shape': [1, 512, 4],
                                    'stride': [2048, 4, 1],
                                    'dtype': 'torch.int64'},
                 'primals_1': {'shape': [1, 512],
                               'stride': [512, 1],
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
                 'primals_5': {'shape': [1024, 768],
                               'stride': [768, 1],
                               'dtype': 'torch.float32'},
                 'primals_6': {'shape': [1024, 768],
                               'stride': [768, 1],
                               'dtype': 'torch.float32'},
                 'primals_7': {'shape': [1024, 768],
                               'stride': [768, 1],
                               'dtype': 'torch.float32'},
                 'primals_8': {'shape': [1024, 768],
                               'stride': [768, 1],
                               'dtype': 'torch.float32'},
                 'primals_9': {'shape': [2, 768],
                               'stride': [768, 1],
                               'dtype': 'torch.float32'},
                 'primals_10': {'shape': [768],
                                'stride': [1],
                                'dtype': 'torch.float32'},
                 'primals_11': {'shape': [768],
                                'stride': [1],
                                'dtype': 'torch.float32'}},
 'eager_outputs': ['bbox_height',
                   'bbox_width',
                   'embedding_sum',
                   'mean',
                   'normalized',
                   'rstd'],
 'output_buffers': ['buf2', 'buf3', 'buf5', 'buf7', 'buf10', 'buf9'],
 'boundary_notes': ['full_default_1 is the real bbox pointer buf1 read by the DSL. Its '
                    'zero-producing predecessor is external; the duplicate metadata '
                    'full computation is not included.',
                    'Synthetic bbox coordinates repeat (left, upper, right, lower) '
                    'with right-left=2 and lower-upper=2; all coordinates and '
                    'height/width indices remain in [0,1024). Original accuracy '
                    'capture used zero bbox.',
                    'Metadata embedding_8 references undefined full_default. The DSL '
                    'loads token_type_embeddings from row 0 (in_ptr9+r1), so eager '
                    'uses table row 0 with broadcasting.',
                    'Return exactly bbox height, bbox width, embedding sum, mean, '
                    'normalized output and rstd, matching final stores. Metadata add_3 '
                    'and extra LN scratch buffers are not output values.',
                    'Dropout is an external NPU call and is excluded; missing '
                    'native_layer_norm output getitems are restored.',
                    'All sources are accuracy-run small-batch captures, not the '
                    'performance-run batch. This standalone eager compile '
                    're-autotunes; the stored winner config is provenance, not an '
                    'enforced direct launch.'],
 'input_source': 'deterministic_synthetic',
 'provenance': [{'variant': 'triton_hf_ce_real',
                 'kernel_name': 'triton_per_fused_add_embedding_native_dropout__2',
                 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/LayoutLMForMaskedLM_training_triton_hf_ce_real/inductor/xn/cxn4dtuw2e2rjwcfkqjc6ejqtyfolbxkwzv3ieinpsrp37ndprq5.py',
                 'wrapper_sha256': 'a8a2f5ba0424c1b50492ae6d67ed7252561b46656d182c804ccb614a352b0958',
                 'dsl_sha256': 'fd0b6078d1b49e90fd7ce143eb7c080edb40e43ae906453ed145d5bea7941596',
                 'function_body_sha256': '972b6ce2c83d1096606db43bc85cbeb875eded972700d4ed5bbaf658c3f12b80',
                 'selected_config': {'X0BLOCK': 16,
                                     'X0BLOCK_SUB': 2,
                                     'R1BLOCK_SUB': 512,
                                     'compile_mode': 'simt_only',
                                     'multibuffer': False,
                                     'split_axis': [0],
                                     'split_blocks': [16],
                                     'num_warps': 8,
                                     'num_stages': 2,
                                     'configs_hash': '05197f6678edc676acef901a988b042f155494b37f235ff2aca4852969820500',
                                     'found_by_coordesc': False,
                                     'time_taken_ms': 0,
                                     'triton_cache_hash': 'BFZXKCNSKWG7Y5CRJRRRASOE3FL4UYYZFNGXKQRFGADRMJFOV2IA'},
                 'compiler_mode': 'simt_only',
                 'compiler_source_sha256': '691008789cbe0da70921b1b98279bdc1febaa403a297651104f664965af40cd0',
                 'best_config_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/LayoutLMForMaskedLM_training_triton_hf_ce_real/inductor/wd/9720087da830a6c470625d8fee61cb0f2626c35b57e3e5be094e39fcf00b7fda.best_config',
                 'compiler_meta_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/LayoutLMForMaskedLM_training_triton_hf_ce_real/triton/BFZXKCNSKWG7Y5CRJRRRASOE3FL4UYYZFNGXKQRFGADRMJFOV2IA/triton_per_fused_add_embedding_native_dropout__2.json',
                 'original_launch': 'triton_per_fused_add_embedding_native_dropout__2.run(buf5, '
                                    'buf7, buf1, primals_1, primals_2, primals_3, '
                                    'primals_4, primals_5, primals_6, primals_7, '
                                    'primals_8, primals_9, primals_10, primals_11, '
                                    'buf2, buf3, buf10, buf9, 512, 768, '
                                    'stream=raw_stream0)'},
                {'variant': 'triton_hf_combo',
                 'kernel_name': 'triton_per_fused_add_embedding_native_dropout__1',
                 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/LayoutLMForMaskedLM_training_triton_hf_combo/inductor/cs/ccsasm34xincusha4t2r3te7q6tr5fixcuvqtmwjeabczhrzbkaf.py',
                 'wrapper_sha256': '346c1da877895e5795299f3023eb424907d83eff5057f96b2f4f841f574c5b91',
                 'dsl_sha256': '9b56674d222cb6fffb82c48c9a509a3f8fe3c9dbc99c73f227308c05764611e1',
                 'function_body_sha256': '972b6ce2c83d1096606db43bc85cbeb875eded972700d4ed5bbaf658c3f12b80',
                 'selected_config': {'X0BLOCK': 16,
                                     'X0BLOCK_SUB': 2,
                                     'R1BLOCK_SUB': 512,
                                     'compile_mode': 'simt_only',
                                     'multibuffer': False,
                                     'split_axis': [0],
                                     'split_blocks': [16],
                                     'num_warps': 8,
                                     'num_stages': 2,
                                     'configs_hash': '05197f6678edc676acef901a988b042f155494b37f235ff2aca4852969820500',
                                     'found_by_coordesc': False,
                                     'time_taken_ms': 0,
                                     'triton_cache_hash': 'JUYEL522XGB26DSPGXJSTLGFVXBCR3N7XB64HOFFR4HAMSJ5COAQ'},
                 'compiler_mode': 'simt_only',
                 'compiler_source_sha256': 'abc2778baaa8d87c073aa1d38c8e422f0939fc040ae0ee45df723372ab22144b',
                 'best_config_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/LayoutLMForMaskedLM_training_triton_hf_combo/inductor/yv/8abbd46eaaae1578ef7eae6ecf3c1d4e118511c2689a3882589c4155465ddf59.best_config',
                 'compiler_meta_path': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/LayoutLMForMaskedLM_training_triton_hf_combo/triton/JUYEL522XGB26DSPGXJSTLGFVXBCR3N7XB64HOFFR4HAMSJ5COAQ/triton_per_fused_add_embedding_native_dropout__1.json',
                 'original_launch': 'triton_per_fused_add_embedding_native_dropout__1.run(buf5, '
                                    'buf7, buf1, primals_1, primals_2, primals_3, '
                                    'primals_4, primals_5, primals_6, primals_7, '
                                    'primals_8, primals_9, primals_10, primals_11, '
                                    'buf2, buf3, buf10, buf9, 512, 768, '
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
    size_hints={'x0': 512, 'r1': 768},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'in_ptr3': '*i64', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'out_ptr0': '*i64', 'out_ptr1': '*i64', 'out_ptr3': '*fp32', 'out_ptr4': '*fp32', 'x0_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_embedding_native_dropout__2', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['x0', 'r1'], 'axis_static_values': (('x0', 512), ('r1', 768)), 'low_dims': {1}, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.int64, 'dual_reduction': False, 'npu_kernel_type': 'simd_simt_mix', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': True, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_per_fused_add_embedding_native_dropout__2(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, out_ptr0, out_ptr1, out_ptr3, out_ptr4, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr):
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
        tmp0 = tl.load(in_ptr0 + (3 + 4*x0), x0_mask)
        tmp1 = tl.load(in_ptr0 + (1 + 4*x0), x0_mask)
        tmp3 = tl.load(in_ptr0 + (2 + 4*x0), x0_mask)
        tmp4 = tl.load(in_ptr0 + (4*x0), x0_mask)
        tmp6 = tl.load(in_ptr1 + (x0), x0_mask)
        tmp9 = tl.load(in_ptr3 + (x0), x0_mask)
        tmp31 = tl.load(in_ptr9 + (r1), r1_mask, other=0.0)
        tmp48 = tl.load(in_ptr10 + (r1), r1_mask, other=0.0)
        tmp50 = tl.load(in_ptr11 + (r1), r1_mask, other=0.0)
        tmp2 = tmp0 - tmp1
        tmp5 = tmp3 - tmp4
        tl.device_assert(((0 <= tmp6) & (tmp6 < 30522)) | ~(x0_mask), "index out of bounds: 0 <= tmp6 < 30522")
        tmp8 = tl.load(in_ptr2 + (r1 + 768*tmp6), r1_mask & x0_mask, other=0.0)
        tl.device_assert(((0 <= tmp9) & (tmp9 < 512)) | ~(x0_mask), "index out of bounds: 0 <= tmp9 < 512")
        tmp11 = tl.load(in_ptr4 + (r1 + 768*tmp9), r1_mask & x0_mask, other=0.0)
        tmp12 = tmp8 + tmp11
        tl.device_assert(((0 <= tmp4) & (tmp4 < 1024)) | ~(x0_mask), "index out of bounds: 0 <= tmp4 < 1024")
        tmp14 = tl.load(in_ptr5 + (r1 + 768*tmp4), r1_mask & x0_mask, other=0.0)
        tmp15 = tmp12 + tmp14
        tl.device_assert(((0 <= tmp1) & (tmp1 < 1024)) | ~(x0_mask), "index out of bounds: 0 <= tmp1 < 1024")
        tmp17 = tl.load(in_ptr6 + (r1 + 768*tmp1), r1_mask & x0_mask, other=0.0)
        tmp18 = tmp15 + tmp17
        tl.device_assert(((0 <= tmp3) & (tmp3 < 1024)) | ~(x0_mask), "index out of bounds: 0 <= tmp3 < 1024")
        tmp20 = tl.load(in_ptr5 + (r1 + 768*tmp3), r1_mask & x0_mask, other=0.0)
        tmp21 = tmp18 + tmp20
        tl.device_assert(((0 <= tmp0) & (tmp0 < 1024)) | ~(x0_mask), "index out of bounds: 0 <= tmp0 < 1024")
        tmp23 = tl.load(in_ptr6 + (r1 + 768*tmp0), r1_mask & x0_mask, other=0.0)
        tmp24 = tmp21 + tmp23
        tl.device_assert(((0 <= tmp2) & (tmp2 < 1024)) | ~(x0_mask), "index out of bounds: 0 <= tmp2 < 1024")
        tmp26 = tl.load(in_ptr7 + (r1 + 768*tmp2), r1_mask & x0_mask, other=0.0)
        tmp27 = tmp24 + tmp26
        tl.device_assert(((0 <= tmp5) & (tmp5 < 1024)) | ~(x0_mask), "index out of bounds: 0 <= tmp5 < 1024")
        tmp29 = tl.load(in_ptr8 + (r1 + 768*tmp5), r1_mask & x0_mask, other=0.0)
        tmp30 = tmp27 + tmp29
        tmp32 = tmp30 + tmp31
        tmp34 = tl.where(tl.broadcast_to((x0_mask.reshape([X0BLOCK_SUB, 1]) & r1_mask.reshape([1, R1BLOCK_SUB])), [X0BLOCK_SUB, R1BLOCK_SUB]), tmp32, 0)
        tmp35 = tl.sum(tmp34, 1).reshape(X0BLOCK_SUB, 1)
        tmp36 = tl.full([1, 1], 768.0, tl.float32)
        tmp37 = (tmp35 / tmp36)
        tmp38 = tmp32 - tmp37
        tmp39 = tmp38 * tmp38
        tmp41 = tl.where(tl.broadcast_to((x0_mask.reshape([X0BLOCK_SUB, 1]) & r1_mask.reshape([1, R1BLOCK_SUB])), [X0BLOCK_SUB, R1BLOCK_SUB]), tmp39, 0)
        tmp42 = tl.sum(tmp41, 1).reshape(X0BLOCK_SUB, 1)
        tmp43 = (tmp42 / tmp36)
        tmp44 = tl.full([1, 1], 1e-12, tl.float32)
        tmp45 = tmp43 + tmp44
        tmp46 = libdevice.rsqrt(tmp45)
        tmp47 = tmp38 * tmp46
        tmp49 = tmp47 * tmp48
        tmp51 = tmp49 + tmp50
        tl.store(out_ptr0 + (x0), tmp2, x0_mask)
        tl.store(out_ptr1 + (x0), tmp5, x0_mask)
        tl.store(in_out_ptr0 + (r1 + 768*x0), tmp32, r1_mask & x0_mask)
        tl.store(in_out_ptr1 + (x0), tmp37, x0_mask)
        tl.store(out_ptr3 + (r1 + 768*x0), tmp51, r1_mask & x0_mask)
        tl.store(out_ptr4 + (x0), tmp46, x0_mask)
"""

ORIGINAL_GRAPH_FRAGMENT = r"""# Graph fragment:
#   %full_default_1 : Tensor "i64[1, 512, 4][2048, 4, 1]npu:0" = PlaceHolder[target=full_default_1]
#   %primals_1 : Tensor "i64[1, 512][512, 1]npu:0" = PlaceHolder[target=primals_1]
#   %primals_2 : Tensor "f32[30522, 768][768, 1]npu:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "i64[1, 512][512, 1]npu:0" = PlaceHolder[target=primals_3]
#   %primals_4 : Tensor "f32[512, 768][768, 1]npu:0" = PlaceHolder[target=primals_4]
#   %primals_5 : Tensor "f32[1024, 768][768, 1]npu:0" = PlaceHolder[target=primals_5]
#   %primals_6 : Tensor "f32[1024, 768][768, 1]npu:0" = PlaceHolder[target=primals_6]
#   %add_3 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0" = PlaceHolder[target=add_3]
#   %sub_1 : Tensor "i64[1, 512][512, 1]npu:0" = PlaceHolder[target=sub_1]
#   %primals_7 : Tensor "f32[1024, 768][768, 1]npu:0" = PlaceHolder[target=primals_7]
#   %sub_2 : Tensor "i64[1, 512][512, 1]npu:0" = PlaceHolder[target=sub_2]
#   %primals_8 : Tensor "f32[1024, 768][768, 1]npu:0" = PlaceHolder[target=primals_8]
#   %primals_9 : Tensor "f32[2, 768][768, 1]npu:0" = PlaceHolder[target=primals_9]
#   %add_7 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0" = PlaceHolder[target=add_7]
#   %buf6 : Tensor "f32[1, 512, 1][512, 1, 512]npu:0" = PlaceHolder[target=buf6]
#   %buf7 : Tensor "f32[1, 512, 1][512, 1, 512]npu:0" = PlaceHolder[target=buf7]
#   %buf8 : Tensor "f32[1, 512, 1][512, 1, 512]npu:0" = PlaceHolder[target=buf8]
#   %primals_10 : Tensor "f32[768][1]npu:0" = PlaceHolder[target=primals_10]
#   %primals_11 : Tensor "f32[768][1]npu:0" = PlaceHolder[target=primals_11]
#   %full_default_1 : Tensor "i64[1, 512, 4][2048, 4, 1]npu:0"[num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([1, 512, 4], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: npu:0, pin_memory: False})
#   %embedding : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_2, %primals_1, 0), kwargs = {})
#   %embedding_1 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_4, %primals_3), kwargs = {})
#   %select : Tensor "i64[1, 512][2048, 4]npu:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%full_default_1, 2, 0), kwargs = {})
#   %embedding_2 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_5, %select), kwargs = {})
#   %select_1 : Tensor "i64[1, 512][2048, 4]npu:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%full_default_1, 2, 1), kwargs = {})
#   %embedding_3 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_6, %select_1), kwargs = {})
#   %select_2 : Tensor "i64[1, 512][2048, 4]npu:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%full_default_1, 2, 2), kwargs = {})
#   %embedding_4 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_5, %select_2), kwargs = {})
#   %select_3 : Tensor "i64[1, 512][2048, 4]npu:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%full_default_1, 2, 3), kwargs = {})
#   %embedding_5 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_6, %select_3), kwargs = {})
#   %sub_1 : Tensor "i64[1, 512][512, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%select_3, %select_1), kwargs = {})
#   %embedding_6 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_7, %sub_1), kwargs = {})
#   %sub_2 : Tensor "i64[1, 512][512, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%select_2, %select), kwargs = {})
#   %embedding_7 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_8, %sub_2), kwargs = {})
#   %embedding_8 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_9, %full_default), kwargs = {})
#   %add : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %embedding_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %embedding_2), kwargs = {})
#   %add_2 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1, %embedding_3), kwargs = {})
#   %add_3 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_2, %embedding_4), kwargs = {})
#   %add_4 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_3, %embedding_5), kwargs = {})
#   %add_5 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_4, %embedding_6), kwargs = {})
#   %add_6 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %embedding_7), kwargs = {})
#   %add_7 : Tensor "f32[1, 512, 768][393216, 768, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_6, %embedding_8), kwargs = {})
#   %native_layer_norm : [num_users=3] = call_function[target=torch.ops.aten.native_layer_norm.default](args = (%add_7, [768], %primals_10, %primals_11, 1e-12), kwargs = {})
#   %getitem_2 : Tensor "f32[1, 512, 1][512, 1, 1]npu:0"[num_users=1] = call_function[target=operator.getitem](args = (%native_layer_norm, 2), kwargs = {})
#   %_npu_dropout : [num_users=3] = call_function[target=torch.ops.npu._npu_dropout.default](args = (%getitem, 0.1), kwargs = {})
#   return %sub_1,%sub_2,%add_3,%add_7,%buf6,%buf7,%buf8,%buf10,%getitem_2
"""


def eager_forward(full_default_1, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11):
    embedding = torch.ops.aten.embedding.default(primals_2, primals_1, 0)
    embedding_1 = torch.ops.aten.embedding.default(primals_4, primals_3)
    select = torch.ops.aten.select.int(full_default_1, 2, 0)
    embedding_2 = torch.ops.aten.embedding.default(primals_5, select)
    select_1 = torch.ops.aten.select.int(full_default_1, 2, 1)
    embedding_3 = torch.ops.aten.embedding.default(primals_6, select_1)
    select_2 = torch.ops.aten.select.int(full_default_1, 2, 2)
    embedding_4 = torch.ops.aten.embedding.default(primals_5, select_2)
    select_3 = torch.ops.aten.select.int(full_default_1, 2, 3)
    embedding_5 = torch.ops.aten.embedding.default(primals_6, select_3)
    sub_1 = torch.ops.aten.sub.Tensor(select_3, select_1)
    embedding_6 = torch.ops.aten.embedding.default(primals_7, sub_1)
    sub_2 = torch.ops.aten.sub.Tensor(select_2, select)
    embedding_7 = torch.ops.aten.embedding.default(primals_8, sub_2)
    embedding_8 = torch.ops.aten.select.int(primals_9, 0, 0)
    add = torch.ops.aten.add.Tensor(embedding, embedding_1)
    add_1 = torch.ops.aten.add.Tensor(add, embedding_2)
    add_2 = torch.ops.aten.add.Tensor(add_1, embedding_3)
    add_3 = torch.ops.aten.add.Tensor(add_2, embedding_4)
    add_4 = torch.ops.aten.add.Tensor(add_3, embedding_5)
    add_5 = torch.ops.aten.add.Tensor(add_4, embedding_6)
    add_6 = torch.ops.aten.add.Tensor(add_5, embedding_7)
    add_7 = torch.ops.aten.add.Tensor(add_6, embedding_8)
    native_layer_norm = torch.ops.aten.native_layer_norm.default(add_7, [768], primals_10, primals_11, 1e-12)
    normalized = operator.getitem(native_layer_norm, 0)
    mean = operator.getitem(native_layer_norm, 1)
    rstd = operator.getitem(native_layer_norm, 2)
    return sub_1, sub_2, add_7, mean, normalized, rstd


def make_inputs(device):
    full_default_1 = _tensor((1, 512, 4), (2048, 4, 1), torch.int64, device, fill="indices", upper=256)
    primals_1 = _tensor((1, 512), (512, 1), torch.int64, device, fill="indices", upper=30522)
    primals_2 = _tensor((30522, 768), (768, 1), torch.float32, device)
    primals_3 = _tensor((1, 512), (512, 1), torch.int64, device, fill="indices", upper=512)
    primals_4 = _tensor((512, 768), (768, 1), torch.float32, device)
    primals_5 = _tensor((1024, 768), (768, 1), torch.float32, device)
    primals_6 = _tensor((1024, 768), (768, 1), torch.float32, device)
    primals_7 = _tensor((1024, 768), (768, 1), torch.float32, device)
    primals_8 = _tensor((1024, 768), (768, 1), torch.float32, device)
    primals_9 = _tensor((2, 768), (768, 1), torch.float32, device)
    primals_10 = _tensor((768,), (1,), torch.float32, device)
    primals_11 = _tensor((768,), (1,), torch.float32, device)
    return (full_default_1, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11,)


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
