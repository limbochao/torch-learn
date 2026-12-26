"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_4',
 'model': 'repvgg_a2',
 'scenario': 'training',
 'variant': 'triton_no_layout_opt',
 'layout_optimization': False,
 'capture_category': 'acc_runs',
 'npu_kernel_type': 'simd_simt_mix',
 'selected_config': {'XBLOCK': 8,
                     'compile_mode': 'simt_only',
                     'multibuffer': False,
                     'split_axis': [0],
                     'split_blocks': [16],
                     'R0_BLOCK': 256,
                     'num_warps': 8,
                     'num_stages': 2,
                     'configs_hash': '361da363f5c847b2cc536caad4ed53bfaabd096d8c702edadf8ca2c594633178',
                     'found_by_coordesc': False,
                     'time_taken_ms': 0,
                     'triton_cache_hash': 'HL2GLGYDNJOM23N6CHOZGT6TGBGN3PQDNWYNQFAOCIQQZBJLUH7A'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/ea/ceanwpz2oaoitw44unzlgnubjzii43ier7bvrimfmsvawjqhjilc.py',
 'wrapper_sha256': '9440baa2cdc632b1f9166573481577b491d939330bc0a0b31d53913e3a9cd0fc',
 'dsl_sha256': '84cc781512e2f49edf14bb5085f5afc9c4e01bbb11619c92c32a54f821a963c3',
 'original_launch': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_4.run(buf74, '
                    'buf78, buf85, buf69, buf56, relu_17, unsqueeze_366, buf72, squeeze_151, buf71, '
                    'primals_291, unsqueeze_378, unsqueeze_390, relu_16, unsqueeze_402, squeeze_148, '
                    'squeeze_145, squeeze_142, primals_286, primals_280, buf75, buf82, buf89, buf90, buf77, '
                    'buf84, buf91, 384, 1568, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf74',
                            'in_out_ptr1': 'buf78',
                            'in_out_ptr2': 'buf85',
                            'in_ptr0': 'buf69',
                            'in_ptr1': 'buf56',
                            'in_ptr2': 'relu_17',
                            'in_ptr3': 'unsqueeze_366',
                            'in_ptr4': 'buf72',
                            'in_ptr5': 'squeeze_151',
                            'in_ptr6': 'buf71',
                            'in_ptr7': 'primals_291',
                            'in_ptr8': 'unsqueeze_378',
                            'in_ptr9': 'unsqueeze_390',
                            'in_ptr10': 'relu_16',
                            'in_ptr11': 'unsqueeze_402',
                            'in_ptr12': 'squeeze_148',
                            'in_ptr13': 'squeeze_145',
                            'in_ptr14': 'squeeze_142',
                            'in_ptr15': 'primals_286',
                            'in_ptr16': 'primals_280',
                            'out_ptr0': 'buf75',
                            'out_ptr2': 'buf82',
                            'out_ptr4': 'buf89',
                            'out_ptr5': 'buf90',
                            'out_ptr6': 'buf77',
                            'out_ptr7': 'buf84',
                            'out_ptr8': 'buf91',
                            'xnumel': '384',
                            'r0_numel': '1568'},
 'original_stores': [{'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf74',
                      'value': 'tmp21',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)},
                     {'parameter': 'out_ptr0',
                      'launch_arg': 'buf75',
                      'value': 'tmp26',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr2',
                      'launch_arg': 'buf82',
                      'value': 'tmp26',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr4',
                      'launch_arg': 'buf89',
                      'value': 'tmp26',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'buf90',
                      'value': 'tmp47',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr6',
                      'launch_arg': 'buf77',
                      'value': 'tmp50',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr7',
                      'launch_arg': 'buf84',
                      'value': 'tmp52',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr8',
                      'launch_arg': 'buf91',
                      'value': 'tmp54',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf78',
                      'value': 'tmp73',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)},
                     {'parameter': 'in_out_ptr2',
                      'launch_arg': 'buf85',
                      'value': 'tmp85',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)}],
 'input_names': ['unsqueeze_366',
                 'buf72',
                 'squeeze_151',
                 'buf71',
                 'primals_291',
                 'unsqueeze_378',
                 'unsqueeze_390',
                 'unsqueeze_402',
                 'buf74',
                 'buf69',
                 'buf56',
                 'relu_17',
                 'buf78',
                 'buf85',
                 'relu_16',
                 'squeeze_148',
                 'squeeze_145',
                 'squeeze_142',
                 'primals_286',
                 'primals_280'],
 'output_names': ['buf74', 'buf75', 'buf82', 'buf89', 'buf90', 'buf77', 'buf84', 'buf91', 'buf78', 'buf85'],
 'mutated_inputs': ['buf74', 'buf78', 'buf85'],
 'shape': (8, 384, 14, 14),
 'xnumel': 384,
 'r0_numel': 1568,
 'input_source': 'deterministic_synthetic',
 'boundary_notes': ['Selected best_config compile_mode is simt_only; npu_kernel_type metadata is '
                    'simd_simt_mix, not strict simt_only.',
                    'Capture is the accuracy-run batch, not the performance-run batch.',
                    'ATen subgraph is lifted from exact DSL load/store dependencies; computed placeholders '
                    'and adjacent-kernel nodes from the fragment are not repeated as inputs.',
                    'NCHW spatial addresses map to original tensor dimensions; masked tile loops become '
                    'whole-axis sums over (0,2,3). Reduction tree is not promised bit-identical.',
                    'Arithmetic order, scalar constants, mean/variance decomposition, threshold masks and '
                    'actual final stored outputs are retained.',
                    'Scratch stores subsequently read by the kernel are computed values; input aliases and '
                    'in-place buffer updates are restored before returning.',
                    'Distinct output buffers for identical stored values use clone; channel storage is '
                    'viewed with original allocation shape/stride.',
                    'torch.compile regenerates code and need not select the original winner or reproduce its '
                    'fusion boundary.']}

ORIGINAL_DSL = r'''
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
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 512, 'r0_': 2048},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'in_ptr15': '*fp32', 'in_ptr16': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'out_ptr6': '*fp32', 'out_ptr7': '*fp32', 'out_ptr8': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_4', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 26, 'num_store': 10, 'num_reduction': 6, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_4(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, out_ptr0, out_ptr2, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 384
    r0_numel = 1568
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    _tmp26 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp29 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    _tmp33 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp36 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    _tmp40 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp43 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    _tmp47 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp0 = tl.load(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp3 = tl.load(in_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.load(in_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp28 = tl.load(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp35 = tl.load(in_out_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp42 = tl.load(in_ptr10 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp6 = tmp4 - tmp5
        tmp8 = tl.full([1, 1], 0.0006377551020408163, tl.float32)
        tmp9 = tmp7 * tmp8
        tmp11 = tmp10 * tmp10
        tmp12 = tmp9 * tmp11
        tmp13 = tmp6 * tmp12
        tmp14 = tmp3 - tmp13
        tmp16 = tmp15 * tmp8
        tmp17 = tmp14 - tmp16
        tmp19 = tmp10 * tmp18
        tmp20 = tmp17 * tmp19
        tmp21 = tmp2 + tmp20
        tmp22 = tl.full([1, 1], 0.0, tl.float32)
        tmp23 = tmp4 <= tmp22
        tmp24 = tl.where(tmp23, tmp22, tmp21)
        tmp25 = tl.broadcast_to(tmp24, [XBLOCK, R0_BLOCK])
        tmp27 = _tmp26 + tmp25
        _tmp26 = tl.where(r0_mask & xmask, tmp27, _tmp26)
        tmp30 = tmp28 - tmp29
        tmp31 = tmp24 * tmp30
        tmp32 = tl.broadcast_to(tmp31, [XBLOCK, R0_BLOCK])
        tmp34 = _tmp33 + tmp32
        _tmp33 = tl.where(r0_mask & xmask, tmp34, _tmp33)
        tmp37 = tmp35 - tmp36
        tmp38 = tmp24 * tmp37
        tmp39 = tl.broadcast_to(tmp38, [XBLOCK, R0_BLOCK])
        tmp41 = _tmp40 + tmp39
        _tmp40 = tl.where(r0_mask & xmask, tmp41, _tmp40)
        tmp44 = tmp42 - tmp43
        tmp45 = tmp24 * tmp44
        tmp46 = tl.broadcast_to(tmp45, [XBLOCK, R0_BLOCK])
        tmp48 = _tmp47 + tmp46
        _tmp47 = tl.where(r0_mask & xmask, tmp48, _tmp47)
        tl.store(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), tmp21, r0_mask & xmask)
    tmp26 = tl.sum(_tmp26, 1)[:, None]
    tmp33 = tl.sum(_tmp33, 1)[:, None]
    tmp40 = tl.sum(_tmp40, 1)[:, None]
    tmp47 = tl.sum(_tmp47, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp26, xmask)
    tl.store(out_ptr2 + (x0), tmp26, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr5 + (x0), tmp47, xmask)
    tmp49 = tl.load(in_ptr12 + (x0), xmask)
    tmp51 = tl.load(in_ptr13 + (x0), xmask)
    tmp53 = tl.load(in_ptr14 + (x0), xmask)
    tmp50 = tmp33 * tmp49
    tmp52 = tmp40 * tmp51
    tmp54 = tmp47 * tmp53
    tl.store(out_ptr6 + (x0), tmp50, xmask)
    tl.store(out_ptr7 + (x0), tmp52, xmask)
    tl.store(out_ptr8 + (x0), tmp54, xmask)
    tmp64 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    tmp71 = tl.load(in_ptr15 + (x0), xmask, eviction_policy='evict_last')
    tmp77 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
    tmp83 = tl.load(in_ptr16 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp55 = tl.load(in_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp58 = tl.load(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp60 = tl.load(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp74 = tl.load(in_out_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp56 = tl.full([1, 1], 0.0, tl.float32)
        tmp57 = tmp55 <= tmp56
        tmp59 = tl.where(tmp57, tmp56, tmp58)
        tmp61 = tmp60 - tmp29
        tmp62 = tl.full([1, 1], 0.0006377551020408163, tl.float32)
        tmp63 = tmp33 * tmp62
        tmp65 = tmp64 * tmp64
        tmp66 = tmp63 * tmp65
        tmp67 = tmp61 * tmp66
        tmp68 = tmp59 - tmp67
        tmp69 = tmp26 * tmp62
        tmp70 = tmp68 - tmp69
        tmp72 = tmp64 * tmp71
        tmp73 = tmp70 * tmp72
        tmp75 = tmp74 - tmp36
        tmp76 = tmp40 * tmp62
        tmp78 = tmp77 * tmp77
        tmp79 = tmp76 * tmp78
        tmp80 = tmp75 * tmp79
        tmp81 = tmp59 - tmp80
        tmp82 = tmp81 - tmp69
        tmp84 = tmp77 * tmp83
        tmp85 = tmp82 * tmp84
        tl.store(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), tmp73, r0_mask & xmask)
        tl.store(in_out_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), tmp85, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%getitem_140 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=getitem_140]
%getitem_143 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=getitem_143]
%where_3 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=where_3]
%relu_17 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=relu_17]
%unsqueeze_366 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_366]
%sum_23 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_23]
%squeeze_151 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_151]
%sum_22 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_22]
%primals_291 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_291]
%add_350 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=add_350]
%convolution_35 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_35]
%unsqueeze_378 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_378]
%convolution_34 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_34]
%unsqueeze_390 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_390]
%relu_16 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=relu_16]
%unsqueeze_402 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_402]
%sum_25 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_25]
%squeeze_148 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_148]
%sum_27 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_27]
%squeeze_145 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_145]
%sum_29 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_29]
%squeeze_142 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_142]
%sum_24 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_24]
%primals_286 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_286]
%sum_26 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_26]
%primals_280 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_280]
%full_default : Tensor "f32[][]npu:0"[num_users=22] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
%add_349 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_140, %getitem_143), kwargs = {})
%sub_101 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_17, %unsqueeze_366), kwargs = {})
%mul_518 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_22, 0.0006377551020408163), kwargs = {})
%unsqueeze_367 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_518, 0), kwargs = {})
%unsqueeze_368 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_367, 2), kwargs = {})
%unsqueeze_369 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_368, 3), kwargs = {})
%mul_519 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_23, 0.0006377551020408163), kwargs = {})
%mul_520 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_151, %squeeze_151), kwargs = {})
%mul_521 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_519, %mul_520), kwargs = {})
%unsqueeze_370 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_521, 0), kwargs = {})
%unsqueeze_371 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_370, 2), kwargs = {})
%unsqueeze_372 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_371, 3), kwargs = {})
%mul_522 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_151, %primals_291), kwargs = {})
%unsqueeze_373 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_522, 0), kwargs = {})
%unsqueeze_374 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_373, 2), kwargs = {})
%unsqueeze_375 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_374, 3), kwargs = {})
%mul_523 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_101, %unsqueeze_372), kwargs = {})
%sub_103 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_3, %mul_523), kwargs = {})
%sub_104 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_103, %unsqueeze_369), kwargs = {})
%mul_524 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_104, %unsqueeze_375), kwargs = {})
%add_350 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_349, %mul_524), kwargs = {})
%le_4 : Tensor "b8[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_17, 0), kwargs = {})
%where_4 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=9] = call_function[target=torch.ops.aten.where.self](args = (%le_4, %full_default, %add_350), kwargs = {})
%sum_24 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_4, [0, 2, 3]), kwargs = {})
%sub_105 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_35, %unsqueeze_378), kwargs = {})
%mul_526 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_4, %sub_105), kwargs = {})
%sum_25 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_526, [0, 2, 3]), kwargs = {})
%mul_527 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_24, 0.0006377551020408163), kwargs = {})
%unsqueeze_379 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_527, 0), kwargs = {})
%unsqueeze_380 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_379, 2), kwargs = {})
%unsqueeze_381 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_380, 3), kwargs = {})
%mul_528 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_25, 0.0006377551020408163), kwargs = {})
%mul_529 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_148, %squeeze_148), kwargs = {})
%mul_530 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_528, %mul_529), kwargs = {})
%unsqueeze_382 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_530, 0), kwargs = {})
%unsqueeze_383 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_382, 2), kwargs = {})
%unsqueeze_384 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_383, 3), kwargs = {})
%mul_531 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_148, %primals_286), kwargs = {})
%unsqueeze_385 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_531, 0), kwargs = {})
%unsqueeze_386 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_385, 2), kwargs = {})
%unsqueeze_387 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_386, 3), kwargs = {})
%mul_532 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_105, %unsqueeze_384), kwargs = {})
%sub_107 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_4, %mul_532), kwargs = {})
%sub_108 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_107, %unsqueeze_381), kwargs = {})
%mul_533 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_108, %unsqueeze_387), kwargs = {})
%mul_534 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_25, %squeeze_148), kwargs = {})
%convolution_backward_8 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_533, %relu_16, %primals_282, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_26 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_4, [0, 2, 3]), kwargs = {})
%sub_109 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_34, %unsqueeze_390), kwargs = {})
%mul_535 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_4, %sub_109), kwargs = {})
%sum_27 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_535, [0, 2, 3]), kwargs = {})
%mul_536 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_26, 0.0006377551020408163), kwargs = {})
%unsqueeze_391 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_536, 0), kwargs = {})
%unsqueeze_392 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_391, 2), kwargs = {})
%unsqueeze_393 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_392, 3), kwargs = {})
%mul_537 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_27, 0.0006377551020408163), kwargs = {})
%mul_538 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_145, %squeeze_145), kwargs = {})
%mul_539 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_537, %mul_538), kwargs = {})
%unsqueeze_394 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_539, 0), kwargs = {})
%unsqueeze_395 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_394, 2), kwargs = {})
%unsqueeze_396 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_395, 3), kwargs = {})
%mul_540 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_145, %primals_280), kwargs = {})
%unsqueeze_397 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_540, 0), kwargs = {})
%unsqueeze_398 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_397, 2), kwargs = {})
%unsqueeze_399 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_398, 3), kwargs = {})
%mul_541 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_109, %unsqueeze_396), kwargs = {})
%sub_111 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_4, %mul_541), kwargs = {})
%sub_112 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_111, %unsqueeze_393), kwargs = {})
%mul_542 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_112, %unsqueeze_399), kwargs = {})
%mul_543 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_27, %squeeze_145), kwargs = {})
%convolution_backward_9 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_542, %relu_16, %primals_276, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_28 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_4, [0, 2, 3]), kwargs = {})
%sub_113 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_16, %unsqueeze_402), kwargs = {})
%mul_544 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_4, %sub_113), kwargs = {})
%sum_29 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_544, [0, 2, 3]), kwargs = {})
%mul_552 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_29, %squeeze_142), kwargs = {})
return %add_350,%sum_24,%sum_25,%sum_26,%sum_27,%sum_28,%sum_29,%mul_534,%mul_543,%mul_552,%buf78,%buf85'''

INPUT_SPECS = [{'name': 'unsqueeze_366',
  'original_parameter': 'in_ptr3',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf72',
  'original_parameter': 'in_ptr4',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_151',
  'original_parameter': 'in_ptr5',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf71',
  'original_parameter': 'in_ptr6',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_291',
  'original_parameter': 'in_ptr7',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_378',
  'original_parameter': 'in_ptr8',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_390',
  'original_parameter': 'in_ptr9',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_402',
  'original_parameter': 'in_ptr11',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf74',
  'original_parameter': 'in_out_ptr0',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf69',
  'original_parameter': 'in_ptr0',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf56',
  'original_parameter': 'in_ptr1',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_17',
  'original_parameter': 'in_ptr2',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf78',
  'original_parameter': 'in_out_ptr1',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf85',
  'original_parameter': 'in_out_ptr2',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_16',
  'original_parameter': 'in_ptr10',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_148',
  'original_parameter': 'in_ptr12',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_145',
  'original_parameter': 'in_ptr13',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_142',
  'original_parameter': 'in_ptr14',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_286',
  'original_parameter': 'in_ptr15',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_280',
  'original_parameter': 'in_ptr16',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(unsqueeze_366, buf72, squeeze_151, buf71, primals_291, unsqueeze_378, unsqueeze_390, unsqueeze_402, buf74, buf69, buf56, relu_17, buf78, buf85, relu_16, squeeze_148, squeeze_145, squeeze_142, primals_286, primals_280):
    tmp5 = unsqueeze_366.reshape(1, 384, 1, 1)
    tmp7 = buf72.reshape(1, 384, 1, 1)
    tmp10 = squeeze_151.reshape(1, 384, 1, 1)
    tmp15 = buf71.reshape(1, 384, 1, 1)
    tmp18 = primals_291.reshape(1, 384, 1, 1)
    tmp29 = unsqueeze_378.reshape(1, 384, 1, 1)
    tmp36 = unsqueeze_390.reshape(1, 384, 1, 1)
    tmp43 = unsqueeze_402.reshape(1, 384, 1, 1)
    tmp0 = buf74
    tmp1 = buf69
    tmp3 = buf56
    tmp4 = relu_17
    tmp28 = buf78
    tmp35 = buf85
    tmp42 = relu_16
    tmp2 = (tmp0 + tmp1)
    tmp6 = (tmp4 - tmp5)
    tmp8 = 0.0006377551020408163
    tmp9 = (tmp7 * tmp8)
    tmp11 = (tmp10 * tmp10)
    tmp12 = (tmp9 * tmp11)
    tmp13 = (tmp6 * tmp12)
    tmp14 = (tmp3 - tmp13)
    tmp16 = (tmp15 * tmp8)
    tmp17 = (tmp14 - tmp16)
    tmp19 = (tmp10 * tmp18)
    tmp20 = (tmp17 * tmp19)
    tmp21 = (tmp2 + tmp20)
    tmp22 = 0.0
    tmp23 = (tmp4 <= tmp22)
    tmp24 = torch.where(tmp23, tmp22, tmp21)
    tmp25 = tmp24
    _tmp26 = tmp25
    tmp30 = (tmp28 - tmp29)
    tmp31 = (tmp24 * tmp30)
    tmp32 = tmp31
    _tmp33 = tmp32
    tmp37 = (tmp35 - tmp36)
    tmp38 = (tmp24 * tmp37)
    tmp39 = tmp38
    _tmp40 = tmp39
    tmp44 = (tmp42 - tmp43)
    tmp45 = (tmp24 * tmp44)
    tmp46 = tmp45
    _tmp47 = tmp46
    tmp26 = torch.sum(_tmp26, dim=(0, 2, 3), keepdim=True)
    tmp33 = torch.sum(_tmp33, dim=(0, 2, 3), keepdim=True)
    tmp40 = torch.sum(_tmp40, dim=(0, 2, 3), keepdim=True)
    tmp47 = torch.sum(_tmp47, dim=(0, 2, 3), keepdim=True)
    tmp49 = squeeze_148.reshape(1, 384, 1, 1)
    tmp51 = squeeze_145.reshape(1, 384, 1, 1)
    tmp53 = squeeze_142.reshape(1, 384, 1, 1)
    tmp50 = (tmp33 * tmp49)
    tmp52 = (tmp40 * tmp51)
    tmp54 = (tmp47 * tmp53)
    tmp64 = squeeze_148.reshape(1, 384, 1, 1)
    tmp71 = primals_286.reshape(1, 384, 1, 1)
    tmp77 = squeeze_145.reshape(1, 384, 1, 1)
    tmp83 = primals_280.reshape(1, 384, 1, 1)
    tmp55 = relu_17
    tmp58 = tmp21
    tmp60 = buf78
    tmp74 = buf85
    tmp56 = 0.0
    tmp57 = (tmp55 <= tmp56)
    tmp59 = torch.where(tmp57, tmp56, tmp58)
    tmp61 = (tmp60 - tmp29)
    tmp62 = 0.0006377551020408163
    tmp63 = (tmp33 * tmp62)
    tmp65 = (tmp64 * tmp64)
    tmp66 = (tmp63 * tmp65)
    tmp67 = (tmp61 * tmp66)
    tmp68 = (tmp59 - tmp67)
    tmp69 = (tmp26 * tmp62)
    tmp70 = (tmp68 - tmp69)
    tmp72 = (tmp64 * tmp71)
    tmp73 = (tmp70 * tmp72)
    tmp75 = (tmp74 - tmp36)
    tmp76 = (tmp40 * tmp62)
    tmp78 = (tmp77 * tmp77)
    tmp79 = (tmp76 * tmp78)
    tmp80 = (tmp75 * tmp79)
    tmp81 = (tmp59 - tmp80)
    tmp82 = (tmp81 - tmp69)
    tmp84 = (tmp77 * tmp83)
    tmp85 = (tmp82 * tmp84)
    buf74.copy_(tmp21.reshape((8, 384, 14, 14)))
    buf78.copy_(tmp73.reshape((8, 384, 14, 14)))
    buf85.copy_(tmp85.reshape((8, 384, 14, 14)))
    output_0 = buf74
    output_1 = tmp26.reshape(-1).as_strided((384,), (1,))
    output_2 = tmp26.reshape(-1).clone().as_strided((384,), (1,))
    output_3 = tmp26.reshape(-1).clone().as_strided((384,), (1,))
    output_4 = tmp47.reshape(-1).as_strided((384,), (1,))
    output_5 = tmp50.reshape(-1).as_strided((384,), (1,))
    output_6 = tmp52.reshape(-1).as_strided((384,), (1,))
    output_7 = tmp54.reshape(-1).as_strided((384,), (1,))
    output_8 = buf78
    output_9 = buf85
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6, output_7, output_8, output_9,)

def make_inputs(device):
    unsqueeze_366 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    buf72 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    squeeze_151 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    buf71 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_291 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    unsqueeze_378 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_390 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_402 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    buf74 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf69 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf56 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_17 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_17.clamp_min_(0.0)
    buf78 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf85 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_16 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_16.clamp_min_(0.0)
    squeeze_148 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    squeeze_145 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    squeeze_142 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    primals_286 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_280 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    return (unsqueeze_366, buf72, squeeze_151, buf71, primals_291, unsqueeze_378, unsqueeze_390, unsqueeze_402, buf74, buf69, buf56, relu_17, buf78, buf85, relu_16, squeeze_148, squeeze_145, squeeze_142, primals_286, primals_280,)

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
