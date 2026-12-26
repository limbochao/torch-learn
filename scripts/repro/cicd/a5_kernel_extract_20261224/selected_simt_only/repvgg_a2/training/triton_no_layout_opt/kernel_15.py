"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_5',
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
                     'triton_cache_hash': 'ASCT2DNM2RQPX7D6URLEOBXIRE2EAVNROYSIXCVICKPBESXUN4PQ'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/ea/ceanwpz2oaoitw44unzlgnubjzii43ier7bvrimfmsvawjqhjilc.py',
 'wrapper_sha256': '9440baa2cdc632b1f9166573481577b491d939330bc0a0b31d53913e3a9cd0fc',
 'dsl_sha256': 'db08739a1b7509643596d2571be3152fa1682729b7dbe1c290f02e7d975b91f1',
 'original_launch': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_5.run(buf92, '
                    'buf96, buf103, buf87, relu_17, buf74, relu_16, unsqueeze_402, buf90, squeeze_142, '
                    'buf89, primals_274, unsqueeze_414, unsqueeze_426, relu_15, unsqueeze_438, squeeze_139, '
                    'squeeze_136, squeeze_133, primals_269, primals_263, buf93, buf100, buf107, buf108, '
                    'buf95, buf102, buf109, 384, 1568, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf92',
                            'in_out_ptr1': 'buf96',
                            'in_out_ptr2': 'buf103',
                            'in_ptr0': 'buf87',
                            'in_ptr1': 'relu_17',
                            'in_ptr2': 'buf74',
                            'in_ptr3': 'relu_16',
                            'in_ptr4': 'unsqueeze_402',
                            'in_ptr5': 'buf90',
                            'in_ptr6': 'squeeze_142',
                            'in_ptr7': 'buf89',
                            'in_ptr8': 'primals_274',
                            'in_ptr9': 'unsqueeze_414',
                            'in_ptr10': 'unsqueeze_426',
                            'in_ptr11': 'relu_15',
                            'in_ptr12': 'unsqueeze_438',
                            'in_ptr13': 'squeeze_139',
                            'in_ptr14': 'squeeze_136',
                            'in_ptr15': 'squeeze_133',
                            'in_ptr16': 'primals_269',
                            'in_ptr17': 'primals_263',
                            'out_ptr0': 'buf93',
                            'out_ptr2': 'buf100',
                            'out_ptr4': 'buf107',
                            'out_ptr5': 'buf108',
                            'out_ptr6': 'buf95',
                            'out_ptr7': 'buf102',
                            'out_ptr8': 'buf109',
                            'xnumel': '384',
                            'r0_numel': '1568'},
 'original_stores': [{'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf92',
                      'value': 'tmp25',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)},
                     {'parameter': 'out_ptr0',
                      'launch_arg': 'buf93',
                      'value': 'tmp29',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr2',
                      'launch_arg': 'buf100',
                      'value': 'tmp29',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr4',
                      'launch_arg': 'buf107',
                      'value': 'tmp29',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'buf108',
                      'value': 'tmp50',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr6',
                      'launch_arg': 'buf95',
                      'value': 'tmp53',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr7',
                      'launch_arg': 'buf102',
                      'value': 'tmp55',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr8',
                      'launch_arg': 'buf109',
                      'value': 'tmp57',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf96',
                      'value': 'tmp76',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)},
                     {'parameter': 'in_out_ptr2',
                      'launch_arg': 'buf103',
                      'value': 'tmp88',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)}],
 'input_names': ['unsqueeze_402',
                 'buf90',
                 'squeeze_142',
                 'buf89',
                 'primals_274',
                 'unsqueeze_414',
                 'unsqueeze_426',
                 'unsqueeze_438',
                 'buf92',
                 'buf87',
                 'relu_17',
                 'buf74',
                 'relu_16',
                 'buf96',
                 'buf103',
                 'relu_15',
                 'squeeze_139',
                 'squeeze_136',
                 'squeeze_133',
                 'primals_269',
                 'primals_263'],
 'output_names': ['buf92',
                  'buf93',
                  'buf100',
                  'buf107',
                  'buf108',
                  'buf95',
                  'buf102',
                  'buf109',
                  'buf96',
                  'buf103'],
 'mutated_inputs': ['buf92', 'buf96', 'buf103'],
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'in_ptr15': '*fp32', 'in_ptr16': '*fp32', 'in_ptr17': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'out_ptr6': '*fp32', 'out_ptr7': '*fp32', 'out_ptr8': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_5', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 27, 'num_store': 10, 'num_reduction': 6, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_5(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, in_ptr17, out_ptr0, out_ptr2, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    tmp9 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    _tmp29 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp32 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    _tmp36 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp39 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    _tmp43 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp46 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    _tmp50 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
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
        tmp6 = tl.load(in_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp8 = tl.load(in_ptr3 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp31 = tl.load(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp38 = tl.load(in_out_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp45 = tl.load(in_ptr11 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp4 = tl.full([1, 1], 0.0, tl.float32)
        tmp5 = tmp3 <= tmp4
        tmp7 = tl.where(tmp5, tmp4, tmp6)
        tmp10 = tmp8 - tmp9
        tmp12 = tl.full([1, 1], 0.0006377551020408163, tl.float32)
        tmp13 = tmp11 * tmp12
        tmp15 = tmp14 * tmp14
        tmp16 = tmp13 * tmp15
        tmp17 = tmp10 * tmp16
        tmp18 = tmp7 - tmp17
        tmp20 = tmp19 * tmp12
        tmp21 = tmp18 - tmp20
        tmp23 = tmp14 * tmp22
        tmp24 = tmp21 * tmp23
        tmp25 = tmp2 + tmp24
        tmp26 = tmp8 <= tmp4
        tmp27 = tl.where(tmp26, tmp4, tmp25)
        tmp28 = tl.broadcast_to(tmp27, [XBLOCK, R0_BLOCK])
        tmp30 = _tmp29 + tmp28
        _tmp29 = tl.where(r0_mask & xmask, tmp30, _tmp29)
        tmp33 = tmp31 - tmp32
        tmp34 = tmp27 * tmp33
        tmp35 = tl.broadcast_to(tmp34, [XBLOCK, R0_BLOCK])
        tmp37 = _tmp36 + tmp35
        _tmp36 = tl.where(r0_mask & xmask, tmp37, _tmp36)
        tmp40 = tmp38 - tmp39
        tmp41 = tmp27 * tmp40
        tmp42 = tl.broadcast_to(tmp41, [XBLOCK, R0_BLOCK])
        tmp44 = _tmp43 + tmp42
        _tmp43 = tl.where(r0_mask & xmask, tmp44, _tmp43)
        tmp47 = tmp45 - tmp46
        tmp48 = tmp27 * tmp47
        tmp49 = tl.broadcast_to(tmp48, [XBLOCK, R0_BLOCK])
        tmp51 = _tmp50 + tmp49
        _tmp50 = tl.where(r0_mask & xmask, tmp51, _tmp50)
        tl.store(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), tmp25, r0_mask & xmask)
    tmp29 = tl.sum(_tmp29, 1)[:, None]
    tmp36 = tl.sum(_tmp36, 1)[:, None]
    tmp43 = tl.sum(_tmp43, 1)[:, None]
    tmp50 = tl.sum(_tmp50, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp29, xmask)
    tl.store(out_ptr2 + (x0), tmp29, xmask)
    tl.store(out_ptr4 + (x0), tmp29, xmask)
    tl.store(out_ptr5 + (x0), tmp50, xmask)
    tmp52 = tl.load(in_ptr13 + (x0), xmask)
    tmp54 = tl.load(in_ptr14 + (x0), xmask)
    tmp56 = tl.load(in_ptr15 + (x0), xmask)
    tmp53 = tmp36 * tmp52
    tmp55 = tmp43 * tmp54
    tmp57 = tmp50 * tmp56
    tl.store(out_ptr6 + (x0), tmp53, xmask)
    tl.store(out_ptr7 + (x0), tmp55, xmask)
    tl.store(out_ptr8 + (x0), tmp57, xmask)
    tmp67 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
    tmp74 = tl.load(in_ptr16 + (x0), xmask, eviction_policy='evict_last')
    tmp80 = tl.load(in_ptr14 + (x0), xmask, eviction_policy='evict_last')
    tmp86 = tl.load(in_ptr17 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp58 = tl.load(in_ptr3 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp61 = tl.load(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp63 = tl.load(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp77 = tl.load(in_out_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp59 = tl.full([1, 1], 0.0, tl.float32)
        tmp60 = tmp58 <= tmp59
        tmp62 = tl.where(tmp60, tmp59, tmp61)
        tmp64 = tmp63 - tmp32
        tmp65 = tl.full([1, 1], 0.0006377551020408163, tl.float32)
        tmp66 = tmp36 * tmp65
        tmp68 = tmp67 * tmp67
        tmp69 = tmp66 * tmp68
        tmp70 = tmp64 * tmp69
        tmp71 = tmp62 - tmp70
        tmp72 = tmp29 * tmp65
        tmp73 = tmp71 - tmp72
        tmp75 = tmp67 * tmp74
        tmp76 = tmp73 * tmp75
        tmp78 = tmp77 - tmp39
        tmp79 = tmp43 * tmp65
        tmp81 = tmp80 * tmp80
        tmp82 = tmp79 * tmp81
        tmp83 = tmp78 * tmp82
        tmp84 = tmp62 - tmp83
        tmp85 = tmp84 - tmp72
        tmp87 = tmp80 * tmp86
        tmp88 = tmp85 * tmp87
        tl.store(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), tmp76, r0_mask & xmask)
        tl.store(in_out_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), tmp88, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%getitem_146 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=getitem_146]
%getitem_149 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=getitem_149]
%relu_17 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=relu_17]
%add_350 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=add_350]
%relu_16 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=relu_16]
%unsqueeze_402 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_402]
%sum_29 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_29]
%squeeze_142 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_142]
%sum_28 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_28]
%primals_274 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_274]
%add_352 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=add_352]
%convolution_33 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_33]
%unsqueeze_414 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_414]
%convolution_32 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_32]
%unsqueeze_426 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_426]
%relu_15 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=relu_15]
%unsqueeze_438 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_438]
%sum_31 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_31]
%squeeze_139 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_139]
%sum_33 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_33]
%squeeze_136 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_136]
%sum_35 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_35]
%squeeze_133 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_133]
%sum_30 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_30]
%primals_269 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_269]
%sum_32 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_32]
%primals_263 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_263]
%full_default : Tensor "f32[][]npu:0"[num_users=22] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
%le_4 : Tensor "b8[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_17, 0), kwargs = {})
%where_4 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=9] = call_function[target=torch.ops.aten.where.self](args = (%le_4, %full_default, %add_350), kwargs = {})
%add_351 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_146, %getitem_149), kwargs = {})
%sub_113 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_16, %unsqueeze_402), kwargs = {})
%mul_545 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_28, 0.0006377551020408163), kwargs = {})
%unsqueeze_403 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_545, 0), kwargs = {})
%unsqueeze_404 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_403, 2), kwargs = {})
%unsqueeze_405 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_404, 3), kwargs = {})
%mul_546 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_29, 0.0006377551020408163), kwargs = {})
%mul_547 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_142, %squeeze_142), kwargs = {})
%mul_548 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_546, %mul_547), kwargs = {})
%unsqueeze_406 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_548, 0), kwargs = {})
%unsqueeze_407 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_406, 2), kwargs = {})
%unsqueeze_408 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_407, 3), kwargs = {})
%mul_549 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_142, %primals_274), kwargs = {})
%unsqueeze_409 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_549, 0), kwargs = {})
%unsqueeze_410 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_409, 2), kwargs = {})
%unsqueeze_411 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_410, 3), kwargs = {})
%mul_550 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_113, %unsqueeze_408), kwargs = {})
%sub_115 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_4, %mul_550), kwargs = {})
%sub_116 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_115, %unsqueeze_405), kwargs = {})
%mul_551 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_116, %unsqueeze_411), kwargs = {})
%add_352 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_351, %mul_551), kwargs = {})
%le_5 : Tensor "b8[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_16, 0), kwargs = {})
%where_5 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=9] = call_function[target=torch.ops.aten.where.self](args = (%le_5, %full_default, %add_352), kwargs = {})
%sum_30 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_5, [0, 2, 3]), kwargs = {})
%sub_117 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_33, %unsqueeze_414), kwargs = {})
%mul_553 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_5, %sub_117), kwargs = {})
%sum_31 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_553, [0, 2, 3]), kwargs = {})
%mul_554 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_30, 0.0006377551020408163), kwargs = {})
%unsqueeze_415 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_554, 0), kwargs = {})
%unsqueeze_416 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_415, 2), kwargs = {})
%unsqueeze_417 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_416, 3), kwargs = {})
%mul_555 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_31, 0.0006377551020408163), kwargs = {})
%mul_556 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_139, %squeeze_139), kwargs = {})
%mul_557 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_555, %mul_556), kwargs = {})
%unsqueeze_418 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_557, 0), kwargs = {})
%unsqueeze_419 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_418, 2), kwargs = {})
%unsqueeze_420 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_419, 3), kwargs = {})
%mul_558 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_139, %primals_269), kwargs = {})
%unsqueeze_421 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_558, 0), kwargs = {})
%unsqueeze_422 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_421, 2), kwargs = {})
%unsqueeze_423 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_422, 3), kwargs = {})
%mul_559 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_117, %unsqueeze_420), kwargs = {})
%sub_119 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_5, %mul_559), kwargs = {})
%sub_120 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_119, %unsqueeze_417), kwargs = {})
%mul_560 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_120, %unsqueeze_423), kwargs = {})
%mul_561 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_31, %squeeze_139), kwargs = {})
%convolution_backward_10 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_560, %relu_15, %primals_265, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_32 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_5, [0, 2, 3]), kwargs = {})
%sub_121 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_32, %unsqueeze_426), kwargs = {})
%mul_562 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_5, %sub_121), kwargs = {})
%sum_33 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_562, [0, 2, 3]), kwargs = {})
%mul_563 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_32, 0.0006377551020408163), kwargs = {})
%unsqueeze_427 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_563, 0), kwargs = {})
%unsqueeze_428 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_427, 2), kwargs = {})
%unsqueeze_429 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_428, 3), kwargs = {})
%mul_564 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_33, 0.0006377551020408163), kwargs = {})
%mul_565 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_136, %squeeze_136), kwargs = {})
%mul_566 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_564, %mul_565), kwargs = {})
%unsqueeze_430 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_566, 0), kwargs = {})
%unsqueeze_431 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_430, 2), kwargs = {})
%unsqueeze_432 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_431, 3), kwargs = {})
%mul_567 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_136, %primals_263), kwargs = {})
%unsqueeze_433 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_567, 0), kwargs = {})
%unsqueeze_434 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_433, 2), kwargs = {})
%unsqueeze_435 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_434, 3), kwargs = {})
%mul_568 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_121, %unsqueeze_432), kwargs = {})
%sub_123 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_5, %mul_568), kwargs = {})
%sub_124 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_123, %unsqueeze_429), kwargs = {})
%mul_569 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_124, %unsqueeze_435), kwargs = {})
%mul_570 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_33, %squeeze_136), kwargs = {})
%convolution_backward_11 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_569, %relu_15, %primals_259, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_34 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_5, [0, 2, 3]), kwargs = {})
%sub_125 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_15, %unsqueeze_438), kwargs = {})
%mul_571 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_5, %sub_125), kwargs = {})
%sum_35 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_571, [0, 2, 3]), kwargs = {})
%mul_579 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_35, %squeeze_133), kwargs = {})
return %add_352,%sum_30,%sum_31,%sum_32,%sum_33,%sum_34,%sum_35,%mul_561,%mul_570,%mul_579,%buf96,%buf103'''

INPUT_SPECS = [{'name': 'unsqueeze_402',
  'original_parameter': 'in_ptr4',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf90',
  'original_parameter': 'in_ptr5',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_142',
  'original_parameter': 'in_ptr6',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf89',
  'original_parameter': 'in_ptr7',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_274',
  'original_parameter': 'in_ptr8',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_414',
  'original_parameter': 'in_ptr9',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_426',
  'original_parameter': 'in_ptr10',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_438',
  'original_parameter': 'in_ptr12',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf92',
  'original_parameter': 'in_out_ptr0',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf87',
  'original_parameter': 'in_ptr0',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'relu_17',
  'original_parameter': 'in_ptr1',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf74',
  'original_parameter': 'in_ptr2',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'relu_16',
  'original_parameter': 'in_ptr3',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf96',
  'original_parameter': 'in_out_ptr1',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf103',
  'original_parameter': 'in_out_ptr2',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_15',
  'original_parameter': 'in_ptr11',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_139',
  'original_parameter': 'in_ptr13',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_136',
  'original_parameter': 'in_ptr14',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_133',
  'original_parameter': 'in_ptr15',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_269',
  'original_parameter': 'in_ptr16',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_263',
  'original_parameter': 'in_ptr17',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(unsqueeze_402, buf90, squeeze_142, buf89, primals_274, unsqueeze_414, unsqueeze_426, unsqueeze_438, buf92, buf87, relu_17, buf74, relu_16, buf96, buf103, relu_15, squeeze_139, squeeze_136, squeeze_133, primals_269, primals_263):
    tmp9 = unsqueeze_402.reshape(1, 384, 1, 1)
    tmp11 = buf90.reshape(1, 384, 1, 1)
    tmp14 = squeeze_142.reshape(1, 384, 1, 1)
    tmp19 = buf89.reshape(1, 384, 1, 1)
    tmp22 = primals_274.reshape(1, 384, 1, 1)
    tmp32 = unsqueeze_414.reshape(1, 384, 1, 1)
    tmp39 = unsqueeze_426.reshape(1, 384, 1, 1)
    tmp46 = unsqueeze_438.reshape(1, 384, 1, 1)
    tmp0 = buf92
    tmp1 = buf87
    tmp3 = relu_17
    tmp6 = buf74
    tmp8 = relu_16
    tmp31 = buf96
    tmp38 = buf103
    tmp45 = relu_15
    tmp2 = (tmp0 + tmp1)
    tmp4 = 0.0
    tmp5 = (tmp3 <= tmp4)
    tmp7 = torch.where(tmp5, tmp4, tmp6)
    tmp10 = (tmp8 - tmp9)
    tmp12 = 0.0006377551020408163
    tmp13 = (tmp11 * tmp12)
    tmp15 = (tmp14 * tmp14)
    tmp16 = (tmp13 * tmp15)
    tmp17 = (tmp10 * tmp16)
    tmp18 = (tmp7 - tmp17)
    tmp20 = (tmp19 * tmp12)
    tmp21 = (tmp18 - tmp20)
    tmp23 = (tmp14 * tmp22)
    tmp24 = (tmp21 * tmp23)
    tmp25 = (tmp2 + tmp24)
    tmp26 = (tmp8 <= tmp4)
    tmp27 = torch.where(tmp26, tmp4, tmp25)
    tmp28 = tmp27
    _tmp29 = tmp28
    tmp33 = (tmp31 - tmp32)
    tmp34 = (tmp27 * tmp33)
    tmp35 = tmp34
    _tmp36 = tmp35
    tmp40 = (tmp38 - tmp39)
    tmp41 = (tmp27 * tmp40)
    tmp42 = tmp41
    _tmp43 = tmp42
    tmp47 = (tmp45 - tmp46)
    tmp48 = (tmp27 * tmp47)
    tmp49 = tmp48
    _tmp50 = tmp49
    tmp29 = torch.sum(_tmp29, dim=(0, 2, 3), keepdim=True)
    tmp36 = torch.sum(_tmp36, dim=(0, 2, 3), keepdim=True)
    tmp43 = torch.sum(_tmp43, dim=(0, 2, 3), keepdim=True)
    tmp50 = torch.sum(_tmp50, dim=(0, 2, 3), keepdim=True)
    tmp52 = squeeze_139.reshape(1, 384, 1, 1)
    tmp54 = squeeze_136.reshape(1, 384, 1, 1)
    tmp56 = squeeze_133.reshape(1, 384, 1, 1)
    tmp53 = (tmp36 * tmp52)
    tmp55 = (tmp43 * tmp54)
    tmp57 = (tmp50 * tmp56)
    tmp67 = squeeze_139.reshape(1, 384, 1, 1)
    tmp74 = primals_269.reshape(1, 384, 1, 1)
    tmp80 = squeeze_136.reshape(1, 384, 1, 1)
    tmp86 = primals_263.reshape(1, 384, 1, 1)
    tmp58 = relu_16
    tmp61 = tmp25
    tmp63 = buf96
    tmp77 = buf103
    tmp59 = 0.0
    tmp60 = (tmp58 <= tmp59)
    tmp62 = torch.where(tmp60, tmp59, tmp61)
    tmp64 = (tmp63 - tmp32)
    tmp65 = 0.0006377551020408163
    tmp66 = (tmp36 * tmp65)
    tmp68 = (tmp67 * tmp67)
    tmp69 = (tmp66 * tmp68)
    tmp70 = (tmp64 * tmp69)
    tmp71 = (tmp62 - tmp70)
    tmp72 = (tmp29 * tmp65)
    tmp73 = (tmp71 - tmp72)
    tmp75 = (tmp67 * tmp74)
    tmp76 = (tmp73 * tmp75)
    tmp78 = (tmp77 - tmp39)
    tmp79 = (tmp43 * tmp65)
    tmp81 = (tmp80 * tmp80)
    tmp82 = (tmp79 * tmp81)
    tmp83 = (tmp78 * tmp82)
    tmp84 = (tmp62 - tmp83)
    tmp85 = (tmp84 - tmp72)
    tmp87 = (tmp80 * tmp86)
    tmp88 = (tmp85 * tmp87)
    buf92.copy_(tmp25.reshape((8, 384, 14, 14)))
    buf96.copy_(tmp76.reshape((8, 384, 14, 14)))
    buf103.copy_(tmp88.reshape((8, 384, 14, 14)))
    output_0 = buf92
    output_1 = tmp29.reshape(-1).as_strided((384,), (1,))
    output_2 = tmp29.reshape(-1).clone().as_strided((384,), (1,))
    output_3 = tmp29.reshape(-1).clone().as_strided((384,), (1,))
    output_4 = tmp50.reshape(-1).as_strided((384,), (1,))
    output_5 = tmp53.reshape(-1).as_strided((384,), (1,))
    output_6 = tmp55.reshape(-1).as_strided((384,), (1,))
    output_7 = tmp57.reshape(-1).as_strided((384,), (1,))
    output_8 = buf96
    output_9 = buf103
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6, output_7, output_8, output_9,)

def make_inputs(device):
    unsqueeze_402 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    buf90 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    squeeze_142 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    buf89 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_274 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    unsqueeze_414 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_426 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_438 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    buf92 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf87 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_17 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_17.clamp_min_(0.0)
    buf74 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_16 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_16.clamp_min_(0.0)
    buf96 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf103 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_15 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_15.clamp_min_(0.0)
    squeeze_139 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    squeeze_136 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    squeeze_133 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    primals_269 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_263 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    return (unsqueeze_402, buf90, squeeze_142, buf89, primals_274, unsqueeze_414, unsqueeze_426, unsqueeze_438, buf92, buf87, relu_17, buf74, relu_16, buf96, buf103, relu_15, squeeze_139, squeeze_136, squeeze_133, primals_269, primals_263,)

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
