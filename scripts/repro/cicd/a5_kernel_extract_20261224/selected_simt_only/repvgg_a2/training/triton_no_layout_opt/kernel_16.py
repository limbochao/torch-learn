"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_6',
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
                     'triton_cache_hash': 'JS7A2ZQVORXW3WY2GP2XDCYDOETFGVJ36P2BVOW56JK7DLLAQBOQ'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/ea/ceanwpz2oaoitw44unzlgnubjzii43ier7bvrimfmsvawjqhjilc.py',
 'wrapper_sha256': '9440baa2cdc632b1f9166573481577b491d939330bc0a0b31d53913e3a9cd0fc',
 'dsl_sha256': 'ad9ad51125d9d3b306607d06849b808b0309273321bd31d6072d0b30cf05efe7',
 'original_launch': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_6.run(buf254, '
                    'buf258, buf265, buf249, relu_8, buf236, relu_7, unsqueeze_726, buf252, squeeze_61, '
                    'buf251, primals_121, unsqueeze_738, unsqueeze_750, squeeze_58, squeeze_55, primals_116, '
                    'primals_110, buf255, buf262, buf257, buf264, 384, 1568, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf254',
                            'in_out_ptr1': 'buf258',
                            'in_out_ptr2': 'buf265',
                            'in_ptr0': 'buf249',
                            'in_ptr1': 'relu_8',
                            'in_ptr2': 'buf236',
                            'in_ptr3': 'relu_7',
                            'in_ptr4': 'unsqueeze_726',
                            'in_ptr5': 'buf252',
                            'in_ptr6': 'squeeze_61',
                            'in_ptr7': 'buf251',
                            'in_ptr8': 'primals_121',
                            'in_ptr9': 'unsqueeze_738',
                            'in_ptr10': 'unsqueeze_750',
                            'in_ptr11': 'squeeze_58',
                            'in_ptr12': 'squeeze_55',
                            'in_ptr13': 'primals_116',
                            'in_ptr14': 'primals_110',
                            'out_ptr0': 'buf255',
                            'out_ptr2': 'buf262',
                            'out_ptr4': 'buf257',
                            'out_ptr5': 'buf264',
                            'xnumel': '384',
                            'r0_numel': '1568'},
 'original_stores': [{'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf254',
                      'value': 'tmp25',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)},
                     {'parameter': 'out_ptr0',
                      'launch_arg': 'buf255',
                      'value': 'tmp29',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr2',
                      'launch_arg': 'buf262',
                      'value': 'tmp29',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr4',
                      'launch_arg': 'buf257',
                      'value': 'tmp46',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'buf264',
                      'value': 'tmp48',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf258',
                      'value': 'tmp67',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)},
                     {'parameter': 'in_out_ptr2',
                      'launch_arg': 'buf265',
                      'value': 'tmp79',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)}],
 'input_names': ['unsqueeze_726',
                 'buf252',
                 'squeeze_61',
                 'buf251',
                 'primals_121',
                 'unsqueeze_738',
                 'unsqueeze_750',
                 'buf254',
                 'buf249',
                 'relu_8',
                 'buf236',
                 'relu_7',
                 'buf258',
                 'buf265',
                 'squeeze_58',
                 'squeeze_55',
                 'primals_116',
                 'primals_110'],
 'output_names': ['buf254', 'buf255', 'buf262', 'buf257', 'buf264', 'buf258', 'buf265'],
 'mutated_inputs': ['buf254', 'buf258', 'buf265'],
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_6', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 24, 'num_store': 7, 'num_reduction': 4, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_6(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr0, out_ptr2, out_ptr4, out_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
        tl.store(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), tmp25, r0_mask & xmask)
    tmp29 = tl.sum(_tmp29, 1)[:, None]
    tmp36 = tl.sum(_tmp36, 1)[:, None]
    tmp43 = tl.sum(_tmp43, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp29, xmask)
    tl.store(out_ptr2 + (x0), tmp29, xmask)
    tmp45 = tl.load(in_ptr11 + (x0), xmask)
    tmp47 = tl.load(in_ptr12 + (x0), xmask)
    tmp46 = tmp36 * tmp45
    tmp48 = tmp43 * tmp47
    tl.store(out_ptr4 + (x0), tmp46, xmask)
    tl.store(out_ptr5 + (x0), tmp48, xmask)
    tmp58 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp65 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
    tmp71 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    tmp77 = tl.load(in_ptr14 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp49 = tl.load(in_ptr3 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp52 = tl.load(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp54 = tl.load(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp68 = tl.load(in_out_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp50 = tl.full([1, 1], 0.0, tl.float32)
        tmp51 = tmp49 <= tmp50
        tmp53 = tl.where(tmp51, tmp50, tmp52)
        tmp55 = tmp54 - tmp32
        tmp56 = tl.full([1, 1], 0.0006377551020408163, tl.float32)
        tmp57 = tmp36 * tmp56
        tmp59 = tmp58 * tmp58
        tmp60 = tmp57 * tmp59
        tmp61 = tmp55 * tmp60
        tmp62 = tmp53 - tmp61
        tmp63 = tmp29 * tmp56
        tmp64 = tmp62 - tmp63
        tmp66 = tmp58 * tmp65
        tmp67 = tmp64 * tmp66
        tmp69 = tmp68 - tmp39
        tmp70 = tmp43 * tmp56
        tmp72 = tmp71 * tmp71
        tmp73 = tmp70 * tmp72
        tmp74 = tmp69 * tmp73
        tmp75 = tmp53 - tmp74
        tmp76 = tmp75 - tmp63
        tmp78 = tmp71 * tmp77
        tmp79 = tmp76 * tmp78
        tl.store(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), tmp67, r0_mask & xmask)
        tl.store(in_out_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), tmp79, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%getitem_200 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=getitem_200]
%getitem_203 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=getitem_203]
%relu_8 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=relu_8]
%add_368 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=add_368]
%relu_7 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=relu_7]
%unsqueeze_726 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_726]
%sum_83 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_83]
%squeeze_61 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_61]
%sum_82 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_82]
%primals_121 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_121]
%add_370 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=add_370]
%convolution_15 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_15]
%unsqueeze_738 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_738]
%convolution_14 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_14]
%unsqueeze_750 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_750]
%sum_85 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_85]
%squeeze_58 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_58]
%sum_87 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_87]
%squeeze_55 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_55]
%sum_84 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_84]
%primals_116 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_116]
%sum_86 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_86]
%primals_110 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_110]
%full_default : Tensor "f32[][]npu:0"[num_users=22] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
%le_13 : Tensor "b8[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_8, 0), kwargs = {})
%where_13 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=9] = call_function[target=torch.ops.aten.where.self](args = (%le_13, %full_default, %add_368), kwargs = {})
%add_369 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_200, %getitem_203), kwargs = {})
%sub_221 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_7, %unsqueeze_726), kwargs = {})
%mul_788 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_82, 0.0006377551020408163), kwargs = {})
%unsqueeze_727 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_788, 0), kwargs = {})
%unsqueeze_728 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_727, 2), kwargs = {})
%unsqueeze_729 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_728, 3), kwargs = {})
%mul_789 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_83, 0.0006377551020408163), kwargs = {})
%mul_790 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_61, %squeeze_61), kwargs = {})
%mul_791 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_789, %mul_790), kwargs = {})
%unsqueeze_730 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_791, 0), kwargs = {})
%unsqueeze_731 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_730, 2), kwargs = {})
%unsqueeze_732 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_731, 3), kwargs = {})
%mul_792 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_61, %primals_121), kwargs = {})
%unsqueeze_733 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_792, 0), kwargs = {})
%unsqueeze_734 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_733, 2), kwargs = {})
%unsqueeze_735 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_734, 3), kwargs = {})
%mul_793 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_221, %unsqueeze_732), kwargs = {})
%sub_223 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_13, %mul_793), kwargs = {})
%sub_224 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_223, %unsqueeze_729), kwargs = {})
%mul_794 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_224, %unsqueeze_735), kwargs = {})
%add_370 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_369, %mul_794), kwargs = {})
%le_14 : Tensor "b8[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_7, 0), kwargs = {})
%where_14 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=6] = call_function[target=torch.ops.aten.where.self](args = (%le_14, %full_default, %add_370), kwargs = {})
%sum_84 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_14, [0, 2, 3]), kwargs = {})
%sub_225 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %unsqueeze_738), kwargs = {})
%mul_796 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_14, %sub_225), kwargs = {})
%sum_85 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_796, [0, 2, 3]), kwargs = {})
%mul_797 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_84, 0.0006377551020408163), kwargs = {})
%unsqueeze_739 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_797, 0), kwargs = {})
%unsqueeze_740 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_739, 2), kwargs = {})
%unsqueeze_741 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_740, 3), kwargs = {})
%mul_798 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_85, 0.0006377551020408163), kwargs = {})
%mul_799 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_58, %squeeze_58), kwargs = {})
%mul_800 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_798, %mul_799), kwargs = {})
%unsqueeze_742 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_800, 0), kwargs = {})
%unsqueeze_743 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_742, 2), kwargs = {})
%unsqueeze_744 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_743, 3), kwargs = {})
%mul_801 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_58, %primals_116), kwargs = {})
%unsqueeze_745 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_801, 0), kwargs = {})
%unsqueeze_746 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_745, 2), kwargs = {})
%unsqueeze_747 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_746, 3), kwargs = {})
%mul_802 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_225, %unsqueeze_744), kwargs = {})
%sub_227 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_14, %mul_802), kwargs = {})
%sub_228 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_227, %unsqueeze_741), kwargs = {})
%mul_803 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_228, %unsqueeze_747), kwargs = {})
%mul_804 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_85, %squeeze_58), kwargs = {})
%convolution_backward_28 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_803, %relu_6, %primals_112, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_86 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_14, [0, 2, 3]), kwargs = {})
%sub_229 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_14, %unsqueeze_750), kwargs = {})
%mul_805 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_14, %sub_229), kwargs = {})
%sum_87 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_805, [0, 2, 3]), kwargs = {})
%mul_806 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_86, 0.0006377551020408163), kwargs = {})
%unsqueeze_751 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_806, 0), kwargs = {})
%unsqueeze_752 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_751, 2), kwargs = {})
%unsqueeze_753 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_752, 3), kwargs = {})
%mul_807 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_87, 0.0006377551020408163), kwargs = {})
%mul_808 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_55, %squeeze_55), kwargs = {})
%mul_809 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_807, %mul_808), kwargs = {})
%unsqueeze_754 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_809, 0), kwargs = {})
%unsqueeze_755 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_754, 2), kwargs = {})
%unsqueeze_756 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_755, 3), kwargs = {})
%mul_810 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_55, %primals_110), kwargs = {})
%unsqueeze_757 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_810, 0), kwargs = {})
%unsqueeze_758 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_757, 2), kwargs = {})
%unsqueeze_759 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_758, 3), kwargs = {})
%mul_811 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_229, %unsqueeze_756), kwargs = {})
%sub_231 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_14, %mul_811), kwargs = {})
%sub_232 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_231, %unsqueeze_753), kwargs = {})
%mul_812 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_232, %unsqueeze_759), kwargs = {})
%mul_813 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_87, %squeeze_55), kwargs = {})
%convolution_backward_29 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_812, %relu_6, %primals_106, [0], [2, 2], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
return %add_370,%sum_84,%sum_85,%sum_86,%sum_87,%mul_804,%mul_813,%buf258,%buf265'''

INPUT_SPECS = [{'name': 'unsqueeze_726',
  'original_parameter': 'in_ptr4',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf252',
  'original_parameter': 'in_ptr5',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_61',
  'original_parameter': 'in_ptr6',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf251',
  'original_parameter': 'in_ptr7',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_121',
  'original_parameter': 'in_ptr8',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_738',
  'original_parameter': 'in_ptr9',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_750',
  'original_parameter': 'in_ptr10',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf254',
  'original_parameter': 'in_out_ptr0',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf249',
  'original_parameter': 'in_ptr0',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'relu_8',
  'original_parameter': 'in_ptr1',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf236',
  'original_parameter': 'in_ptr2',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'relu_7',
  'original_parameter': 'in_ptr3',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf258',
  'original_parameter': 'in_out_ptr1',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf265',
  'original_parameter': 'in_out_ptr2',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_58',
  'original_parameter': 'in_ptr11',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_55',
  'original_parameter': 'in_ptr12',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_116',
  'original_parameter': 'in_ptr13',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_110',
  'original_parameter': 'in_ptr14',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(unsqueeze_726, buf252, squeeze_61, buf251, primals_121, unsqueeze_738, unsqueeze_750, buf254, buf249, relu_8, buf236, relu_7, buf258, buf265, squeeze_58, squeeze_55, primals_116, primals_110):
    tmp9 = unsqueeze_726.reshape(1, 384, 1, 1)
    tmp11 = buf252.reshape(1, 384, 1, 1)
    tmp14 = squeeze_61.reshape(1, 384, 1, 1)
    tmp19 = buf251.reshape(1, 384, 1, 1)
    tmp22 = primals_121.reshape(1, 384, 1, 1)
    tmp32 = unsqueeze_738.reshape(1, 384, 1, 1)
    tmp39 = unsqueeze_750.reshape(1, 384, 1, 1)
    tmp0 = buf254
    tmp1 = buf249
    tmp3 = relu_8
    tmp6 = buf236
    tmp8 = relu_7
    tmp31 = buf258
    tmp38 = buf265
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
    tmp29 = torch.sum(_tmp29, dim=(0, 2, 3), keepdim=True)
    tmp36 = torch.sum(_tmp36, dim=(0, 2, 3), keepdim=True)
    tmp43 = torch.sum(_tmp43, dim=(0, 2, 3), keepdim=True)
    tmp45 = squeeze_58.reshape(1, 384, 1, 1)
    tmp47 = squeeze_55.reshape(1, 384, 1, 1)
    tmp46 = (tmp36 * tmp45)
    tmp48 = (tmp43 * tmp47)
    tmp58 = squeeze_58.reshape(1, 384, 1, 1)
    tmp65 = primals_116.reshape(1, 384, 1, 1)
    tmp71 = squeeze_55.reshape(1, 384, 1, 1)
    tmp77 = primals_110.reshape(1, 384, 1, 1)
    tmp49 = relu_7
    tmp52 = tmp25
    tmp54 = buf258
    tmp68 = buf265
    tmp50 = 0.0
    tmp51 = (tmp49 <= tmp50)
    tmp53 = torch.where(tmp51, tmp50, tmp52)
    tmp55 = (tmp54 - tmp32)
    tmp56 = 0.0006377551020408163
    tmp57 = (tmp36 * tmp56)
    tmp59 = (tmp58 * tmp58)
    tmp60 = (tmp57 * tmp59)
    tmp61 = (tmp55 * tmp60)
    tmp62 = (tmp53 - tmp61)
    tmp63 = (tmp29 * tmp56)
    tmp64 = (tmp62 - tmp63)
    tmp66 = (tmp58 * tmp65)
    tmp67 = (tmp64 * tmp66)
    tmp69 = (tmp68 - tmp39)
    tmp70 = (tmp43 * tmp56)
    tmp72 = (tmp71 * tmp71)
    tmp73 = (tmp70 * tmp72)
    tmp74 = (tmp69 * tmp73)
    tmp75 = (tmp53 - tmp74)
    tmp76 = (tmp75 - tmp63)
    tmp78 = (tmp71 * tmp77)
    tmp79 = (tmp76 * tmp78)
    buf254.copy_(tmp25.reshape((8, 384, 14, 14)))
    buf258.copy_(tmp67.reshape((8, 384, 14, 14)))
    buf265.copy_(tmp79.reshape((8, 384, 14, 14)))
    output_0 = buf254
    output_1 = tmp29.reshape(-1).as_strided((384,), (1,))
    output_2 = tmp29.reshape(-1).clone().as_strided((384,), (1,))
    output_3 = tmp46.reshape(-1).as_strided((384,), (1,))
    output_4 = tmp48.reshape(-1).as_strided((384,), (1,))
    output_5 = buf258
    output_6 = buf265
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6,)

def make_inputs(device):
    unsqueeze_726 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    buf252 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    squeeze_61 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    buf251 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_121 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    unsqueeze_738 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_750 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    buf254 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf249 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_8 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_8.clamp_min_(0.0)
    buf236 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_7 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_7.clamp_min_(0.0)
    buf258 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf265 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    squeeze_58 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    squeeze_55 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    primals_116 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_110 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    return (unsqueeze_726, buf252, squeeze_61, buf251, primals_121, unsqueeze_738, unsqueeze_750, buf254, buf249, relu_8, buf236, relu_7, buf258, buf265, squeeze_58, squeeze_55, primals_116, primals_110,)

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
