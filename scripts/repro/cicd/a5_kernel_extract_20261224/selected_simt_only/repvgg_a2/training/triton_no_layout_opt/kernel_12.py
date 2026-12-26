"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_2',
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
                     'triton_cache_hash': 'I6RDYVSU2335RUQARGXKQSRK6JXKM2OIVEX44QZPBHM4ATUHNUOA'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/ea/ceanwpz2oaoitw44unzlgnubjzii43ier7bvrimfmsvawjqhjilc.py',
 'wrapper_sha256': '9440baa2cdc632b1f9166573481577b491d939330bc0a0b31d53913e3a9cd0fc',
 'dsl_sha256': 'a138f00d6bd55ccac1abe1438cd4d36e82e12b39144bedc997e3a0ae9e9694b2',
 'original_launch': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_2.run(buf40, '
                    'buf48, relu_19, buf23, buf30, buf34, unsqueeze_306, unsqueeze_318, relu_18, '
                    'unsqueeze_330, squeeze_166, squeeze_163, squeeze_160, primals_320, primals_314, buf36, '
                    'buf44, buf52, buf39, buf47, buf55, buf54, 384, 1568, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf40',
                            'in_out_ptr1': 'buf48',
                            'in_ptr0': 'relu_19',
                            'in_ptr1': 'buf23',
                            'in_ptr2': 'buf30',
                            'in_ptr3': 'buf34',
                            'in_ptr4': 'unsqueeze_306',
                            'in_ptr5': 'unsqueeze_318',
                            'in_ptr6': 'relu_18',
                            'in_ptr7': 'unsqueeze_330',
                            'in_ptr8': 'squeeze_166',
                            'in_ptr9': 'squeeze_163',
                            'in_ptr10': 'squeeze_160',
                            'in_ptr11': 'primals_320',
                            'in_ptr12': 'primals_314',
                            'out_ptr0': 'buf36',
                            'out_ptr2': 'buf44',
                            'out_ptr4': 'buf52',
                            'out_ptr6': 'buf39',
                            'out_ptr7': 'buf47',
                            'out_ptr8': 'buf55',
                            'out_ptr9': 'buf54',
                            'xnumel': '384',
                            'r0_numel': '1568'},
 'original_stores': [{'parameter': 'out_ptr0',
                      'launch_arg': 'buf36',
                      'value': 'tmp10',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr2',
                      'launch_arg': 'buf44',
                      'value': 'tmp10',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr4',
                      'launch_arg': 'buf52',
                      'value': 'tmp10',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr6',
                      'launch_arg': 'buf39',
                      'value': 'tmp34',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr7',
                      'launch_arg': 'buf47',
                      'value': 'tmp36',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr8',
                      'launch_arg': 'buf55',
                      'value': 'tmp38',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr9',
                      'launch_arg': 'buf54',
                      'value': 'tmp76',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)},
                     {'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf40',
                      'value': 'tmp79',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf48',
                      'value': 'tmp82',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)}],
 'input_names': ['unsqueeze_306',
                 'unsqueeze_318',
                 'unsqueeze_330',
                 'relu_19',
                 'buf23',
                 'buf30',
                 'buf34',
                 'buf40',
                 'buf48',
                 'relu_18',
                 'squeeze_166',
                 'squeeze_163',
                 'squeeze_160',
                 'primals_320',
                 'primals_314'],
 'output_names': ['buf36', 'buf44', 'buf52', 'buf39', 'buf47', 'buf55', 'buf54', 'buf40', 'buf48'],
 'mutated_inputs': ['buf40', 'buf48'],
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'out_ptr7': '*fp32', 'out_ptr8': '*fp32', 'out_ptr9': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_2', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 25, 'num_store': 9, 'num_reduction': 6, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_2(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, out_ptr0, out_ptr2, out_ptr4, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    _tmp10 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp13 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    _tmp17 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp20 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    _tmp24 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp27 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    _tmp31 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp0 = tl.load(in_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp4 = tl.load(in_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp6 = tl.load(in_ptr3 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp12 = tl.load(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp19 = tl.load(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr6 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.full([1, 1], 0.0, tl.float32)
        tmp2 = tmp0 <= tmp1
        tmp5 = tmp3 + tmp4
        tmp7 = tmp5 + tmp6
        tmp8 = tl.where(tmp2, tmp1, tmp7)
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp11 = _tmp10 + tmp9
        _tmp10 = tl.where(r0_mask & xmask, tmp11, _tmp10)
        tmp14 = tmp12 - tmp13
        tmp15 = tmp8 * tmp14
        tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
        tmp18 = _tmp17 + tmp16
        _tmp17 = tl.where(r0_mask & xmask, tmp18, _tmp17)
        tmp21 = tmp19 - tmp20
        tmp22 = tmp8 * tmp21
        tmp23 = tl.broadcast_to(tmp22, [XBLOCK, R0_BLOCK])
        tmp25 = _tmp24 + tmp23
        _tmp24 = tl.where(r0_mask & xmask, tmp25, _tmp24)
        tmp28 = tmp26 - tmp27
        tmp29 = tmp8 * tmp28
        tmp30 = tl.broadcast_to(tmp29, [XBLOCK, R0_BLOCK])
        tmp32 = _tmp31 + tmp30
        _tmp31 = tl.where(r0_mask & xmask, tmp32, _tmp31)
    tmp10 = tl.sum(_tmp10, 1)[:, None]
    tmp17 = tl.sum(_tmp17, 1)[:, None]
    tmp24 = tl.sum(_tmp24, 1)[:, None]
    tmp31 = tl.sum(_tmp31, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp10, xmask)
    tl.store(out_ptr2 + (x0), tmp10, xmask)
    tl.store(out_ptr4 + (x0), tmp10, xmask)
    tmp33 = tl.load(in_ptr8 + (x0), xmask)
    tmp35 = tl.load(in_ptr9 + (x0), xmask)
    tmp37 = tl.load(in_ptr10 + (x0), xmask)
    tmp34 = tmp17 * tmp33
    tmp36 = tmp24 * tmp35
    tmp38 = tmp31 * tmp37
    tl.store(out_ptr6 + (x0), tmp34, xmask)
    tl.store(out_ptr7 + (x0), tmp36, xmask)
    tl.store(out_ptr8 + (x0), tmp38, xmask)
    tmp52 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp62 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp71 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    tmp77 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp80 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp39 = tl.load(in_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp42 = tl.load(in_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp43 = tl.load(in_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp45 = tl.load(in_ptr3 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp48 = tl.load(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp59 = tl.load(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp68 = tl.load(in_ptr6 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp40 = tl.full([1, 1], 0.0, tl.float32)
        tmp41 = tmp39 <= tmp40
        tmp44 = tmp42 + tmp43
        tmp46 = tmp44 + tmp45
        tmp47 = tl.where(tmp41, tmp40, tmp46)
        tmp49 = tmp48 - tmp13
        tmp50 = tl.full([1, 1], 0.0006377551020408163, tl.float32)
        tmp51 = tmp17 * tmp50
        tmp53 = tmp52 * tmp52
        tmp54 = tmp51 * tmp53
        tmp55 = tmp49 * tmp54
        tmp56 = tmp47 - tmp55
        tmp57 = tmp10 * tmp50
        tmp58 = tmp56 - tmp57
        tmp60 = tmp59 - tmp20
        tmp61 = tmp24 * tmp50
        tmp63 = tmp62 * tmp62
        tmp64 = tmp61 * tmp63
        tmp65 = tmp60 * tmp64
        tmp66 = tmp47 - tmp65
        tmp67 = tmp66 - tmp57
        tmp69 = tmp68 - tmp27
        tmp70 = tmp31 * tmp50
        tmp72 = tmp71 * tmp71
        tmp73 = tmp70 * tmp72
        tmp74 = tmp69 * tmp73
        tmp75 = tmp47 - tmp74
        tmp76 = tmp75 - tmp57
        tmp78 = tmp52 * tmp77
        tmp79 = tmp58 * tmp78
        tmp81 = tmp62 * tmp80
        tmp82 = tmp67 * tmp81
        tl.store(out_ptr9 + (r0_1 + 196*x0 + 75264*r0_2), tmp76, r0_mask & xmask)
        tl.store(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), tmp79, r0_mask & xmask)
        tl.store(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), tmp82, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%relu_19 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=relu_19]
%getitem_128 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=getitem_128]
%getitem_131 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=getitem_131]
%mul_470 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=mul_470]
%convolution_39 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_39]
%unsqueeze_306 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_306]
%convolution_38 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_38]
%unsqueeze_318 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_318]
%relu_18 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=relu_18]
%unsqueeze_330 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_330]
%sum_13 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_13]
%squeeze_166 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_166]
%sum_15 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_15]
%squeeze_163 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_163]
%sum_17 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_17]
%squeeze_160 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_160]
%sum_12 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_12]
%sum_14 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_14]
%sum_16 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_16]
%sub_84 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=sub_84]
%primals_320 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_320]
%sub_88 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=sub_88]
%primals_314 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_314]
%full_default : Tensor "f32[][]npu:0"[num_users=22] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
%add_345 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_128, %getitem_131), kwargs = {})
%add_346 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_345, %mul_470), kwargs = {})
%le_2 : Tensor "b8[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_19, 0), kwargs = {})
%where_2 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=9] = call_function[target=torch.ops.aten.where.self](args = (%le_2, %full_default, %add_346), kwargs = {})
%sum_12 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_2, [0, 2, 3]), kwargs = {})
%sub_81 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_39, %unsqueeze_306), kwargs = {})
%mul_472 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_2, %sub_81), kwargs = {})
%sum_13 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_472, [0, 2, 3]), kwargs = {})
%mul_473 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_12, 0.0006377551020408163), kwargs = {})
%unsqueeze_307 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_473, 0), kwargs = {})
%unsqueeze_308 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_307, 2), kwargs = {})
%unsqueeze_309 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_308, 3), kwargs = {})
%mul_474 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_13, 0.0006377551020408163), kwargs = {})
%mul_475 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_166, %squeeze_166), kwargs = {})
%mul_476 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_474, %mul_475), kwargs = {})
%unsqueeze_310 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_476, 0), kwargs = {})
%unsqueeze_311 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_310, 2), kwargs = {})
%unsqueeze_312 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_311, 3), kwargs = {})
%mul_477 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_166, %primals_320), kwargs = {})
%unsqueeze_313 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_477, 0), kwargs = {})
%unsqueeze_314 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_313, 2), kwargs = {})
%unsqueeze_315 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_314, 3), kwargs = {})
%mul_478 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_81, %unsqueeze_312), kwargs = {})
%sub_83 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_2, %mul_478), kwargs = {})
%sub_84 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_83, %unsqueeze_309), kwargs = {})
%mul_479 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_84, %unsqueeze_315), kwargs = {})
%mul_480 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_13, %squeeze_166), kwargs = {})
%convolution_backward_4 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_479, %relu_18, %primals_316, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_14 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_2, [0, 2, 3]), kwargs = {})
%sub_85 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_38, %unsqueeze_318), kwargs = {})
%mul_481 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_2, %sub_85), kwargs = {})
%sum_15 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_481, [0, 2, 3]), kwargs = {})
%mul_482 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_14, 0.0006377551020408163), kwargs = {})
%unsqueeze_319 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_482, 0), kwargs = {})
%unsqueeze_320 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_319, 2), kwargs = {})
%unsqueeze_321 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_320, 3), kwargs = {})
%mul_483 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_15, 0.0006377551020408163), kwargs = {})
%mul_484 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_163, %squeeze_163), kwargs = {})
%mul_485 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_483, %mul_484), kwargs = {})
%unsqueeze_322 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_485, 0), kwargs = {})
%unsqueeze_323 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_322, 2), kwargs = {})
%unsqueeze_324 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_323, 3), kwargs = {})
%mul_486 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_163, %primals_314), kwargs = {})
%unsqueeze_325 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_486, 0), kwargs = {})
%unsqueeze_326 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_325, 2), kwargs = {})
%unsqueeze_327 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_326, 3), kwargs = {})
%mul_487 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_85, %unsqueeze_324), kwargs = {})
%sub_87 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_2, %mul_487), kwargs = {})
%sub_88 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_87, %unsqueeze_321), kwargs = {})
%mul_488 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_88, %unsqueeze_327), kwargs = {})
%mul_489 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_15, %squeeze_163), kwargs = {})
%convolution_backward_5 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_488, %relu_18, %primals_310, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_16 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_2, [0, 2, 3]), kwargs = {})
%sub_89 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_18, %unsqueeze_330), kwargs = {})
%mul_490 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_2, %sub_89), kwargs = {})
%sum_17 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_490, [0, 2, 3]), kwargs = {})
%mul_491 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_16, 0.0006377551020408163), kwargs = {})
%unsqueeze_331 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_491, 0), kwargs = {})
%unsqueeze_332 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_331, 2), kwargs = {})
%unsqueeze_333 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_332, 3), kwargs = {})
%mul_492 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_17, 0.0006377551020408163), kwargs = {})
%mul_493 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_160, %squeeze_160), kwargs = {})
%mul_494 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_492, %mul_493), kwargs = {})
%unsqueeze_334 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_494, 0), kwargs = {})
%unsqueeze_335 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_334, 2), kwargs = {})
%unsqueeze_336 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_335, 3), kwargs = {})
%mul_496 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_89, %unsqueeze_336), kwargs = {})
%sub_91 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_2, %mul_496), kwargs = {})
%sub_92 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_91, %unsqueeze_333), kwargs = {})
%mul_498 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_17, %squeeze_160), kwargs = {})
return %sum_12,%sum_13,%sum_14,%sum_15,%sum_16,%sum_17,%mul_480,%mul_489,%mul_498,%sub_84,%sub_88,%sub_92,%buf40,%buf48'''

INPUT_SPECS = [{'name': 'unsqueeze_306',
  'original_parameter': 'in_ptr4',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_318',
  'original_parameter': 'in_ptr5',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_330',
  'original_parameter': 'in_ptr7',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_19',
  'original_parameter': 'in_ptr0',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf23',
  'original_parameter': 'in_ptr1',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf30',
  'original_parameter': 'in_ptr2',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf34',
  'original_parameter': 'in_ptr3',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf40',
  'original_parameter': 'in_out_ptr0',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf48',
  'original_parameter': 'in_out_ptr1',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_18',
  'original_parameter': 'in_ptr6',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_166',
  'original_parameter': 'in_ptr8',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_163',
  'original_parameter': 'in_ptr9',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_160',
  'original_parameter': 'in_ptr10',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_320',
  'original_parameter': 'in_ptr11',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_314',
  'original_parameter': 'in_ptr12',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(unsqueeze_306, unsqueeze_318, unsqueeze_330, relu_19, buf23, buf30, buf34, buf40, buf48, relu_18, squeeze_166, squeeze_163, squeeze_160, primals_320, primals_314):
    tmp13 = unsqueeze_306.reshape(1, 384, 1, 1)
    tmp20 = unsqueeze_318.reshape(1, 384, 1, 1)
    tmp27 = unsqueeze_330.reshape(1, 384, 1, 1)
    tmp0 = relu_19
    tmp3 = buf23
    tmp4 = buf30
    tmp6 = buf34
    tmp12 = buf40
    tmp19 = buf48
    tmp26 = relu_18
    tmp1 = 0.0
    tmp2 = (tmp0 <= tmp1)
    tmp5 = (tmp3 + tmp4)
    tmp7 = (tmp5 + tmp6)
    tmp8 = torch.where(tmp2, tmp1, tmp7)
    tmp9 = tmp8
    _tmp10 = tmp9
    tmp14 = (tmp12 - tmp13)
    tmp15 = (tmp8 * tmp14)
    tmp16 = tmp15
    _tmp17 = tmp16
    tmp21 = (tmp19 - tmp20)
    tmp22 = (tmp8 * tmp21)
    tmp23 = tmp22
    _tmp24 = tmp23
    tmp28 = (tmp26 - tmp27)
    tmp29 = (tmp8 * tmp28)
    tmp30 = tmp29
    _tmp31 = tmp30
    tmp10 = torch.sum(_tmp10, dim=(0, 2, 3), keepdim=True)
    tmp17 = torch.sum(_tmp17, dim=(0, 2, 3), keepdim=True)
    tmp24 = torch.sum(_tmp24, dim=(0, 2, 3), keepdim=True)
    tmp31 = torch.sum(_tmp31, dim=(0, 2, 3), keepdim=True)
    tmp33 = squeeze_166.reshape(1, 384, 1, 1)
    tmp35 = squeeze_163.reshape(1, 384, 1, 1)
    tmp37 = squeeze_160.reshape(1, 384, 1, 1)
    tmp34 = (tmp17 * tmp33)
    tmp36 = (tmp24 * tmp35)
    tmp38 = (tmp31 * tmp37)
    tmp52 = squeeze_166.reshape(1, 384, 1, 1)
    tmp62 = squeeze_163.reshape(1, 384, 1, 1)
    tmp71 = squeeze_160.reshape(1, 384, 1, 1)
    tmp77 = primals_320.reshape(1, 384, 1, 1)
    tmp80 = primals_314.reshape(1, 384, 1, 1)
    tmp39 = relu_19
    tmp42 = buf23
    tmp43 = buf30
    tmp45 = buf34
    tmp48 = buf40
    tmp59 = buf48
    tmp68 = relu_18
    tmp40 = 0.0
    tmp41 = (tmp39 <= tmp40)
    tmp44 = (tmp42 + tmp43)
    tmp46 = (tmp44 + tmp45)
    tmp47 = torch.where(tmp41, tmp40, tmp46)
    tmp49 = (tmp48 - tmp13)
    tmp50 = 0.0006377551020408163
    tmp51 = (tmp17 * tmp50)
    tmp53 = (tmp52 * tmp52)
    tmp54 = (tmp51 * tmp53)
    tmp55 = (tmp49 * tmp54)
    tmp56 = (tmp47 - tmp55)
    tmp57 = (tmp10 * tmp50)
    tmp58 = (tmp56 - tmp57)
    tmp60 = (tmp59 - tmp20)
    tmp61 = (tmp24 * tmp50)
    tmp63 = (tmp62 * tmp62)
    tmp64 = (tmp61 * tmp63)
    tmp65 = (tmp60 * tmp64)
    tmp66 = (tmp47 - tmp65)
    tmp67 = (tmp66 - tmp57)
    tmp69 = (tmp68 - tmp27)
    tmp70 = (tmp31 * tmp50)
    tmp72 = (tmp71 * tmp71)
    tmp73 = (tmp70 * tmp72)
    tmp74 = (tmp69 * tmp73)
    tmp75 = (tmp47 - tmp74)
    tmp76 = (tmp75 - tmp57)
    tmp78 = (tmp52 * tmp77)
    tmp79 = (tmp58 * tmp78)
    tmp81 = (tmp62 * tmp80)
    tmp82 = (tmp67 * tmp81)
    buf40.copy_(tmp79.reshape((8, 384, 14, 14)))
    buf48.copy_(tmp82.reshape((8, 384, 14, 14)))
    output_0 = tmp10.reshape(-1).as_strided((384,), (1,))
    output_1 = tmp10.reshape(-1).clone().as_strided((384,), (1,))
    output_2 = tmp10.reshape(-1).clone().as_strided((384,), (1,))
    output_3 = tmp34.reshape(-1).as_strided((384,), (1,))
    output_4 = tmp36.reshape(-1).as_strided((384,), (1,))
    output_5 = tmp38.reshape(-1).as_strided((384,), (1,))
    output_6 = tmp76.reshape(-1).as_strided((8, 384, 14, 14), (75264, 196, 14, 1))
    output_7 = buf40
    output_8 = buf48
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6, output_7, output_8,)

def make_inputs(device):
    unsqueeze_306 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_318 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_330 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    relu_19 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_19.clamp_min_(0.0)
    buf23 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf30 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf34 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf40 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf48 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_18 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_18.clamp_min_(0.0)
    squeeze_166 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    squeeze_163 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    squeeze_160 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    primals_320 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_314 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    return (unsqueeze_306, unsqueeze_318, unsqueeze_330, relu_19, buf23, buf30, buf34, buf40, buf48, relu_18, squeeze_166, squeeze_163, squeeze_160, primals_320, primals_314,)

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
