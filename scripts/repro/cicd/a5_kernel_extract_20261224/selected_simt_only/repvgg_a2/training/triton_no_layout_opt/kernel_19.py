"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused_add_native_batch_norm_backward_threshold_backward_1',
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
                     'triton_cache_hash': 'OK5TS5HPHPKKIS6DHOIT4N6FHBBMNDOHWUQIB5G5E5A757PSSGEQ'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/ea/ceanwpz2oaoitw44unzlgnubjzii43ier7bvrimfmsvawjqhjilc.py',
 'wrapper_sha256': '9440baa2cdc632b1f9166573481577b491d939330bc0a0b31d53913e3a9cd0fc',
 'dsl_sha256': '6b805d9632ada20c92803144f2429f075dea9b1e5d530358771bd5292019ec4f',
 'original_launch': 'triton_red_fused_add_native_batch_norm_backward_threshold_backward_1.run(buf20, buf27, '
                    'relu_20, buf9, buf16, unsqueeze_270, unsqueeze_282, relu_19, unsqueeze_294, '
                    'squeeze_175, squeeze_172, squeeze_169, primals_337, primals_331, primals_325, buf18, '
                    'buf25, buf32, buf21, buf28, buf35, buf34, 384, 1568, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf20',
                            'in_out_ptr1': 'buf27',
                            'in_ptr0': 'relu_20',
                            'in_ptr1': 'buf9',
                            'in_ptr2': 'buf16',
                            'in_ptr3': 'unsqueeze_270',
                            'in_ptr4': 'unsqueeze_282',
                            'in_ptr5': 'relu_19',
                            'in_ptr6': 'unsqueeze_294',
                            'in_ptr7': 'squeeze_175',
                            'in_ptr8': 'squeeze_172',
                            'in_ptr9': 'squeeze_169',
                            'in_ptr10': 'primals_337',
                            'in_ptr11': 'primals_331',
                            'in_ptr12': 'primals_325',
                            'out_ptr0': 'buf18',
                            'out_ptr2': 'buf25',
                            'out_ptr4': 'buf32',
                            'out_ptr6': 'buf21',
                            'out_ptr7': 'buf28',
                            'out_ptr8': 'buf35',
                            'out_ptr9': 'buf34',
                            'xnumel': '384',
                            'r0_numel': '1568'},
 'original_stores': [{'parameter': 'out_ptr0',
                      'launch_arg': 'buf18',
                      'value': 'tmp8',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr2',
                      'launch_arg': 'buf25',
                      'value': 'tmp8',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr4',
                      'launch_arg': 'buf32',
                      'value': 'tmp8',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr6',
                      'launch_arg': 'buf21',
                      'value': 'tmp32',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr7',
                      'launch_arg': 'buf28',
                      'value': 'tmp34',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr8',
                      'launch_arg': 'buf35',
                      'value': 'tmp36',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf20',
                      'value': 'tmp57',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf27',
                      'value': 'tmp69',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)},
                     {'parameter': 'out_ptr9',
                      'launch_arg': 'buf34',
                      'value': 'tmp81',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)}],
 'input_names': ['unsqueeze_270',
                 'unsqueeze_282',
                 'unsqueeze_294',
                 'relu_20',
                 'buf9',
                 'buf16',
                 'buf20',
                 'buf27',
                 'relu_19',
                 'squeeze_175',
                 'squeeze_172',
                 'squeeze_169',
                 'primals_337',
                 'primals_331',
                 'primals_325'],
 'output_names': ['buf18', 'buf25', 'buf32', 'buf21', 'buf28', 'buf35', 'buf20', 'buf27', 'buf34'],
 'mutated_inputs': ['buf20', 'buf27'],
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_native_batch_norm_backward_threshold_backward_1', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 24, 'num_store': 9, 'num_reduction': 6, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused_add_native_batch_norm_backward_threshold_backward_1(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, out_ptr0, out_ptr2, out_ptr4, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    _tmp8 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp11 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    _tmp15 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp18 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    _tmp22 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp25 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    _tmp29 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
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
        tmp10 = tl.load(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp17 = tl.load(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp24 = tl.load(in_ptr5 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.full([1, 1], 0.0, tl.float32)
        tmp2 = tmp0 <= tmp1
        tmp5 = tmp3 + tmp4
        tmp6 = tl.where(tmp2, tmp1, tmp5)
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp9 = _tmp8 + tmp7
        _tmp8 = tl.where(r0_mask & xmask, tmp9, _tmp8)
        tmp12 = tmp10 - tmp11
        tmp13 = tmp6 * tmp12
        tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
        tmp16 = _tmp15 + tmp14
        _tmp15 = tl.where(r0_mask & xmask, tmp16, _tmp15)
        tmp19 = tmp17 - tmp18
        tmp20 = tmp6 * tmp19
        tmp21 = tl.broadcast_to(tmp20, [XBLOCK, R0_BLOCK])
        tmp23 = _tmp22 + tmp21
        _tmp22 = tl.where(r0_mask & xmask, tmp23, _tmp22)
        tmp26 = tmp24 - tmp25
        tmp27 = tmp6 * tmp26
        tmp28 = tl.broadcast_to(tmp27, [XBLOCK, R0_BLOCK])
        tmp30 = _tmp29 + tmp28
        _tmp29 = tl.where(r0_mask & xmask, tmp30, _tmp29)
    tmp8 = tl.sum(_tmp8, 1)[:, None]
    tmp15 = tl.sum(_tmp15, 1)[:, None]
    tmp22 = tl.sum(_tmp22, 1)[:, None]
    tmp29 = tl.sum(_tmp29, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp8, xmask)
    tl.store(out_ptr2 + (x0), tmp8, xmask)
    tl.store(out_ptr4 + (x0), tmp8, xmask)
    tmp31 = tl.load(in_ptr7 + (x0), xmask)
    tmp33 = tl.load(in_ptr8 + (x0), xmask)
    tmp35 = tl.load(in_ptr9 + (x0), xmask)
    tmp32 = tmp15 * tmp31
    tmp34 = tmp22 * tmp33
    tmp36 = tmp29 * tmp35
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr7 + (x0), tmp34, xmask)
    tl.store(out_ptr8 + (x0), tmp36, xmask)
    tmp48 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp55 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    tmp61 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp67 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp73 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp79 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp37 = tl.load(in_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp40 = tl.load(in_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp41 = tl.load(in_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp44 = tl.load(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp58 = tl.load(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp70 = tl.load(in_ptr5 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp38 = tl.full([1, 1], 0.0, tl.float32)
        tmp39 = tmp37 <= tmp38
        tmp42 = tmp40 + tmp41
        tmp43 = tl.where(tmp39, tmp38, tmp42)
        tmp45 = tmp44 - tmp11
        tmp46 = tl.full([1, 1], 0.0006377551020408163, tl.float32)
        tmp47 = tmp15 * tmp46
        tmp49 = tmp48 * tmp48
        tmp50 = tmp47 * tmp49
        tmp51 = tmp45 * tmp50
        tmp52 = tmp43 - tmp51
        tmp53 = tmp8 * tmp46
        tmp54 = tmp52 - tmp53
        tmp56 = tmp48 * tmp55
        tmp57 = tmp54 * tmp56
        tmp59 = tmp58 - tmp18
        tmp60 = tmp22 * tmp46
        tmp62 = tmp61 * tmp61
        tmp63 = tmp60 * tmp62
        tmp64 = tmp59 * tmp63
        tmp65 = tmp43 - tmp64
        tmp66 = tmp65 - tmp53
        tmp68 = tmp61 * tmp67
        tmp69 = tmp66 * tmp68
        tmp71 = tmp70 - tmp25
        tmp72 = tmp29 * tmp46
        tmp74 = tmp73 * tmp73
        tmp75 = tmp72 * tmp74
        tmp76 = tmp71 * tmp75
        tmp77 = tmp43 - tmp76
        tmp78 = tmp77 - tmp53
        tmp80 = tmp73 * tmp79
        tmp81 = tmp78 * tmp80
        tl.store(in_out_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), tmp57, r0_mask & xmask)
        tl.store(in_out_ptr1 + (r0_1 + 196*x0 + 75264*r0_2), tmp69, r0_mask & xmask)
        tl.store(out_ptr9 + (r0_1 + 196*x0 + 75264*r0_2), tmp81, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%relu_20 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=relu_20]
%getitem_122 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=getitem_122]
%getitem_125 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=getitem_125]
%convolution_41 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_41]
%unsqueeze_270 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_270]
%convolution_40 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_40]
%unsqueeze_282 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_282]
%relu_19 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=relu_19]
%unsqueeze_294 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_294]
%sum_7 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_7]
%squeeze_175 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_175]
%sum_9 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_9]
%squeeze_172 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_172]
%sum_11 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_11]
%squeeze_169 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=squeeze_169]
%sum_6 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_6]
%primals_337 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_337]
%sum_8 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_8]
%primals_331 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_331]
%sum_10 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=sum_10]
%primals_325 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_325]
%full_default : Tensor "f32[][]npu:0"[num_users=22] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
%add_344 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_122, %getitem_125), kwargs = {})
%le_1 : Tensor "b8[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_20, 0), kwargs = {})
%where_1 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=9] = call_function[target=torch.ops.aten.where.self](args = (%le_1, %full_default, %add_344), kwargs = {})
%sum_6 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_1, [0, 2, 3]), kwargs = {})
%sub_69 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_41, %unsqueeze_270), kwargs = {})
%mul_445 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_1, %sub_69), kwargs = {})
%sum_7 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_445, [0, 2, 3]), kwargs = {})
%mul_446 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_6, 0.0006377551020408163), kwargs = {})
%unsqueeze_271 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_446, 0), kwargs = {})
%unsqueeze_272 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_271, 2), kwargs = {})
%unsqueeze_273 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_272, 3), kwargs = {})
%mul_447 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_7, 0.0006377551020408163), kwargs = {})
%mul_448 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_175, %squeeze_175), kwargs = {})
%mul_449 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_447, %mul_448), kwargs = {})
%unsqueeze_274 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_449, 0), kwargs = {})
%unsqueeze_275 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_274, 2), kwargs = {})
%unsqueeze_276 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_275, 3), kwargs = {})
%mul_450 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_175, %primals_337), kwargs = {})
%unsqueeze_277 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_450, 0), kwargs = {})
%unsqueeze_278 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_277, 2), kwargs = {})
%unsqueeze_279 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_278, 3), kwargs = {})
%mul_451 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_69, %unsqueeze_276), kwargs = {})
%sub_71 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_1, %mul_451), kwargs = {})
%sub_72 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_71, %unsqueeze_273), kwargs = {})
%mul_452 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_72, %unsqueeze_279), kwargs = {})
%mul_453 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_7, %squeeze_175), kwargs = {})
%sum_8 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_1, [0, 2, 3]), kwargs = {})
%sub_73 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_40, %unsqueeze_282), kwargs = {})
%mul_454 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_1, %sub_73), kwargs = {})
%sum_9 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_454, [0, 2, 3]), kwargs = {})
%mul_455 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_8, 0.0006377551020408163), kwargs = {})
%unsqueeze_283 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_455, 0), kwargs = {})
%unsqueeze_284 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_283, 2), kwargs = {})
%unsqueeze_285 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_284, 3), kwargs = {})
%mul_456 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_9, 0.0006377551020408163), kwargs = {})
%mul_457 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_172, %squeeze_172), kwargs = {})
%mul_458 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_456, %mul_457), kwargs = {})
%unsqueeze_286 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_458, 0), kwargs = {})
%unsqueeze_287 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_286, 2), kwargs = {})
%unsqueeze_288 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_287, 3), kwargs = {})
%mul_459 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_172, %primals_331), kwargs = {})
%unsqueeze_289 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_459, 0), kwargs = {})
%unsqueeze_290 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_289, 2), kwargs = {})
%unsqueeze_291 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_290, 3), kwargs = {})
%mul_460 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_73, %unsqueeze_288), kwargs = {})
%sub_75 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_1, %mul_460), kwargs = {})
%sub_76 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_75, %unsqueeze_285), kwargs = {})
%mul_461 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_76, %unsqueeze_291), kwargs = {})
%mul_462 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_9, %squeeze_172), kwargs = {})
%sum_10 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_1, [0, 2, 3]), kwargs = {})
%sub_77 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_19, %unsqueeze_294), kwargs = {})
%mul_463 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_1, %sub_77), kwargs = {})
%sum_11 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_463, [0, 2, 3]), kwargs = {})
%mul_464 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_10, 0.0006377551020408163), kwargs = {})
%unsqueeze_295 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_464, 0), kwargs = {})
%unsqueeze_296 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_295, 2), kwargs = {})
%unsqueeze_297 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_296, 3), kwargs = {})
%mul_465 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_11, 0.0006377551020408163), kwargs = {})
%mul_466 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_169, %squeeze_169), kwargs = {})
%mul_467 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_465, %mul_466), kwargs = {})
%unsqueeze_298 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_467, 0), kwargs = {})
%unsqueeze_299 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_298, 2), kwargs = {})
%unsqueeze_300 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_299, 3), kwargs = {})
%mul_468 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_169, %primals_325), kwargs = {})
%unsqueeze_301 : Tensor "f32[1, 384][384, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_468, 0), kwargs = {})
%unsqueeze_302 : Tensor "f32[1, 384, 1][384, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_301, 2), kwargs = {})
%unsqueeze_303 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_302, 3), kwargs = {})
%mul_469 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_77, %unsqueeze_300), kwargs = {})
%sub_79 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_1, %mul_469), kwargs = {})
%sub_80 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_79, %unsqueeze_297), kwargs = {})
%mul_470 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_80, %unsqueeze_303), kwargs = {})
%mul_471 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_11, %squeeze_169), kwargs = {})
return %sum_6,%sum_7,%sum_8,%sum_9,%sum_10,%sum_11,%mul_453,%mul_462,%mul_471,%mul_452,%mul_461,%mul_470'''

INPUT_SPECS = [{'name': 'unsqueeze_270',
  'original_parameter': 'in_ptr3',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_282',
  'original_parameter': 'in_ptr4',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_294',
  'original_parameter': 'in_ptr6',
  'shape': (1, 384, 1, 1),
  'stride': (384, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_20',
  'original_parameter': 'in_ptr0',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf9',
  'original_parameter': 'in_ptr1',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf16',
  'original_parameter': 'in_ptr2',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf20',
  'original_parameter': 'in_out_ptr0',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf27',
  'original_parameter': 'in_out_ptr1',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_19',
  'original_parameter': 'in_ptr5',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_175',
  'original_parameter': 'in_ptr7',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_172',
  'original_parameter': 'in_ptr8',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_169',
  'original_parameter': 'in_ptr9',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_337',
  'original_parameter': 'in_ptr10',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_331',
  'original_parameter': 'in_ptr11',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_325',
  'original_parameter': 'in_ptr12',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(unsqueeze_270, unsqueeze_282, unsqueeze_294, relu_20, buf9, buf16, buf20, buf27, relu_19, squeeze_175, squeeze_172, squeeze_169, primals_337, primals_331, primals_325):
    tmp11 = unsqueeze_270.reshape(1, 384, 1, 1)
    tmp18 = unsqueeze_282.reshape(1, 384, 1, 1)
    tmp25 = unsqueeze_294.reshape(1, 384, 1, 1)
    tmp0 = relu_20
    tmp3 = buf9
    tmp4 = buf16
    tmp10 = buf20
    tmp17 = buf27
    tmp24 = relu_19
    tmp1 = 0.0
    tmp2 = (tmp0 <= tmp1)
    tmp5 = (tmp3 + tmp4)
    tmp6 = torch.where(tmp2, tmp1, tmp5)
    tmp7 = tmp6
    _tmp8 = tmp7
    tmp12 = (tmp10 - tmp11)
    tmp13 = (tmp6 * tmp12)
    tmp14 = tmp13
    _tmp15 = tmp14
    tmp19 = (tmp17 - tmp18)
    tmp20 = (tmp6 * tmp19)
    tmp21 = tmp20
    _tmp22 = tmp21
    tmp26 = (tmp24 - tmp25)
    tmp27 = (tmp6 * tmp26)
    tmp28 = tmp27
    _tmp29 = tmp28
    tmp8 = torch.sum(_tmp8, dim=(0, 2, 3), keepdim=True)
    tmp15 = torch.sum(_tmp15, dim=(0, 2, 3), keepdim=True)
    tmp22 = torch.sum(_tmp22, dim=(0, 2, 3), keepdim=True)
    tmp29 = torch.sum(_tmp29, dim=(0, 2, 3), keepdim=True)
    tmp31 = squeeze_175.reshape(1, 384, 1, 1)
    tmp33 = squeeze_172.reshape(1, 384, 1, 1)
    tmp35 = squeeze_169.reshape(1, 384, 1, 1)
    tmp32 = (tmp15 * tmp31)
    tmp34 = (tmp22 * tmp33)
    tmp36 = (tmp29 * tmp35)
    tmp48 = squeeze_175.reshape(1, 384, 1, 1)
    tmp55 = primals_337.reshape(1, 384, 1, 1)
    tmp61 = squeeze_172.reshape(1, 384, 1, 1)
    tmp67 = primals_331.reshape(1, 384, 1, 1)
    tmp73 = squeeze_169.reshape(1, 384, 1, 1)
    tmp79 = primals_325.reshape(1, 384, 1, 1)
    tmp37 = relu_20
    tmp40 = buf9
    tmp41 = buf16
    tmp44 = buf20
    tmp58 = buf27
    tmp70 = relu_19
    tmp38 = 0.0
    tmp39 = (tmp37 <= tmp38)
    tmp42 = (tmp40 + tmp41)
    tmp43 = torch.where(tmp39, tmp38, tmp42)
    tmp45 = (tmp44 - tmp11)
    tmp46 = 0.0006377551020408163
    tmp47 = (tmp15 * tmp46)
    tmp49 = (tmp48 * tmp48)
    tmp50 = (tmp47 * tmp49)
    tmp51 = (tmp45 * tmp50)
    tmp52 = (tmp43 - tmp51)
    tmp53 = (tmp8 * tmp46)
    tmp54 = (tmp52 - tmp53)
    tmp56 = (tmp48 * tmp55)
    tmp57 = (tmp54 * tmp56)
    tmp59 = (tmp58 - tmp18)
    tmp60 = (tmp22 * tmp46)
    tmp62 = (tmp61 * tmp61)
    tmp63 = (tmp60 * tmp62)
    tmp64 = (tmp59 * tmp63)
    tmp65 = (tmp43 - tmp64)
    tmp66 = (tmp65 - tmp53)
    tmp68 = (tmp61 * tmp67)
    tmp69 = (tmp66 * tmp68)
    tmp71 = (tmp70 - tmp25)
    tmp72 = (tmp29 * tmp46)
    tmp74 = (tmp73 * tmp73)
    tmp75 = (tmp72 * tmp74)
    tmp76 = (tmp71 * tmp75)
    tmp77 = (tmp43 - tmp76)
    tmp78 = (tmp77 - tmp53)
    tmp80 = (tmp73 * tmp79)
    tmp81 = (tmp78 * tmp80)
    buf20.copy_(tmp57.reshape((8, 384, 14, 14)))
    buf27.copy_(tmp69.reshape((8, 384, 14, 14)))
    output_0 = tmp8.reshape(-1).as_strided((384,), (1,))
    output_1 = tmp8.reshape(-1).clone().as_strided((384,), (1,))
    output_2 = tmp8.reshape(-1).clone().as_strided((384,), (1,))
    output_3 = tmp32.reshape(-1).as_strided((384,), (1,))
    output_4 = tmp34.reshape(-1).as_strided((384,), (1,))
    output_5 = tmp36.reshape(-1).as_strided((384,), (1,))
    output_6 = buf20
    output_7 = buf27
    output_8 = tmp81.reshape(-1).as_strided((8, 384, 14, 14), (75264, 196, 14, 1))
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6, output_7, output_8,)

def make_inputs(device):
    unsqueeze_270 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_282 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_294 = _tensor((1, 384, 1, 1), (384, 1, 1, 1), torch.float32, device, fill='normal')
    relu_20 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_20.clamp_min_(0.0)
    buf9 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf16 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf20 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    buf27 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_19 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    relu_19.clamp_min_(0.0)
    squeeze_175 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    squeeze_172 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    squeeze_169 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    primals_337 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_331 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_325 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    return (unsqueeze_270, unsqueeze_282, unsqueeze_294, relu_20, buf9, buf16, buf20, buf27, relu_19, squeeze_175, squeeze_172, squeeze_169, primals_337, primals_331, primals_325,)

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
