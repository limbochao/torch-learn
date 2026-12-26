"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_12',
 'model': 'repvgg_a2',
 'scenario': 'training',
 'variant': 'triton_no_layout_opt',
 'layout_optimization': False,
 'capture_category': 'acc_runs',
 'npu_kernel_type': 'simd_simt_mix',
 'selected_config': {'XBLOCK': 4,
                     'compile_mode': 'simt_only',
                     'multibuffer': False,
                     'split_axis': [0],
                     'split_blocks': [4],
                     'R0_BLOCK': 512,
                     'num_warps': 8,
                     'num_stages': 2,
                     'configs_hash': '112f18612d8ed6dbf45c245f79809a41dcc816c759e6a9af6546e1bb54642920',
                     'found_by_coordesc': False,
                     'time_taken_ms': 0,
                     'triton_cache_hash': 'QWPTAD535M3WX7F7P6VBHBYNG3SOKYMUSM7NVMI7S5HWNLWNMJGA'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/ea/ceanwpz2oaoitw44unzlgnubjzii43ier7bvrimfmsvawjqhjilc.py',
 'wrapper_sha256': '9440baa2cdc632b1f9166573481577b491d939330bc0a0b31d53913e3a9cd0fc',
 'dsl_sha256': '7dcf08ddde7d7ad94eb04bbd58cd07c050e69fb32a2eed6b41499b4146ee04ae',
 'original_launch': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_12.run(buf362, '
                    'buf370, relu_1, buf345, buf352, buf356, unsqueeze_930, unsqueeze_942, squeeze_10, '
                    'squeeze_7, primals_24, primals_18, buf358, buf366, buf361, buf369, 96, 25088, '
                    'stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf362',
                            'in_out_ptr1': 'buf370',
                            'in_ptr0': 'relu_1',
                            'in_ptr1': 'buf345',
                            'in_ptr2': 'buf352',
                            'in_ptr3': 'buf356',
                            'in_ptr4': 'unsqueeze_930',
                            'in_ptr5': 'unsqueeze_942',
                            'in_ptr6': 'squeeze_10',
                            'in_ptr7': 'squeeze_7',
                            'in_ptr8': 'primals_24',
                            'in_ptr9': 'primals_18',
                            'out_ptr0': 'buf358',
                            'out_ptr2': 'buf366',
                            'out_ptr4': 'buf361',
                            'out_ptr5': 'buf369',
                            'xnumel': '96',
                            'r0_numel': '25088'},
 'original_stores': [{'parameter': 'out_ptr0',
                      'launch_arg': 'buf358',
                      'value': 'tmp10',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr2',
                      'launch_arg': 'buf366',
                      'value': 'tmp10',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr4',
                      'launch_arg': 'buf361',
                      'value': 'tmp27',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'buf369',
                      'value': 'tmp29',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf362',
                      'value': 'tmp61',
                      'layout': 'nchw',
                      'shape': (8, 96, 56, 56),
                      'stride': (301056, 3136, 56, 1)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf370',
                      'value': 'tmp64',
                      'layout': 'nchw',
                      'shape': (8, 96, 56, 56),
                      'stride': (301056, 3136, 56, 1)}],
 'input_names': ['unsqueeze_930',
                 'unsqueeze_942',
                 'relu_1',
                 'buf345',
                 'buf352',
                 'buf356',
                 'buf362',
                 'buf370',
                 'squeeze_10',
                 'squeeze_7',
                 'primals_24',
                 'primals_18'],
 'output_names': ['buf358', 'buf366', 'buf361', 'buf369', 'buf362', 'buf370'],
 'mutated_inputs': ['buf362', 'buf370'],
 'shape': (8, 96, 56, 56),
 'xnumel': 96,
 'r0_numel': 25088,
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
    size_hints={'x': 128, 'r0_': 32768},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_12', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 20, 'num_store': 6, 'num_reduction': 4, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_12(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, out_ptr2, out_ptr4, out_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 96
    r0_numel = 25088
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
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 3136)
        r0_2 = r0_index // 3136
        tmp0 = tl.load(in_ptr0 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr1 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp4 = tl.load(in_ptr2 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp6 = tl.load(in_ptr3 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp12 = tl.load(in_out_ptr0 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp19 = tl.load(in_out_ptr1 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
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
    tmp10 = tl.sum(_tmp10, 1)[:, None]
    tmp17 = tl.sum(_tmp17, 1)[:, None]
    tmp24 = tl.sum(_tmp24, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp10, xmask)
    tl.store(out_ptr2 + (x0), tmp10, xmask)
    tmp26 = tl.load(in_ptr6 + (x0), xmask)
    tmp28 = tl.load(in_ptr7 + (x0), xmask)
    tmp27 = tmp17 * tmp26
    tmp29 = tmp24 * tmp28
    tl.store(out_ptr4 + (x0), tmp27, xmask)
    tl.store(out_ptr5 + (x0), tmp29, xmask)
    tmp43 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp53 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp59 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp62 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 3136)
        r0_2 = r0_index // 3136
        tmp30 = tl.load(in_ptr0 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp33 = tl.load(in_ptr1 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp34 = tl.load(in_ptr2 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp36 = tl.load(in_ptr3 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp39 = tl.load(in_out_ptr0 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp50 = tl.load(in_out_ptr1 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp31 = tl.full([1, 1], 0.0, tl.float32)
        tmp32 = tmp30 <= tmp31
        tmp35 = tmp33 + tmp34
        tmp37 = tmp35 + tmp36
        tmp38 = tl.where(tmp32, tmp31, tmp37)
        tmp40 = tmp39 - tmp13
        tmp41 = tl.full([1, 1], 3.985969387755102e-05, tl.float32)
        tmp42 = tmp17 * tmp41
        tmp44 = tmp43 * tmp43
        tmp45 = tmp42 * tmp44
        tmp46 = tmp40 * tmp45
        tmp47 = tmp38 - tmp46
        tmp48 = tmp10 * tmp41
        tmp49 = tmp47 - tmp48
        tmp51 = tmp50 - tmp20
        tmp52 = tmp24 * tmp41
        tmp54 = tmp53 * tmp53
        tmp55 = tmp52 * tmp54
        tmp56 = tmp51 * tmp55
        tmp57 = tmp38 - tmp56
        tmp58 = tmp57 - tmp48
        tmp60 = tmp43 * tmp59
        tmp61 = tmp49 * tmp60
        tmp63 = tmp53 * tmp62
        tmp64 = tmp58 * tmp63
        tl.store(in_out_ptr0 + (r0_1 + 3136*x0 + 301056*r0_2), tmp61, r0_mask & xmask)
        tl.store(in_out_ptr1 + (r0_1 + 3136*x0 + 301056*r0_2), tmp64, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%relu_1 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=relu_1]
%getitem_236 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=getitem_236]
%getitem_239 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=getitem_239]
%mul_938 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=mul_938]
%convolution_3 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=convolution_3]
%unsqueeze_930 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_930]
%convolution_2 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=convolution_2]
%unsqueeze_942 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_942]
%sum_117 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=sum_117]
%squeeze_10 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=squeeze_10]
%sum_119 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=sum_119]
%squeeze_7 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=squeeze_7]
%sum_116 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=sum_116]
%sum_118 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=sum_118]
%sub_292 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=sub_292]
%primals_24 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_24]
%sub_296 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=sub_296]
%primals_18 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_18]
%full_default : Tensor "f32[][]npu:0"[num_users=22] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
%add_379 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_236, %getitem_239), kwargs = {})
%add_380 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_379, %mul_938), kwargs = {})
%le_20 : Tensor "b8[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_1, 0), kwargs = {})
%where_20 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=6] = call_function[target=torch.ops.aten.where.self](args = (%le_20, %full_default, %add_380), kwargs = {})
%sum_116 : Tensor "f32[96][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_20, [0, 2, 3]), kwargs = {})
%sub_289 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_3, %unsqueeze_930), kwargs = {})
%mul_940 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_20, %sub_289), kwargs = {})
%sum_117 : Tensor "f32[96][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_940, [0, 2, 3]), kwargs = {})
%mul_941 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_116, 3.985969387755102e-05), kwargs = {})
%unsqueeze_931 : Tensor "f32[1, 96][96, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_941, 0), kwargs = {})
%unsqueeze_932 : Tensor "f32[1, 96, 1][96, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_931, 2), kwargs = {})
%unsqueeze_933 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_932, 3), kwargs = {})
%mul_942 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_117, 3.985969387755102e-05), kwargs = {})
%mul_943 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_10, %squeeze_10), kwargs = {})
%mul_944 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_942, %mul_943), kwargs = {})
%unsqueeze_934 : Tensor "f32[1, 96][96, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_944, 0), kwargs = {})
%unsqueeze_935 : Tensor "f32[1, 96, 1][96, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_934, 2), kwargs = {})
%unsqueeze_936 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_935, 3), kwargs = {})
%mul_945 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_10, %primals_24), kwargs = {})
%unsqueeze_937 : Tensor "f32[1, 96][96, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_945, 0), kwargs = {})
%unsqueeze_938 : Tensor "f32[1, 96, 1][96, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_937, 2), kwargs = {})
%unsqueeze_939 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_938, 3), kwargs = {})
%mul_946 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_289, %unsqueeze_936), kwargs = {})
%sub_291 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_20, %mul_946), kwargs = {})
%sub_292 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_291, %unsqueeze_933), kwargs = {})
%mul_947 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_292, %unsqueeze_939), kwargs = {})
%mul_948 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_117, %squeeze_10), kwargs = {})
%convolution_backward_40 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_947, %relu, %primals_20, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_118 : Tensor "f32[96][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_20, [0, 2, 3]), kwargs = {})
%sub_293 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %unsqueeze_942), kwargs = {})
%mul_949 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_20, %sub_293), kwargs = {})
%sum_119 : Tensor "f32[96][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_949, [0, 2, 3]), kwargs = {})
%mul_950 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_118, 3.985969387755102e-05), kwargs = {})
%unsqueeze_943 : Tensor "f32[1, 96][96, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_950, 0), kwargs = {})
%unsqueeze_944 : Tensor "f32[1, 96, 1][96, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_943, 2), kwargs = {})
%unsqueeze_945 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_944, 3), kwargs = {})
%mul_951 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_119, 3.985969387755102e-05), kwargs = {})
%mul_952 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_7, %squeeze_7), kwargs = {})
%mul_953 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_951, %mul_952), kwargs = {})
%unsqueeze_946 : Tensor "f32[1, 96][96, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_953, 0), kwargs = {})
%unsqueeze_947 : Tensor "f32[1, 96, 1][96, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_946, 2), kwargs = {})
%unsqueeze_948 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_947, 3), kwargs = {})
%mul_954 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_7, %primals_18), kwargs = {})
%unsqueeze_949 : Tensor "f32[1, 96][96, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_954, 0), kwargs = {})
%unsqueeze_950 : Tensor "f32[1, 96, 1][96, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_949, 2), kwargs = {})
%unsqueeze_951 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_950, 3), kwargs = {})
%mul_955 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_293, %unsqueeze_948), kwargs = {})
%sub_295 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_20, %mul_955), kwargs = {})
%sub_296 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_295, %unsqueeze_945), kwargs = {})
%mul_956 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_296, %unsqueeze_951), kwargs = {})
%mul_957 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_119, %squeeze_7), kwargs = {})
%convolution_backward_41 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_956, %relu, %primals_14, [0], [2, 2], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
return %sum_116,%sum_117,%sum_118,%sum_119,%mul_948,%mul_957,%sub_292,%sub_296,%buf362,%buf370'''

INPUT_SPECS = [{'name': 'unsqueeze_930',
  'original_parameter': 'in_ptr4',
  'shape': (1, 96, 1, 1),
  'stride': (96, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_942',
  'original_parameter': 'in_ptr5',
  'shape': (1, 96, 1, 1),
  'stride': (96, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_1',
  'original_parameter': 'in_ptr0',
  'shape': (8, 96, 56, 56),
  'stride': (301056, 3136, 56, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf345',
  'original_parameter': 'in_ptr1',
  'shape': (8, 96, 56, 56),
  'stride': (301056, 3136, 56, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf352',
  'original_parameter': 'in_ptr2',
  'shape': (8, 96, 56, 56),
  'stride': (301056, 3136, 56, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf356',
  'original_parameter': 'in_ptr3',
  'shape': (8, 96, 56, 56),
  'stride': (301056, 3136, 56, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf362',
  'original_parameter': 'in_out_ptr0',
  'shape': (8, 96, 56, 56),
  'stride': (301056, 3136, 56, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf370',
  'original_parameter': 'in_out_ptr1',
  'shape': (8, 96, 56, 56),
  'stride': (301056, 3136, 56, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_10',
  'original_parameter': 'in_ptr6',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_7',
  'original_parameter': 'in_ptr7',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_24',
  'original_parameter': 'in_ptr8',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_18',
  'original_parameter': 'in_ptr9',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(unsqueeze_930, unsqueeze_942, relu_1, buf345, buf352, buf356, buf362, buf370, squeeze_10, squeeze_7, primals_24, primals_18):
    tmp13 = unsqueeze_930.reshape(1, 96, 1, 1)
    tmp20 = unsqueeze_942.reshape(1, 96, 1, 1)
    tmp0 = relu_1
    tmp3 = buf345
    tmp4 = buf352
    tmp6 = buf356
    tmp12 = buf362
    tmp19 = buf370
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
    tmp10 = torch.sum(_tmp10, dim=(0, 2, 3), keepdim=True)
    tmp17 = torch.sum(_tmp17, dim=(0, 2, 3), keepdim=True)
    tmp24 = torch.sum(_tmp24, dim=(0, 2, 3), keepdim=True)
    tmp26 = squeeze_10.reshape(1, 96, 1, 1)
    tmp28 = squeeze_7.reshape(1, 96, 1, 1)
    tmp27 = (tmp17 * tmp26)
    tmp29 = (tmp24 * tmp28)
    tmp43 = squeeze_10.reshape(1, 96, 1, 1)
    tmp53 = squeeze_7.reshape(1, 96, 1, 1)
    tmp59 = primals_24.reshape(1, 96, 1, 1)
    tmp62 = primals_18.reshape(1, 96, 1, 1)
    tmp30 = relu_1
    tmp33 = buf345
    tmp34 = buf352
    tmp36 = buf356
    tmp39 = buf362
    tmp50 = buf370
    tmp31 = 0.0
    tmp32 = (tmp30 <= tmp31)
    tmp35 = (tmp33 + tmp34)
    tmp37 = (tmp35 + tmp36)
    tmp38 = torch.where(tmp32, tmp31, tmp37)
    tmp40 = (tmp39 - tmp13)
    tmp41 = 3.985969387755102e-05
    tmp42 = (tmp17 * tmp41)
    tmp44 = (tmp43 * tmp43)
    tmp45 = (tmp42 * tmp44)
    tmp46 = (tmp40 * tmp45)
    tmp47 = (tmp38 - tmp46)
    tmp48 = (tmp10 * tmp41)
    tmp49 = (tmp47 - tmp48)
    tmp51 = (tmp50 - tmp20)
    tmp52 = (tmp24 * tmp41)
    tmp54 = (tmp53 * tmp53)
    tmp55 = (tmp52 * tmp54)
    tmp56 = (tmp51 * tmp55)
    tmp57 = (tmp38 - tmp56)
    tmp58 = (tmp57 - tmp48)
    tmp60 = (tmp43 * tmp59)
    tmp61 = (tmp49 * tmp60)
    tmp63 = (tmp53 * tmp62)
    tmp64 = (tmp58 * tmp63)
    buf362.copy_(tmp61.reshape((8, 96, 56, 56)))
    buf370.copy_(tmp64.reshape((8, 96, 56, 56)))
    output_0 = tmp10.reshape(-1).as_strided((96,), (1,))
    output_1 = tmp10.reshape(-1).clone().as_strided((96,), (1,))
    output_2 = tmp27.reshape(-1).as_strided((96,), (1,))
    output_3 = tmp29.reshape(-1).as_strided((96,), (1,))
    output_4 = buf362
    output_5 = buf370
    return (output_0, output_1, output_2, output_3, output_4, output_5,)

def make_inputs(device):
    unsqueeze_930 = _tensor((1, 96, 1, 1), (96, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_942 = _tensor((1, 96, 1, 1), (96, 1, 1, 1), torch.float32, device, fill='normal')
    relu_1 = _tensor((8, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, device, fill='normal')
    relu_1.clamp_min_(0.0)
    buf345 = _tensor((8, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, device, fill='normal')
    buf352 = _tensor((8, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, device, fill='normal')
    buf356 = _tensor((8, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, device, fill='normal')
    buf362 = _tensor((8, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, device, fill='normal')
    buf370 = _tensor((8, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, device, fill='normal')
    squeeze_10 = _tensor((96,), (1,), torch.float32, device, fill='positive')
    squeeze_7 = _tensor((96,), (1,), torch.float32, device, fill='positive')
    primals_24 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_18 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    return (unsqueeze_930, unsqueeze_942, relu_1, buf345, buf352, buf356, buf362, buf370, squeeze_10, squeeze_7, primals_24, primals_18,)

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
