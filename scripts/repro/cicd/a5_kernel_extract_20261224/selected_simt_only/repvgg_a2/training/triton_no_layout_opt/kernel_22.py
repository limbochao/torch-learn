"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused_add_native_batch_norm_backward_threshold_backward_7',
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
                     'split_blocks': [8],
                     'R0_BLOCK': 256,
                     'num_warps': 8,
                     'num_stages': 2,
                     'configs_hash': 'ee72ec874c51852e172d63a442fdced2ba056155d79acbe31af955c1fd00610e',
                     'found_by_coordesc': False,
                     'time_taken_ms': 0,
                     'triton_cache_hash': 'H6NZ3XKFYHFC7562F6VY7OTDPQKLEV663AUROKAVMJ7QNILROHWA'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/ea/ceanwpz2oaoitw44unzlgnubjzii43ier7bvrimfmsvawjqhjilc.py',
 'wrapper_sha256': '9440baa2cdc632b1f9166573481577b491d939330bc0a0b31d53913e3a9cd0fc',
 'dsl_sha256': 'f2688280073fede8887ca528e6a5fe57a11b32c35ee63efc758d06d64a4e8d5f',
 'original_launch': 'triton_red_fused_add_native_batch_norm_backward_threshold_backward_7.run(buf271, '
                    'buf278, relu_6, buf260, buf267, unsqueeze_762, unsqueeze_774, relu_5, unsqueeze_786, '
                    'squeeze_52, squeeze_49, squeeze_46, primals_104, primals_98, primals_92, buf269, '
                    'buf276, buf283, buf272, buf279, buf286, buf285, 192, 6272, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf271',
                            'in_out_ptr1': 'buf278',
                            'in_ptr0': 'relu_6',
                            'in_ptr1': 'buf260',
                            'in_ptr2': 'buf267',
                            'in_ptr3': 'unsqueeze_762',
                            'in_ptr4': 'unsqueeze_774',
                            'in_ptr5': 'relu_5',
                            'in_ptr6': 'unsqueeze_786',
                            'in_ptr7': 'squeeze_52',
                            'in_ptr8': 'squeeze_49',
                            'in_ptr9': 'squeeze_46',
                            'in_ptr10': 'primals_104',
                            'in_ptr11': 'primals_98',
                            'in_ptr12': 'primals_92',
                            'out_ptr0': 'buf269',
                            'out_ptr2': 'buf276',
                            'out_ptr4': 'buf283',
                            'out_ptr6': 'buf272',
                            'out_ptr7': 'buf279',
                            'out_ptr8': 'buf286',
                            'out_ptr9': 'buf285',
                            'xnumel': '192',
                            'r0_numel': '6272'},
 'original_stores': [{'parameter': 'out_ptr0',
                      'launch_arg': 'buf269',
                      'value': 'tmp8',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr2',
                      'launch_arg': 'buf276',
                      'value': 'tmp8',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr4',
                      'launch_arg': 'buf283',
                      'value': 'tmp8',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr6',
                      'launch_arg': 'buf272',
                      'value': 'tmp32',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr7',
                      'launch_arg': 'buf279',
                      'value': 'tmp34',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr8',
                      'launch_arg': 'buf286',
                      'value': 'tmp36',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf271',
                      'value': 'tmp57',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf278',
                      'value': 'tmp69',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)},
                     {'parameter': 'out_ptr9',
                      'launch_arg': 'buf285',
                      'value': 'tmp81',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)}],
 'input_names': ['unsqueeze_762',
                 'unsqueeze_774',
                 'unsqueeze_786',
                 'relu_6',
                 'buf260',
                 'buf267',
                 'buf271',
                 'buf278',
                 'relu_5',
                 'squeeze_52',
                 'squeeze_49',
                 'squeeze_46',
                 'primals_104',
                 'primals_98',
                 'primals_92'],
 'output_names': ['buf269', 'buf276', 'buf283', 'buf272', 'buf279', 'buf286', 'buf271', 'buf278', 'buf285'],
 'mutated_inputs': ['buf271', 'buf278'],
 'shape': (8, 192, 28, 28),
 'xnumel': 192,
 'r0_numel': 6272,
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
    size_hints={'x': 256, 'r0_': 8192},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'out_ptr7': '*fp32', 'out_ptr8': '*fp32', 'out_ptr9': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_native_batch_norm_backward_threshold_backward_7', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 24, 'num_store': 9, 'num_reduction': 6, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused_add_native_batch_norm_backward_threshold_backward_7(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, out_ptr0, out_ptr2, out_ptr4, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 192
    r0_numel = 6272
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
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp0 = tl.load(in_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp4 = tl.load(in_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp10 = tl.load(in_out_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp17 = tl.load(in_out_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp24 = tl.load(in_ptr5 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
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
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp37 = tl.load(in_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp40 = tl.load(in_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp41 = tl.load(in_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp44 = tl.load(in_out_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp58 = tl.load(in_out_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp70 = tl.load(in_ptr5 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp38 = tl.full([1, 1], 0.0, tl.float32)
        tmp39 = tmp37 <= tmp38
        tmp42 = tmp40 + tmp41
        tmp43 = tl.where(tmp39, tmp38, tmp42)
        tmp45 = tmp44 - tmp11
        tmp46 = tl.full([1, 1], 0.00015943877551020407, tl.float32)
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
        tl.store(in_out_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), tmp57, r0_mask & xmask)
        tl.store(in_out_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), tmp69, r0_mask & xmask)
        tl.store(out_ptr9 + (r0_1 + 784*x0 + 150528*r0_2), tmp81, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%relu_6 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=relu_6]
%getitem_206 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=getitem_206]
%getitem_209 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=getitem_209]
%convolution_13 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=convolution_13]
%unsqueeze_762 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_762]
%convolution_12 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=convolution_12]
%unsqueeze_774 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_774]
%relu_5 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=relu_5]
%unsqueeze_786 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_786]
%sum_89 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_89]
%squeeze_52 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_52]
%sum_91 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_91]
%squeeze_49 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_49]
%sum_93 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_93]
%squeeze_46 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_46]
%sum_88 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_88]
%primals_104 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_104]
%sum_90 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_90]
%primals_98 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_98]
%sum_92 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_92]
%primals_92 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_92]
%full_default : Tensor "f32[][]npu:0"[num_users=22] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
%add_371 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_206, %getitem_209), kwargs = {})
%le_15 : Tensor "b8[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_6, 0), kwargs = {})
%where_15 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=9] = call_function[target=torch.ops.aten.where.self](args = (%le_15, %full_default, %add_371), kwargs = {})
%sum_88 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_15, [0, 2, 3]), kwargs = {})
%sub_233 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_13, %unsqueeze_762), kwargs = {})
%mul_814 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_15, %sub_233), kwargs = {})
%sum_89 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_814, [0, 2, 3]), kwargs = {})
%mul_815 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_88, 0.00015943877551020407), kwargs = {})
%unsqueeze_763 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_815, 0), kwargs = {})
%unsqueeze_764 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_763, 2), kwargs = {})
%unsqueeze_765 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_764, 3), kwargs = {})
%mul_816 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_89, 0.00015943877551020407), kwargs = {})
%mul_817 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_52, %squeeze_52), kwargs = {})
%mul_818 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_816, %mul_817), kwargs = {})
%unsqueeze_766 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_818, 0), kwargs = {})
%unsqueeze_767 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_766, 2), kwargs = {})
%unsqueeze_768 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_767, 3), kwargs = {})
%mul_819 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_52, %primals_104), kwargs = {})
%unsqueeze_769 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_819, 0), kwargs = {})
%unsqueeze_770 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_769, 2), kwargs = {})
%unsqueeze_771 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_770, 3), kwargs = {})
%mul_820 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_233, %unsqueeze_768), kwargs = {})
%sub_235 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_15, %mul_820), kwargs = {})
%sub_236 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_235, %unsqueeze_765), kwargs = {})
%mul_821 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_236, %unsqueeze_771), kwargs = {})
%mul_822 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_89, %squeeze_52), kwargs = {})
%sum_90 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_15, [0, 2, 3]), kwargs = {})
%sub_237 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_12, %unsqueeze_774), kwargs = {})
%mul_823 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_15, %sub_237), kwargs = {})
%sum_91 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_823, [0, 2, 3]), kwargs = {})
%mul_824 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_90, 0.00015943877551020407), kwargs = {})
%unsqueeze_775 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_824, 0), kwargs = {})
%unsqueeze_776 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_775, 2), kwargs = {})
%unsqueeze_777 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_776, 3), kwargs = {})
%mul_825 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_91, 0.00015943877551020407), kwargs = {})
%mul_826 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_49, %squeeze_49), kwargs = {})
%mul_827 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_825, %mul_826), kwargs = {})
%unsqueeze_778 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_827, 0), kwargs = {})
%unsqueeze_779 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_778, 2), kwargs = {})
%unsqueeze_780 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_779, 3), kwargs = {})
%mul_828 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_49, %primals_98), kwargs = {})
%unsqueeze_781 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_828, 0), kwargs = {})
%unsqueeze_782 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_781, 2), kwargs = {})
%unsqueeze_783 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_782, 3), kwargs = {})
%mul_829 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_237, %unsqueeze_780), kwargs = {})
%sub_239 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_15, %mul_829), kwargs = {})
%sub_240 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_239, %unsqueeze_777), kwargs = {})
%mul_830 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_240, %unsqueeze_783), kwargs = {})
%mul_831 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_91, %squeeze_49), kwargs = {})
%sum_92 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_15, [0, 2, 3]), kwargs = {})
%sub_241 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_5, %unsqueeze_786), kwargs = {})
%mul_832 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_15, %sub_241), kwargs = {})
%sum_93 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_832, [0, 2, 3]), kwargs = {})
%mul_833 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_92, 0.00015943877551020407), kwargs = {})
%unsqueeze_787 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_833, 0), kwargs = {})
%unsqueeze_788 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_787, 2), kwargs = {})
%unsqueeze_789 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_788, 3), kwargs = {})
%mul_834 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_93, 0.00015943877551020407), kwargs = {})
%mul_835 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_46, %squeeze_46), kwargs = {})
%mul_836 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_834, %mul_835), kwargs = {})
%unsqueeze_790 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_836, 0), kwargs = {})
%unsqueeze_791 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_790, 2), kwargs = {})
%unsqueeze_792 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_791, 3), kwargs = {})
%mul_837 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_46, %primals_92), kwargs = {})
%unsqueeze_793 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_837, 0), kwargs = {})
%unsqueeze_794 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_793, 2), kwargs = {})
%unsqueeze_795 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_794, 3), kwargs = {})
%mul_838 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_241, %unsqueeze_792), kwargs = {})
%sub_243 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_15, %mul_838), kwargs = {})
%sub_244 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_243, %unsqueeze_789), kwargs = {})
%mul_839 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_244, %unsqueeze_795), kwargs = {})
%mul_840 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_93, %squeeze_46), kwargs = {})
return %sum_88,%sum_89,%sum_90,%sum_91,%sum_92,%sum_93,%mul_822,%mul_831,%mul_840,%mul_821,%mul_830,%mul_839'''

INPUT_SPECS = [{'name': 'unsqueeze_762',
  'original_parameter': 'in_ptr3',
  'shape': (1, 192, 1, 1),
  'stride': (192, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_774',
  'original_parameter': 'in_ptr4',
  'shape': (1, 192, 1, 1),
  'stride': (192, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_786',
  'original_parameter': 'in_ptr6',
  'shape': (1, 192, 1, 1),
  'stride': (192, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_6',
  'original_parameter': 'in_ptr0',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf260',
  'original_parameter': 'in_ptr1',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf267',
  'original_parameter': 'in_ptr2',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf271',
  'original_parameter': 'in_out_ptr0',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf278',
  'original_parameter': 'in_out_ptr1',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_5',
  'original_parameter': 'in_ptr5',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_52',
  'original_parameter': 'in_ptr7',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_49',
  'original_parameter': 'in_ptr8',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_46',
  'original_parameter': 'in_ptr9',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_104',
  'original_parameter': 'in_ptr10',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_98',
  'original_parameter': 'in_ptr11',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_92',
  'original_parameter': 'in_ptr12',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(unsqueeze_762, unsqueeze_774, unsqueeze_786, relu_6, buf260, buf267, buf271, buf278, relu_5, squeeze_52, squeeze_49, squeeze_46, primals_104, primals_98, primals_92):
    tmp11 = unsqueeze_762.reshape(1, 192, 1, 1)
    tmp18 = unsqueeze_774.reshape(1, 192, 1, 1)
    tmp25 = unsqueeze_786.reshape(1, 192, 1, 1)
    tmp0 = relu_6
    tmp3 = buf260
    tmp4 = buf267
    tmp10 = buf271
    tmp17 = buf278
    tmp24 = relu_5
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
    tmp31 = squeeze_52.reshape(1, 192, 1, 1)
    tmp33 = squeeze_49.reshape(1, 192, 1, 1)
    tmp35 = squeeze_46.reshape(1, 192, 1, 1)
    tmp32 = (tmp15 * tmp31)
    tmp34 = (tmp22 * tmp33)
    tmp36 = (tmp29 * tmp35)
    tmp48 = squeeze_52.reshape(1, 192, 1, 1)
    tmp55 = primals_104.reshape(1, 192, 1, 1)
    tmp61 = squeeze_49.reshape(1, 192, 1, 1)
    tmp67 = primals_98.reshape(1, 192, 1, 1)
    tmp73 = squeeze_46.reshape(1, 192, 1, 1)
    tmp79 = primals_92.reshape(1, 192, 1, 1)
    tmp37 = relu_6
    tmp40 = buf260
    tmp41 = buf267
    tmp44 = buf271
    tmp58 = buf278
    tmp70 = relu_5
    tmp38 = 0.0
    tmp39 = (tmp37 <= tmp38)
    tmp42 = (tmp40 + tmp41)
    tmp43 = torch.where(tmp39, tmp38, tmp42)
    tmp45 = (tmp44 - tmp11)
    tmp46 = 0.00015943877551020407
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
    buf271.copy_(tmp57.reshape((8, 192, 28, 28)))
    buf278.copy_(tmp69.reshape((8, 192, 28, 28)))
    output_0 = tmp8.reshape(-1).as_strided((192,), (1,))
    output_1 = tmp8.reshape(-1).clone().as_strided((192,), (1,))
    output_2 = tmp8.reshape(-1).clone().as_strided((192,), (1,))
    output_3 = tmp32.reshape(-1).as_strided((192,), (1,))
    output_4 = tmp34.reshape(-1).as_strided((192,), (1,))
    output_5 = tmp36.reshape(-1).as_strided((192,), (1,))
    output_6 = buf271
    output_7 = buf278
    output_8 = tmp81.reshape(-1).as_strided((8, 192, 28, 28), (150528, 784, 28, 1))
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6, output_7, output_8,)

def make_inputs(device):
    unsqueeze_762 = _tensor((1, 192, 1, 1), (192, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_774 = _tensor((1, 192, 1, 1), (192, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_786 = _tensor((1, 192, 1, 1), (192, 1, 1, 1), torch.float32, device, fill='normal')
    relu_6 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    relu_6.clamp_min_(0.0)
    buf260 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf267 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf271 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf278 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    relu_5 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    relu_5.clamp_min_(0.0)
    squeeze_52 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    squeeze_49 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    squeeze_46 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    primals_104 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_98 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_92 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    return (unsqueeze_762, unsqueeze_774, unsqueeze_786, relu_6, buf260, buf267, buf271, buf278, relu_5, squeeze_52, squeeze_49, squeeze_46, primals_104, primals_98, primals_92,)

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
