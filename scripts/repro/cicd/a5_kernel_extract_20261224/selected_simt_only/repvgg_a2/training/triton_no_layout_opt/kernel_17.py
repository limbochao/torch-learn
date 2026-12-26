"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_8',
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
                     'triton_cache_hash': '6ZCNB2W3BRZGGZOFFCEKYFTYVAFWSCVAF3HDU2DPROHK3VGB24JA'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/ea/ceanwpz2oaoitw44unzlgnubjzii43ier7bvrimfmsvawjqhjilc.py',
 'wrapper_sha256': '9440baa2cdc632b1f9166573481577b491d939330bc0a0b31d53913e3a9cd0fc',
 'dsl_sha256': '11a32e39ecafe0a439a8fdc7eac28b2e373b216483207721a63978d234f2d91d',
 'original_launch': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_8.run(buf291, '
                    'buf299, relu_5, buf274, buf281, buf285, unsqueeze_798, unsqueeze_810, relu_4, '
                    'unsqueeze_822, squeeze_43, squeeze_40, squeeze_37, primals_87, primals_81, buf287, '
                    'buf295, buf303, buf290, buf298, buf306, buf305, 192, 6272, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf291',
                            'in_out_ptr1': 'buf299',
                            'in_ptr0': 'relu_5',
                            'in_ptr1': 'buf274',
                            'in_ptr2': 'buf281',
                            'in_ptr3': 'buf285',
                            'in_ptr4': 'unsqueeze_798',
                            'in_ptr5': 'unsqueeze_810',
                            'in_ptr6': 'relu_4',
                            'in_ptr7': 'unsqueeze_822',
                            'in_ptr8': 'squeeze_43',
                            'in_ptr9': 'squeeze_40',
                            'in_ptr10': 'squeeze_37',
                            'in_ptr11': 'primals_87',
                            'in_ptr12': 'primals_81',
                            'out_ptr0': 'buf287',
                            'out_ptr2': 'buf295',
                            'out_ptr4': 'buf303',
                            'out_ptr6': 'buf290',
                            'out_ptr7': 'buf298',
                            'out_ptr8': 'buf306',
                            'out_ptr9': 'buf305',
                            'xnumel': '192',
                            'r0_numel': '6272'},
 'original_stores': [{'parameter': 'out_ptr0',
                      'launch_arg': 'buf287',
                      'value': 'tmp10',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr2',
                      'launch_arg': 'buf295',
                      'value': 'tmp10',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr4',
                      'launch_arg': 'buf303',
                      'value': 'tmp10',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr6',
                      'launch_arg': 'buf290',
                      'value': 'tmp34',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr7',
                      'launch_arg': 'buf298',
                      'value': 'tmp36',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr8',
                      'launch_arg': 'buf306',
                      'value': 'tmp38',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr9',
                      'launch_arg': 'buf305',
                      'value': 'tmp76',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)},
                     {'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf291',
                      'value': 'tmp79',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf299',
                      'value': 'tmp82',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)}],
 'input_names': ['unsqueeze_798',
                 'unsqueeze_810',
                 'unsqueeze_822',
                 'relu_5',
                 'buf274',
                 'buf281',
                 'buf285',
                 'buf291',
                 'buf299',
                 'relu_4',
                 'squeeze_43',
                 'squeeze_40',
                 'squeeze_37',
                 'primals_87',
                 'primals_81'],
 'output_names': ['buf287', 'buf295', 'buf303', 'buf290', 'buf298', 'buf306', 'buf305', 'buf291', 'buf299'],
 'mutated_inputs': ['buf291', 'buf299'],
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_8', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 25, 'num_store': 9, 'num_reduction': 6, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_8(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, out_ptr0, out_ptr2, out_ptr4, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp0 = tl.load(in_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp4 = tl.load(in_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp6 = tl.load(in_ptr3 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp12 = tl.load(in_out_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp19 = tl.load(in_out_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr6 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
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
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp39 = tl.load(in_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp42 = tl.load(in_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp43 = tl.load(in_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp45 = tl.load(in_ptr3 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp48 = tl.load(in_out_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp59 = tl.load(in_out_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp68 = tl.load(in_ptr6 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp40 = tl.full([1, 1], 0.0, tl.float32)
        tmp41 = tmp39 <= tmp40
        tmp44 = tmp42 + tmp43
        tmp46 = tmp44 + tmp45
        tmp47 = tl.where(tmp41, tmp40, tmp46)
        tmp49 = tmp48 - tmp13
        tmp50 = tl.full([1, 1], 0.00015943877551020407, tl.float32)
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
        tl.store(out_ptr9 + (r0_1 + 784*x0 + 150528*r0_2), tmp76, r0_mask & xmask)
        tl.store(in_out_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), tmp79, r0_mask & xmask)
        tl.store(in_out_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), tmp82, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%relu_5 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=relu_5]
%getitem_212 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=getitem_212]
%getitem_215 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=getitem_215]
%mul_839 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=mul_839]
%convolution_11 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=convolution_11]
%unsqueeze_798 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_798]
%convolution_10 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=convolution_10]
%unsqueeze_810 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_810]
%relu_4 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=relu_4]
%unsqueeze_822 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_822]
%sum_95 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_95]
%squeeze_43 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_43]
%sum_97 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_97]
%squeeze_40 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_40]
%sum_99 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_99]
%squeeze_37 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_37]
%sum_94 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_94]
%sum_96 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_96]
%sum_98 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_98]
%sub_248 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=sub_248]
%primals_87 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_87]
%sub_252 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=sub_252]
%primals_81 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_81]
%full_default : Tensor "f32[][]npu:0"[num_users=22] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
%add_372 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_212, %getitem_215), kwargs = {})
%add_373 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_372, %mul_839), kwargs = {})
%le_16 : Tensor "b8[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_5, 0), kwargs = {})
%where_16 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=9] = call_function[target=torch.ops.aten.where.self](args = (%le_16, %full_default, %add_373), kwargs = {})
%sum_94 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_16, [0, 2, 3]), kwargs = {})
%sub_245 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_798), kwargs = {})
%mul_841 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_16, %sub_245), kwargs = {})
%sum_95 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_841, [0, 2, 3]), kwargs = {})
%mul_842 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_94, 0.00015943877551020407), kwargs = {})
%unsqueeze_799 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_842, 0), kwargs = {})
%unsqueeze_800 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_799, 2), kwargs = {})
%unsqueeze_801 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_800, 3), kwargs = {})
%mul_843 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_95, 0.00015943877551020407), kwargs = {})
%mul_844 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_43, %squeeze_43), kwargs = {})
%mul_845 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_843, %mul_844), kwargs = {})
%unsqueeze_802 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_845, 0), kwargs = {})
%unsqueeze_803 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_802, 2), kwargs = {})
%unsqueeze_804 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_803, 3), kwargs = {})
%mul_846 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_43, %primals_87), kwargs = {})
%unsqueeze_805 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_846, 0), kwargs = {})
%unsqueeze_806 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_805, 2), kwargs = {})
%unsqueeze_807 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_806, 3), kwargs = {})
%mul_847 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_245, %unsqueeze_804), kwargs = {})
%sub_247 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_16, %mul_847), kwargs = {})
%sub_248 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_247, %unsqueeze_801), kwargs = {})
%mul_848 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_248, %unsqueeze_807), kwargs = {})
%mul_849 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_95, %squeeze_43), kwargs = {})
%convolution_backward_32 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_848, %relu_4, %primals_83, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_96 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_16, [0, 2, 3]), kwargs = {})
%sub_249 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_10, %unsqueeze_810), kwargs = {})
%mul_850 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_16, %sub_249), kwargs = {})
%sum_97 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_850, [0, 2, 3]), kwargs = {})
%mul_851 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_96, 0.00015943877551020407), kwargs = {})
%unsqueeze_811 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_851, 0), kwargs = {})
%unsqueeze_812 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_811, 2), kwargs = {})
%unsqueeze_813 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_812, 3), kwargs = {})
%mul_852 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_97, 0.00015943877551020407), kwargs = {})
%mul_853 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_40, %squeeze_40), kwargs = {})
%mul_854 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_852, %mul_853), kwargs = {})
%unsqueeze_814 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_854, 0), kwargs = {})
%unsqueeze_815 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_814, 2), kwargs = {})
%unsqueeze_816 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_815, 3), kwargs = {})
%mul_855 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_40, %primals_81), kwargs = {})
%unsqueeze_817 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_855, 0), kwargs = {})
%unsqueeze_818 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_817, 2), kwargs = {})
%unsqueeze_819 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_818, 3), kwargs = {})
%mul_856 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_249, %unsqueeze_816), kwargs = {})
%sub_251 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_16, %mul_856), kwargs = {})
%sub_252 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_251, %unsqueeze_813), kwargs = {})
%mul_857 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_252, %unsqueeze_819), kwargs = {})
%mul_858 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_97, %squeeze_40), kwargs = {})
%convolution_backward_33 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_857, %relu_4, %primals_77, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_98 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_16, [0, 2, 3]), kwargs = {})
%sub_253 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_4, %unsqueeze_822), kwargs = {})
%mul_859 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_16, %sub_253), kwargs = {})
%sum_99 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_859, [0, 2, 3]), kwargs = {})
%mul_860 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_98, 0.00015943877551020407), kwargs = {})
%unsqueeze_823 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_860, 0), kwargs = {})
%unsqueeze_824 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_823, 2), kwargs = {})
%unsqueeze_825 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_824, 3), kwargs = {})
%mul_861 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_99, 0.00015943877551020407), kwargs = {})
%mul_862 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_37, %squeeze_37), kwargs = {})
%mul_863 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_861, %mul_862), kwargs = {})
%unsqueeze_826 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_863, 0), kwargs = {})
%unsqueeze_827 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_826, 2), kwargs = {})
%unsqueeze_828 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_827, 3), kwargs = {})
%mul_865 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_253, %unsqueeze_828), kwargs = {})
%sub_255 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_16, %mul_865), kwargs = {})
%sub_256 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_255, %unsqueeze_825), kwargs = {})
%mul_867 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_99, %squeeze_37), kwargs = {})
return %sum_94,%sum_95,%sum_96,%sum_97,%sum_98,%sum_99,%mul_849,%mul_858,%mul_867,%sub_248,%sub_252,%sub_256,%buf291,%buf299'''

INPUT_SPECS = [{'name': 'unsqueeze_798',
  'original_parameter': 'in_ptr4',
  'shape': (1, 192, 1, 1),
  'stride': (192, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_810',
  'original_parameter': 'in_ptr5',
  'shape': (1, 192, 1, 1),
  'stride': (192, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_822',
  'original_parameter': 'in_ptr7',
  'shape': (1, 192, 1, 1),
  'stride': (192, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_5',
  'original_parameter': 'in_ptr0',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf274',
  'original_parameter': 'in_ptr1',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf281',
  'original_parameter': 'in_ptr2',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf285',
  'original_parameter': 'in_ptr3',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf291',
  'original_parameter': 'in_out_ptr0',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf299',
  'original_parameter': 'in_out_ptr1',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_4',
  'original_parameter': 'in_ptr6',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_43',
  'original_parameter': 'in_ptr8',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_40',
  'original_parameter': 'in_ptr9',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_37',
  'original_parameter': 'in_ptr10',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_87',
  'original_parameter': 'in_ptr11',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_81',
  'original_parameter': 'in_ptr12',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(unsqueeze_798, unsqueeze_810, unsqueeze_822, relu_5, buf274, buf281, buf285, buf291, buf299, relu_4, squeeze_43, squeeze_40, squeeze_37, primals_87, primals_81):
    tmp13 = unsqueeze_798.reshape(1, 192, 1, 1)
    tmp20 = unsqueeze_810.reshape(1, 192, 1, 1)
    tmp27 = unsqueeze_822.reshape(1, 192, 1, 1)
    tmp0 = relu_5
    tmp3 = buf274
    tmp4 = buf281
    tmp6 = buf285
    tmp12 = buf291
    tmp19 = buf299
    tmp26 = relu_4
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
    tmp33 = squeeze_43.reshape(1, 192, 1, 1)
    tmp35 = squeeze_40.reshape(1, 192, 1, 1)
    tmp37 = squeeze_37.reshape(1, 192, 1, 1)
    tmp34 = (tmp17 * tmp33)
    tmp36 = (tmp24 * tmp35)
    tmp38 = (tmp31 * tmp37)
    tmp52 = squeeze_43.reshape(1, 192, 1, 1)
    tmp62 = squeeze_40.reshape(1, 192, 1, 1)
    tmp71 = squeeze_37.reshape(1, 192, 1, 1)
    tmp77 = primals_87.reshape(1, 192, 1, 1)
    tmp80 = primals_81.reshape(1, 192, 1, 1)
    tmp39 = relu_5
    tmp42 = buf274
    tmp43 = buf281
    tmp45 = buf285
    tmp48 = buf291
    tmp59 = buf299
    tmp68 = relu_4
    tmp40 = 0.0
    tmp41 = (tmp39 <= tmp40)
    tmp44 = (tmp42 + tmp43)
    tmp46 = (tmp44 + tmp45)
    tmp47 = torch.where(tmp41, tmp40, tmp46)
    tmp49 = (tmp48 - tmp13)
    tmp50 = 0.00015943877551020407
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
    buf291.copy_(tmp79.reshape((8, 192, 28, 28)))
    buf299.copy_(tmp82.reshape((8, 192, 28, 28)))
    output_0 = tmp10.reshape(-1).as_strided((192,), (1,))
    output_1 = tmp10.reshape(-1).clone().as_strided((192,), (1,))
    output_2 = tmp10.reshape(-1).clone().as_strided((192,), (1,))
    output_3 = tmp34.reshape(-1).as_strided((192,), (1,))
    output_4 = tmp36.reshape(-1).as_strided((192,), (1,))
    output_5 = tmp38.reshape(-1).as_strided((192,), (1,))
    output_6 = tmp76.reshape(-1).as_strided((8, 192, 28, 28), (150528, 784, 28, 1))
    output_7 = buf291
    output_8 = buf299
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6, output_7, output_8,)

def make_inputs(device):
    unsqueeze_798 = _tensor((1, 192, 1, 1), (192, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_810 = _tensor((1, 192, 1, 1), (192, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_822 = _tensor((1, 192, 1, 1), (192, 1, 1, 1), torch.float32, device, fill='normal')
    relu_5 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    relu_5.clamp_min_(0.0)
    buf274 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf281 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf285 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf291 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf299 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    relu_4 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    relu_4.clamp_min_(0.0)
    squeeze_43 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    squeeze_40 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    squeeze_37 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    primals_87 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_81 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    return (unsqueeze_798, unsqueeze_810, unsqueeze_822, relu_5, buf274, buf281, buf285, buf291, buf299, relu_4, squeeze_43, squeeze_40, squeeze_37, primals_87, primals_81,)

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
