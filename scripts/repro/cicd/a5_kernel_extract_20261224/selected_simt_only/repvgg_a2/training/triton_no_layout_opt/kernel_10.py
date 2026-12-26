"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_10',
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
                     'triton_cache_hash': '5NNJU7MOO55ISVUAXLX43MQCLU2WODEA7ET2ICMRTCIGKZTNHMQQ'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/ea/ceanwpz2oaoitw44unzlgnubjzii43ier7bvrimfmsvawjqhjilc.py',
 'wrapper_sha256': '9440baa2cdc632b1f9166573481577b491d939330bc0a0b31d53913e3a9cd0fc',
 'dsl_sha256': '3bb33cd0e014fe0db541b4aba9be24eb246d9532897e0f33660dfb7e0bbb4a26',
 'original_launch': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_10.run(buf325, '
                    'buf329, buf336, buf320, buf307, relu_3, unsqueeze_858, buf323, squeeze_28, buf322, '
                    'primals_58, unsqueeze_870, unsqueeze_882, squeeze_25, squeeze_22, primals_53, '
                    'primals_47, buf326, buf333, buf328, buf335, 192, 6272, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf325',
                            'in_out_ptr1': 'buf329',
                            'in_out_ptr2': 'buf336',
                            'in_ptr0': 'buf320',
                            'in_ptr1': 'buf307',
                            'in_ptr2': 'relu_3',
                            'in_ptr3': 'unsqueeze_858',
                            'in_ptr4': 'buf323',
                            'in_ptr5': 'squeeze_28',
                            'in_ptr6': 'buf322',
                            'in_ptr7': 'primals_58',
                            'in_ptr8': 'unsqueeze_870',
                            'in_ptr9': 'unsqueeze_882',
                            'in_ptr10': 'squeeze_25',
                            'in_ptr11': 'squeeze_22',
                            'in_ptr12': 'primals_53',
                            'in_ptr13': 'primals_47',
                            'out_ptr0': 'buf326',
                            'out_ptr2': 'buf333',
                            'out_ptr4': 'buf328',
                            'out_ptr5': 'buf335',
                            'xnumel': '192',
                            'r0_numel': '6272'},
 'original_stores': [{'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf325',
                      'value': 'tmp21',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)},
                     {'parameter': 'out_ptr0',
                      'launch_arg': 'buf326',
                      'value': 'tmp26',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr2',
                      'launch_arg': 'buf333',
                      'value': 'tmp26',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr4',
                      'launch_arg': 'buf328',
                      'value': 'tmp43',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'buf335',
                      'value': 'tmp45',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf329',
                      'value': 'tmp64',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)},
                     {'parameter': 'in_out_ptr2',
                      'launch_arg': 'buf336',
                      'value': 'tmp76',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)}],
 'input_names': ['unsqueeze_858',
                 'buf323',
                 'squeeze_28',
                 'buf322',
                 'primals_58',
                 'unsqueeze_870',
                 'unsqueeze_882',
                 'buf325',
                 'buf320',
                 'buf307',
                 'relu_3',
                 'buf329',
                 'buf336',
                 'squeeze_25',
                 'squeeze_22',
                 'primals_53',
                 'primals_47'],
 'output_names': ['buf325', 'buf326', 'buf333', 'buf328', 'buf335', 'buf329', 'buf336'],
 'mutated_inputs': ['buf325', 'buf329', 'buf336'],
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_10', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 23, 'num_store': 7, 'num_reduction': 4, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_10(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, out_ptr0, out_ptr2, out_ptr4, out_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp0 = tl.load(in_out_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp3 = tl.load(in_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.load(in_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp28 = tl.load(in_out_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp35 = tl.load(in_out_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp6 = tmp4 - tmp5
        tmp8 = tl.full([1, 1], 0.00015943877551020407, tl.float32)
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
        tl.store(in_out_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), tmp21, r0_mask & xmask)
    tmp26 = tl.sum(_tmp26, 1)[:, None]
    tmp33 = tl.sum(_tmp33, 1)[:, None]
    tmp40 = tl.sum(_tmp40, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp26, xmask)
    tl.store(out_ptr2 + (x0), tmp26, xmask)
    tmp42 = tl.load(in_ptr10 + (x0), xmask)
    tmp44 = tl.load(in_ptr11 + (x0), xmask)
    tmp43 = tmp33 * tmp42
    tmp45 = tmp40 * tmp44
    tl.store(out_ptr4 + (x0), tmp43, xmask)
    tl.store(out_ptr5 + (x0), tmp45, xmask)
    tmp55 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    tmp62 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    tmp68 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp74 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp46 = tl.load(in_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp49 = tl.load(in_out_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp51 = tl.load(in_out_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp65 = tl.load(in_out_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp47 = tl.full([1, 1], 0.0, tl.float32)
        tmp48 = tmp46 <= tmp47
        tmp50 = tl.where(tmp48, tmp47, tmp49)
        tmp52 = tmp51 - tmp29
        tmp53 = tl.full([1, 1], 0.00015943877551020407, tl.float32)
        tmp54 = tmp33 * tmp53
        tmp56 = tmp55 * tmp55
        tmp57 = tmp54 * tmp56
        tmp58 = tmp52 * tmp57
        tmp59 = tmp50 - tmp58
        tmp60 = tmp26 * tmp53
        tmp61 = tmp59 - tmp60
        tmp63 = tmp55 * tmp62
        tmp64 = tmp61 * tmp63
        tmp66 = tmp65 - tmp36
        tmp67 = tmp40 * tmp53
        tmp69 = tmp68 * tmp68
        tmp70 = tmp67 * tmp69
        tmp71 = tmp66 * tmp70
        tmp72 = tmp50 - tmp71
        tmp73 = tmp72 - tmp60
        tmp75 = tmp68 * tmp74
        tmp76 = tmp73 * tmp75
        tl.store(in_out_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), tmp64, r0_mask & xmask)
        tl.store(in_out_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), tmp76, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%getitem_224 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=getitem_224]
%getitem_227 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=getitem_227]
%where_17 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=where_17]
%relu_3 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=relu_3]
%unsqueeze_858 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_858]
%sum_105 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_105]
%squeeze_28 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_28]
%sum_104 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_104]
%primals_58 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_58]
%add_377 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=add_377]
%convolution_7 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=convolution_7]
%unsqueeze_870 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_870]
%convolution_6 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=convolution_6]
%unsqueeze_882 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_882]
%sum_107 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_107]
%squeeze_25 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_25]
%sum_109 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_109]
%squeeze_22 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_22]
%sum_106 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_106]
%primals_53 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_53]
%sum_108 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_108]
%primals_47 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_47]
%full_default : Tensor "f32[][]npu:0"[num_users=22] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
%add_376 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_224, %getitem_227), kwargs = {})
%sub_265 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_3, %unsqueeze_858), kwargs = {})
%mul_887 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_104, 0.00015943877551020407), kwargs = {})
%unsqueeze_859 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_887, 0), kwargs = {})
%unsqueeze_860 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_859, 2), kwargs = {})
%unsqueeze_861 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_860, 3), kwargs = {})
%mul_888 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_105, 0.00015943877551020407), kwargs = {})
%mul_889 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_28, %squeeze_28), kwargs = {})
%mul_890 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_888, %mul_889), kwargs = {})
%unsqueeze_862 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_890, 0), kwargs = {})
%unsqueeze_863 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_862, 2), kwargs = {})
%unsqueeze_864 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_863, 3), kwargs = {})
%mul_891 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_28, %primals_58), kwargs = {})
%unsqueeze_865 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_891, 0), kwargs = {})
%unsqueeze_866 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_865, 2), kwargs = {})
%unsqueeze_867 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_866, 3), kwargs = {})
%mul_892 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_265, %unsqueeze_864), kwargs = {})
%sub_267 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_17, %mul_892), kwargs = {})
%sub_268 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_267, %unsqueeze_861), kwargs = {})
%mul_893 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_268, %unsqueeze_867), kwargs = {})
%add_377 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_376, %mul_893), kwargs = {})
%le_18 : Tensor "b8[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_3, 0), kwargs = {})
%where_18 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=6] = call_function[target=torch.ops.aten.where.self](args = (%le_18, %full_default, %add_377), kwargs = {})
%sum_106 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_18, [0, 2, 3]), kwargs = {})
%sub_269 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_7, %unsqueeze_870), kwargs = {})
%mul_895 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_18, %sub_269), kwargs = {})
%sum_107 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_895, [0, 2, 3]), kwargs = {})
%mul_896 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_106, 0.00015943877551020407), kwargs = {})
%unsqueeze_871 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_896, 0), kwargs = {})
%unsqueeze_872 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_871, 2), kwargs = {})
%unsqueeze_873 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_872, 3), kwargs = {})
%mul_897 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_107, 0.00015943877551020407), kwargs = {})
%mul_898 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_25, %squeeze_25), kwargs = {})
%mul_899 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_897, %mul_898), kwargs = {})
%unsqueeze_874 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_899, 0), kwargs = {})
%unsqueeze_875 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_874, 2), kwargs = {})
%unsqueeze_876 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_875, 3), kwargs = {})
%mul_900 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_25, %primals_53), kwargs = {})
%unsqueeze_877 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_900, 0), kwargs = {})
%unsqueeze_878 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_877, 2), kwargs = {})
%unsqueeze_879 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_878, 3), kwargs = {})
%mul_901 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_269, %unsqueeze_876), kwargs = {})
%sub_271 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_18, %mul_901), kwargs = {})
%sub_272 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_271, %unsqueeze_873), kwargs = {})
%mul_902 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_272, %unsqueeze_879), kwargs = {})
%mul_903 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_107, %squeeze_25), kwargs = {})
%convolution_backward_36 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_902, %relu_2, %primals_49, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_108 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_18, [0, 2, 3]), kwargs = {})
%sub_273 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %unsqueeze_882), kwargs = {})
%mul_904 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_18, %sub_273), kwargs = {})
%sum_109 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_904, [0, 2, 3]), kwargs = {})
%mul_905 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_108, 0.00015943877551020407), kwargs = {})
%unsqueeze_883 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_905, 0), kwargs = {})
%unsqueeze_884 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_883, 2), kwargs = {})
%unsqueeze_885 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_884, 3), kwargs = {})
%mul_906 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_109, 0.00015943877551020407), kwargs = {})
%mul_907 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_22, %squeeze_22), kwargs = {})
%mul_908 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_906, %mul_907), kwargs = {})
%unsqueeze_886 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_908, 0), kwargs = {})
%unsqueeze_887 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_886, 2), kwargs = {})
%unsqueeze_888 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_887, 3), kwargs = {})
%mul_909 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_22, %primals_47), kwargs = {})
%unsqueeze_889 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_909, 0), kwargs = {})
%unsqueeze_890 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_889, 2), kwargs = {})
%unsqueeze_891 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_890, 3), kwargs = {})
%mul_910 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_273, %unsqueeze_888), kwargs = {})
%sub_275 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_18, %mul_910), kwargs = {})
%sub_276 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_275, %unsqueeze_885), kwargs = {})
%mul_911 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_276, %unsqueeze_891), kwargs = {})
%mul_912 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_109, %squeeze_22), kwargs = {})
%convolution_backward_37 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_911, %relu_2, %primals_43, [0], [2, 2], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
return %add_377,%sum_106,%sum_107,%sum_108,%sum_109,%mul_903,%mul_912,%buf329,%buf336'''

INPUT_SPECS = [{'name': 'unsqueeze_858',
  'original_parameter': 'in_ptr3',
  'shape': (1, 192, 1, 1),
  'stride': (192, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf323',
  'original_parameter': 'in_ptr4',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_28',
  'original_parameter': 'in_ptr5',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf322',
  'original_parameter': 'in_ptr6',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_58',
  'original_parameter': 'in_ptr7',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_870',
  'original_parameter': 'in_ptr8',
  'shape': (1, 192, 1, 1),
  'stride': (192, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_882',
  'original_parameter': 'in_ptr9',
  'shape': (1, 192, 1, 1),
  'stride': (192, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf325',
  'original_parameter': 'in_out_ptr0',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf320',
  'original_parameter': 'in_ptr0',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf307',
  'original_parameter': 'in_ptr1',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_3',
  'original_parameter': 'in_ptr2',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf329',
  'original_parameter': 'in_out_ptr1',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf336',
  'original_parameter': 'in_out_ptr2',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_25',
  'original_parameter': 'in_ptr10',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_22',
  'original_parameter': 'in_ptr11',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_53',
  'original_parameter': 'in_ptr12',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_47',
  'original_parameter': 'in_ptr13',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(unsqueeze_858, buf323, squeeze_28, buf322, primals_58, unsqueeze_870, unsqueeze_882, buf325, buf320, buf307, relu_3, buf329, buf336, squeeze_25, squeeze_22, primals_53, primals_47):
    tmp5 = unsqueeze_858.reshape(1, 192, 1, 1)
    tmp7 = buf323.reshape(1, 192, 1, 1)
    tmp10 = squeeze_28.reshape(1, 192, 1, 1)
    tmp15 = buf322.reshape(1, 192, 1, 1)
    tmp18 = primals_58.reshape(1, 192, 1, 1)
    tmp29 = unsqueeze_870.reshape(1, 192, 1, 1)
    tmp36 = unsqueeze_882.reshape(1, 192, 1, 1)
    tmp0 = buf325
    tmp1 = buf320
    tmp3 = buf307
    tmp4 = relu_3
    tmp28 = buf329
    tmp35 = buf336
    tmp2 = (tmp0 + tmp1)
    tmp6 = (tmp4 - tmp5)
    tmp8 = 0.00015943877551020407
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
    tmp26 = torch.sum(_tmp26, dim=(0, 2, 3), keepdim=True)
    tmp33 = torch.sum(_tmp33, dim=(0, 2, 3), keepdim=True)
    tmp40 = torch.sum(_tmp40, dim=(0, 2, 3), keepdim=True)
    tmp42 = squeeze_25.reshape(1, 192, 1, 1)
    tmp44 = squeeze_22.reshape(1, 192, 1, 1)
    tmp43 = (tmp33 * tmp42)
    tmp45 = (tmp40 * tmp44)
    tmp55 = squeeze_25.reshape(1, 192, 1, 1)
    tmp62 = primals_53.reshape(1, 192, 1, 1)
    tmp68 = squeeze_22.reshape(1, 192, 1, 1)
    tmp74 = primals_47.reshape(1, 192, 1, 1)
    tmp46 = relu_3
    tmp49 = tmp21
    tmp51 = buf329
    tmp65 = buf336
    tmp47 = 0.0
    tmp48 = (tmp46 <= tmp47)
    tmp50 = torch.where(tmp48, tmp47, tmp49)
    tmp52 = (tmp51 - tmp29)
    tmp53 = 0.00015943877551020407
    tmp54 = (tmp33 * tmp53)
    tmp56 = (tmp55 * tmp55)
    tmp57 = (tmp54 * tmp56)
    tmp58 = (tmp52 * tmp57)
    tmp59 = (tmp50 - tmp58)
    tmp60 = (tmp26 * tmp53)
    tmp61 = (tmp59 - tmp60)
    tmp63 = (tmp55 * tmp62)
    tmp64 = (tmp61 * tmp63)
    tmp66 = (tmp65 - tmp36)
    tmp67 = (tmp40 * tmp53)
    tmp69 = (tmp68 * tmp68)
    tmp70 = (tmp67 * tmp69)
    tmp71 = (tmp66 * tmp70)
    tmp72 = (tmp50 - tmp71)
    tmp73 = (tmp72 - tmp60)
    tmp75 = (tmp68 * tmp74)
    tmp76 = (tmp73 * tmp75)
    buf325.copy_(tmp21.reshape((8, 192, 28, 28)))
    buf329.copy_(tmp64.reshape((8, 192, 28, 28)))
    buf336.copy_(tmp76.reshape((8, 192, 28, 28)))
    output_0 = buf325
    output_1 = tmp26.reshape(-1).as_strided((192,), (1,))
    output_2 = tmp26.reshape(-1).clone().as_strided((192,), (1,))
    output_3 = tmp43.reshape(-1).as_strided((192,), (1,))
    output_4 = tmp45.reshape(-1).as_strided((192,), (1,))
    output_5 = buf329
    output_6 = buf336
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6,)

def make_inputs(device):
    unsqueeze_858 = _tensor((1, 192, 1, 1), (192, 1, 1, 1), torch.float32, device, fill='normal')
    buf323 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    squeeze_28 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    buf322 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_58 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    unsqueeze_870 = _tensor((1, 192, 1, 1), (192, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_882 = _tensor((1, 192, 1, 1), (192, 1, 1, 1), torch.float32, device, fill='normal')
    buf325 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf320 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf307 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    relu_3 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    relu_3.clamp_min_(0.0)
    buf329 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf336 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    squeeze_25 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    squeeze_22 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    primals_53 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_47 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    return (unsqueeze_858, buf323, squeeze_28, buf322, primals_58, unsqueeze_870, unsqueeze_882, buf325, buf320, buf307, relu_3, buf329, buf336, squeeze_25, squeeze_22, primals_53, primals_47,)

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
