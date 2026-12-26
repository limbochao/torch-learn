"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_9',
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
                     'triton_cache_hash': 'B6L3EPALFLY4HJV55C3RGQYUJP4CEUE52QBZXHHDKIZQYT5TPLDQ'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/ea/ceanwpz2oaoitw44unzlgnubjzii43ier7bvrimfmsvawjqhjilc.py',
 'wrapper_sha256': '9440baa2cdc632b1f9166573481577b491d939330bc0a0b31d53913e3a9cd0fc',
 'dsl_sha256': '595580f069b97119b4cc5d68cb5cf1f321b0045db2b908be5b75ed939ae95dd0',
 'original_launch': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_9.run(buf307, '
                    'buf311, buf318, buf293, buf301, buf305, squeeze_37, primals_75, unsqueeze_834, '
                    'unsqueeze_846, relu_3, unsqueeze_858, squeeze_34, squeeze_31, squeeze_28, primals_70, '
                    'primals_64, buf308, buf315, buf322, buf323, buf310, buf317, buf324, 192, 6272, '
                    'stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf307',
                            'in_out_ptr1': 'buf311',
                            'in_out_ptr2': 'buf318',
                            'in_ptr0': 'buf293',
                            'in_ptr1': 'buf301',
                            'in_ptr2': 'buf305',
                            'in_ptr3': 'squeeze_37',
                            'in_ptr4': 'primals_75',
                            'in_ptr5': 'unsqueeze_834',
                            'in_ptr6': 'unsqueeze_846',
                            'in_ptr7': 'relu_3',
                            'in_ptr8': 'unsqueeze_858',
                            'in_ptr9': 'squeeze_34',
                            'in_ptr10': 'squeeze_31',
                            'in_ptr11': 'squeeze_28',
                            'in_ptr12': 'primals_70',
                            'in_ptr13': 'primals_64',
                            'out_ptr0': 'buf308',
                            'out_ptr2': 'buf315',
                            'out_ptr4': 'buf322',
                            'out_ptr5': 'buf323',
                            'out_ptr6': 'buf310',
                            'out_ptr7': 'buf317',
                            'out_ptr8': 'buf324',
                            'xnumel': '192',
                            'r0_numel': '6272'},
 'original_stores': [{'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf307',
                      'value': 'tmp12',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)},
                     {'parameter': 'out_ptr0',
                      'launch_arg': 'buf308',
                      'value': 'tmp14',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr2',
                      'launch_arg': 'buf315',
                      'value': 'tmp14',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr4',
                      'launch_arg': 'buf322',
                      'value': 'tmp14',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'buf323',
                      'value': 'tmp35',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr6',
                      'launch_arg': 'buf310',
                      'value': 'tmp38',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr7',
                      'launch_arg': 'buf317',
                      'value': 'tmp40',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr8',
                      'launch_arg': 'buf324',
                      'value': 'tmp42',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf311',
                      'value': 'tmp57',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)},
                     {'parameter': 'in_out_ptr2',
                      'launch_arg': 'buf318',
                      'value': 'tmp69',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)}],
 'input_names': ['squeeze_37',
                 'primals_75',
                 'unsqueeze_834',
                 'unsqueeze_846',
                 'unsqueeze_858',
                 'buf307',
                 'buf293',
                 'buf301',
                 'buf305',
                 'buf311',
                 'buf318',
                 'relu_3',
                 'squeeze_34',
                 'squeeze_31',
                 'squeeze_28',
                 'primals_70',
                 'primals_64'],
 'output_names': ['buf307',
                  'buf308',
                  'buf315',
                  'buf322',
                  'buf323',
                  'buf310',
                  'buf317',
                  'buf324',
                  'buf311',
                  'buf318'],
 'mutated_inputs': ['buf307', 'buf311', 'buf318'],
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'out_ptr6': '*fp32', 'out_ptr7': '*fp32', 'out_ptr8': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_9', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 22, 'num_store': 10, 'num_reduction': 6, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused_add_convolution_backward_native_batch_norm_backward_threshold_backward_9(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, out_ptr0, out_ptr2, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    tmp7 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    _tmp14 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp17 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    _tmp21 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp24 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    _tmp28 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    tmp31 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    _tmp35 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp0 = tl.load(in_out_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp3 = tl.load(in_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.load(in_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp6 = tl.load(in_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp16 = tl.load(in_out_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp23 = tl.load(in_out_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp30 = tl.load(in_ptr7 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], 0.0, tl.float32)
        tmp2 = tmp0 <= tmp1
        tmp5 = tmp3 + tmp4
        tmp9 = tmp7 * tmp8
        tmp10 = tmp6 * tmp9
        tmp11 = tmp5 + tmp10
        tmp12 = tl.where(tmp2, tmp1, tmp11)
        tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
        tmp15 = _tmp14 + tmp13
        _tmp14 = tl.where(r0_mask & xmask, tmp15, _tmp14)
        tmp18 = tmp16 - tmp17
        tmp19 = tmp12 * tmp18
        tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
        tmp22 = _tmp21 + tmp20
        _tmp21 = tl.where(r0_mask & xmask, tmp22, _tmp21)
        tmp25 = tmp23 - tmp24
        tmp26 = tmp12 * tmp25
        tmp27 = tl.broadcast_to(tmp26, [XBLOCK, R0_BLOCK])
        tmp29 = _tmp28 + tmp27
        _tmp28 = tl.where(r0_mask & xmask, tmp29, _tmp28)
        tmp32 = tmp30 - tmp31
        tmp33 = tmp12 * tmp32
        tmp34 = tl.broadcast_to(tmp33, [XBLOCK, R0_BLOCK])
        tmp36 = _tmp35 + tmp34
        _tmp35 = tl.where(r0_mask & xmask, tmp36, _tmp35)
        tl.store(in_out_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), tmp12, r0_mask & xmask)
    tmp14 = tl.sum(_tmp14, 1)[:, None]
    tmp21 = tl.sum(_tmp21, 1)[:, None]
    tmp28 = tl.sum(_tmp28, 1)[:, None]
    tmp35 = tl.sum(_tmp35, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp14, xmask)
    tl.store(out_ptr2 + (x0), tmp14, xmask)
    tl.store(out_ptr4 + (x0), tmp14, xmask)
    tl.store(out_ptr5 + (x0), tmp35, xmask)
    tmp37 = tl.load(in_ptr9 + (x0), xmask)
    tmp39 = tl.load(in_ptr10 + (x0), xmask)
    tmp41 = tl.load(in_ptr11 + (x0), xmask)
    tmp38 = tmp21 * tmp37
    tmp40 = tmp28 * tmp39
    tmp42 = tmp35 * tmp41
    tl.store(out_ptr6 + (x0), tmp38, xmask)
    tl.store(out_ptr7 + (x0), tmp40, xmask)
    tl.store(out_ptr8 + (x0), tmp42, xmask)
    tmp48 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp55 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    tmp61 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    tmp67 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp43 = tl.load(in_out_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp44 = tl.load(in_out_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp58 = tl.load(in_out_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp45 = tmp44 - tmp17
        tmp46 = tl.full([1, 1], 0.00015943877551020407, tl.float32)
        tmp47 = tmp21 * tmp46
        tmp49 = tmp48 * tmp48
        tmp50 = tmp47 * tmp49
        tmp51 = tmp45 * tmp50
        tmp52 = tmp43 - tmp51
        tmp53 = tmp14 * tmp46
        tmp54 = tmp52 - tmp53
        tmp56 = tmp48 * tmp55
        tmp57 = tmp54 * tmp56
        tmp59 = tmp58 - tmp24
        tmp60 = tmp28 * tmp46
        tmp62 = tmp61 * tmp61
        tmp63 = tmp60 * tmp62
        tmp64 = tmp59 * tmp63
        tmp65 = tmp43 - tmp64
        tmp66 = tmp65 - tmp53
        tmp68 = tmp61 * tmp67
        tmp69 = tmp66 * tmp68
        tl.store(in_out_ptr1 + (r0_1 + 784*x0 + 150528*r0_2), tmp57, r0_mask & xmask)
        tl.store(in_out_ptr2 + (r0_1 + 784*x0 + 150528*r0_2), tmp69, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%relu_4 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=relu_4]
%getitem_218 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=getitem_218]
%getitem_221 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=getitem_221]
%sub_256 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=sub_256]
%squeeze_37 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_37]
%primals_75 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_75]
%where_17 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=where_17]
%convolution_9 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=convolution_9]
%unsqueeze_834 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_834]
%convolution_8 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=convolution_8]
%unsqueeze_846 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_846]
%relu_3 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=relu_3]
%unsqueeze_858 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_858]
%sum_101 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_101]
%squeeze_34 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_34]
%sum_103 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_103]
%squeeze_31 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_31]
%sum_105 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_105]
%squeeze_28 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=squeeze_28]
%sum_100 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_100]
%primals_70 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_70]
%sum_102 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=sum_102]
%primals_64 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_64]
%full_default : Tensor "f32[][]npu:0"[num_users=22] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
%add_374 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_218, %getitem_221), kwargs = {})
%mul_864 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_37, %primals_75), kwargs = {})
%unsqueeze_829 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_864, 0), kwargs = {})
%unsqueeze_830 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_829, 2), kwargs = {})
%unsqueeze_831 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_830, 3), kwargs = {})
%mul_866 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_256, %unsqueeze_831), kwargs = {})
%add_375 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_374, %mul_866), kwargs = {})
%le_17 : Tensor "b8[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_4, 0), kwargs = {})
%where_17 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=9] = call_function[target=torch.ops.aten.where.self](args = (%le_17, %full_default, %add_375), kwargs = {})
%sum_100 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_17, [0, 2, 3]), kwargs = {})
%sub_257 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_9, %unsqueeze_834), kwargs = {})
%mul_868 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_17, %sub_257), kwargs = {})
%sum_101 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_868, [0, 2, 3]), kwargs = {})
%mul_869 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_100, 0.00015943877551020407), kwargs = {})
%unsqueeze_835 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_869, 0), kwargs = {})
%unsqueeze_836 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_835, 2), kwargs = {})
%unsqueeze_837 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_836, 3), kwargs = {})
%mul_870 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_101, 0.00015943877551020407), kwargs = {})
%mul_871 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_34, %squeeze_34), kwargs = {})
%mul_872 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_870, %mul_871), kwargs = {})
%unsqueeze_838 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_872, 0), kwargs = {})
%unsqueeze_839 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_838, 2), kwargs = {})
%unsqueeze_840 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_839, 3), kwargs = {})
%mul_873 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_34, %primals_70), kwargs = {})
%unsqueeze_841 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_873, 0), kwargs = {})
%unsqueeze_842 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_841, 2), kwargs = {})
%unsqueeze_843 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_842, 3), kwargs = {})
%mul_874 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_257, %unsqueeze_840), kwargs = {})
%sub_259 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_17, %mul_874), kwargs = {})
%sub_260 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_259, %unsqueeze_837), kwargs = {})
%mul_875 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_260, %unsqueeze_843), kwargs = {})
%mul_876 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_101, %squeeze_34), kwargs = {})
%convolution_backward_34 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_875, %relu_3, %primals_66, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_102 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_17, [0, 2, 3]), kwargs = {})
%sub_261 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_846), kwargs = {})
%mul_877 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_17, %sub_261), kwargs = {})
%sum_103 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_877, [0, 2, 3]), kwargs = {})
%mul_878 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_102, 0.00015943877551020407), kwargs = {})
%unsqueeze_847 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_878, 0), kwargs = {})
%unsqueeze_848 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_847, 2), kwargs = {})
%unsqueeze_849 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_848, 3), kwargs = {})
%mul_879 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_103, 0.00015943877551020407), kwargs = {})
%mul_880 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_31, %squeeze_31), kwargs = {})
%mul_881 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_879, %mul_880), kwargs = {})
%unsqueeze_850 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_881, 0), kwargs = {})
%unsqueeze_851 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_850, 2), kwargs = {})
%unsqueeze_852 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_851, 3), kwargs = {})
%mul_882 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_31, %primals_64), kwargs = {})
%unsqueeze_853 : Tensor "f32[1, 192][192, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_882, 0), kwargs = {})
%unsqueeze_854 : Tensor "f32[1, 192, 1][192, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_853, 2), kwargs = {})
%unsqueeze_855 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_854, 3), kwargs = {})
%mul_883 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_261, %unsqueeze_852), kwargs = {})
%sub_263 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_17, %mul_883), kwargs = {})
%sub_264 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_263, %unsqueeze_849), kwargs = {})
%mul_884 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_264, %unsqueeze_855), kwargs = {})
%mul_885 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_103, %squeeze_31), kwargs = {})
%convolution_backward_35 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_884, %relu_3, %primals_60, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%sum_104 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_17, [0, 2, 3]), kwargs = {})
%sub_265 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_3, %unsqueeze_858), kwargs = {})
%mul_886 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_17, %sub_265), kwargs = {})
%sum_105 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_886, [0, 2, 3]), kwargs = {})
%mul_894 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_105, %squeeze_28), kwargs = {})
return %where_17,%sum_100,%sum_101,%sum_102,%sum_103,%sum_104,%sum_105,%mul_876,%mul_885,%mul_894,%buf311,%buf318'''

INPUT_SPECS = [{'name': 'squeeze_37',
  'original_parameter': 'in_ptr3',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_75',
  'original_parameter': 'in_ptr4',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_834',
  'original_parameter': 'in_ptr5',
  'shape': (1, 192, 1, 1),
  'stride': (192, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_846',
  'original_parameter': 'in_ptr6',
  'shape': (1, 192, 1, 1),
  'stride': (192, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_858',
  'original_parameter': 'in_ptr8',
  'shape': (1, 192, 1, 1),
  'stride': (192, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf307',
  'original_parameter': 'in_out_ptr0',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf293',
  'original_parameter': 'in_ptr0',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf301',
  'original_parameter': 'in_ptr1',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf305',
  'original_parameter': 'in_ptr2',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf311',
  'original_parameter': 'in_out_ptr1',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf318',
  'original_parameter': 'in_out_ptr2',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu_3',
  'original_parameter': 'in_ptr7',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_34',
  'original_parameter': 'in_ptr9',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_31',
  'original_parameter': 'in_ptr10',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_28',
  'original_parameter': 'in_ptr11',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_70',
  'original_parameter': 'in_ptr12',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_64',
  'original_parameter': 'in_ptr13',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(squeeze_37, primals_75, unsqueeze_834, unsqueeze_846, unsqueeze_858, buf307, buf293, buf301, buf305, buf311, buf318, relu_3, squeeze_34, squeeze_31, squeeze_28, primals_70, primals_64):
    tmp7 = squeeze_37.reshape(1, 192, 1, 1)
    tmp8 = primals_75.reshape(1, 192, 1, 1)
    tmp17 = unsqueeze_834.reshape(1, 192, 1, 1)
    tmp24 = unsqueeze_846.reshape(1, 192, 1, 1)
    tmp31 = unsqueeze_858.reshape(1, 192, 1, 1)
    tmp0 = buf307
    tmp3 = buf293
    tmp4 = buf301
    tmp6 = buf305
    tmp16 = buf311
    tmp23 = buf318
    tmp30 = relu_3
    tmp1 = 0.0
    tmp2 = (tmp0 <= tmp1)
    tmp5 = (tmp3 + tmp4)
    tmp9 = (tmp7 * tmp8)
    tmp10 = (tmp6 * tmp9)
    tmp11 = (tmp5 + tmp10)
    tmp12 = torch.where(tmp2, tmp1, tmp11)
    tmp13 = tmp12
    _tmp14 = tmp13
    tmp18 = (tmp16 - tmp17)
    tmp19 = (tmp12 * tmp18)
    tmp20 = tmp19
    _tmp21 = tmp20
    tmp25 = (tmp23 - tmp24)
    tmp26 = (tmp12 * tmp25)
    tmp27 = tmp26
    _tmp28 = tmp27
    tmp32 = (tmp30 - tmp31)
    tmp33 = (tmp12 * tmp32)
    tmp34 = tmp33
    _tmp35 = tmp34
    tmp14 = torch.sum(_tmp14, dim=(0, 2, 3), keepdim=True)
    tmp21 = torch.sum(_tmp21, dim=(0, 2, 3), keepdim=True)
    tmp28 = torch.sum(_tmp28, dim=(0, 2, 3), keepdim=True)
    tmp35 = torch.sum(_tmp35, dim=(0, 2, 3), keepdim=True)
    tmp37 = squeeze_34.reshape(1, 192, 1, 1)
    tmp39 = squeeze_31.reshape(1, 192, 1, 1)
    tmp41 = squeeze_28.reshape(1, 192, 1, 1)
    tmp38 = (tmp21 * tmp37)
    tmp40 = (tmp28 * tmp39)
    tmp42 = (tmp35 * tmp41)
    tmp48 = squeeze_34.reshape(1, 192, 1, 1)
    tmp55 = primals_70.reshape(1, 192, 1, 1)
    tmp61 = squeeze_31.reshape(1, 192, 1, 1)
    tmp67 = primals_64.reshape(1, 192, 1, 1)
    tmp43 = tmp12
    tmp44 = buf311
    tmp58 = buf318
    tmp45 = (tmp44 - tmp17)
    tmp46 = 0.00015943877551020407
    tmp47 = (tmp21 * tmp46)
    tmp49 = (tmp48 * tmp48)
    tmp50 = (tmp47 * tmp49)
    tmp51 = (tmp45 * tmp50)
    tmp52 = (tmp43 - tmp51)
    tmp53 = (tmp14 * tmp46)
    tmp54 = (tmp52 - tmp53)
    tmp56 = (tmp48 * tmp55)
    tmp57 = (tmp54 * tmp56)
    tmp59 = (tmp58 - tmp24)
    tmp60 = (tmp28 * tmp46)
    tmp62 = (tmp61 * tmp61)
    tmp63 = (tmp60 * tmp62)
    tmp64 = (tmp59 * tmp63)
    tmp65 = (tmp43 - tmp64)
    tmp66 = (tmp65 - tmp53)
    tmp68 = (tmp61 * tmp67)
    tmp69 = (tmp66 * tmp68)
    buf307.copy_(tmp12.reshape((8, 192, 28, 28)))
    buf311.copy_(tmp57.reshape((8, 192, 28, 28)))
    buf318.copy_(tmp69.reshape((8, 192, 28, 28)))
    output_0 = buf307
    output_1 = tmp14.reshape(-1).as_strided((192,), (1,))
    output_2 = tmp14.reshape(-1).clone().as_strided((192,), (1,))
    output_3 = tmp14.reshape(-1).clone().as_strided((192,), (1,))
    output_4 = tmp35.reshape(-1).as_strided((192,), (1,))
    output_5 = tmp38.reshape(-1).as_strided((192,), (1,))
    output_6 = tmp40.reshape(-1).as_strided((192,), (1,))
    output_7 = tmp42.reshape(-1).as_strided((192,), (1,))
    output_8 = buf311
    output_9 = buf318
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6, output_7, output_8, output_9,)

def make_inputs(device):
    squeeze_37 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    primals_75 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    unsqueeze_834 = _tensor((1, 192, 1, 1), (192, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_846 = _tensor((1, 192, 1, 1), (192, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_858 = _tensor((1, 192, 1, 1), (192, 1, 1, 1), torch.float32, device, fill='normal')
    buf307 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf293 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf301 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf305 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf311 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    buf318 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    relu_3 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    relu_3.clamp_min_(0.0)
    squeeze_34 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    squeeze_31 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    squeeze_28 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    primals_70 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_64 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    return (squeeze_37, primals_75, unsqueeze_834, unsqueeze_846, unsqueeze_858, buf307, buf293, buf301, buf305, buf311, buf318, relu_3, squeeze_34, squeeze_31, squeeze_28, primals_70, primals_64,)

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
