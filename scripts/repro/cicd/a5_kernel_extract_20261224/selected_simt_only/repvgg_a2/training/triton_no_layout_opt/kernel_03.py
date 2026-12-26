"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_1',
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
                     'triton_cache_hash': 'Y2VI27AYMNTOOUK2EGVXU2F7BTHIE75YPW4UH4CMHGVVBDVGHQGA'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/g4/cg4j2uxypkk7klyxgmdxhaiddhte57mwa2qgddcth5b6nw4y7pjv.py',
 'wrapper_sha256': 'a5eab959180ca793a3dc914b54ab802bc79ce95020685e376155828b36b625e7',
 'dsl_sha256': 'd4240989145a1c15ab2e089218c2655690c446c6e571134daf9dab6ae6389a0d',
 'original_launch': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_1.run(buf23, buf17, '
                    'buf27, buf21, primals_22, primals_23, buf15, primals_16, primals_17, primals_18, '
                    'primals_19, primals_24, primals_25, primals_22, buf25, primals_23, primals_16, buf19, '
                    'primals_17, 96, 25088, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf23',
                            'in_out_ptr1': 'buf17',
                            'in_out_ptr2': 'buf27',
                            'in_ptr0': 'buf21',
                            'in_ptr1': 'primals_22',
                            'in_ptr2': 'primals_23',
                            'in_ptr3': 'buf15',
                            'in_ptr4': 'primals_16',
                            'in_ptr5': 'primals_17',
                            'in_ptr6': 'primals_18',
                            'in_ptr7': 'primals_19',
                            'in_ptr8': 'primals_24',
                            'in_ptr9': 'primals_25',
                            'out_ptr1': 'primals_22',
                            'out_ptr3': 'buf25',
                            'out_ptr5': 'primals_23',
                            'out_ptr7': 'primals_16',
                            'out_ptr9': 'buf19',
                            'out_ptr11': 'primals_17',
                            'xnumel': '96',
                            'r0_numel': '25088'},
 'original_stores': [{'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf23',
                      'value': 'tmp5',
                      'layout': 'channel',
                      'shape': (1, 96, 1, 1),
                      'stride': (96, 1, 96, 96)},
                     {'parameter': 'out_ptr1',
                      'launch_arg': 'primals_22',
                      'value': 'tmp11',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr3',
                      'launch_arg': 'buf25',
                      'value': 'tmp22',
                      'layout': 'channel',
                      'shape': (1, 96, 1, 1),
                      'stride': (96, 1, 96, 96)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'primals_23',
                      'value': 'tmp30',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf17',
                      'value': 'tmp36',
                      'layout': 'channel',
                      'shape': (1, 96, 1, 1),
                      'stride': (96, 1, 96, 96)},
                     {'parameter': 'out_ptr7',
                      'launch_arg': 'primals_16',
                      'value': 'tmp42',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr9',
                      'launch_arg': 'buf19',
                      'value': 'tmp53',
                      'layout': 'channel',
                      'shape': (1, 96, 1, 1),
                      'stride': (96, 1, 96, 96)},
                     {'parameter': 'out_ptr11',
                      'launch_arg': 'primals_17',
                      'value': 'tmp61',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr2',
                      'launch_arg': 'buf27',
                      'value': 'tmp81',
                      'layout': 'nchw',
                      'shape': (8, 96, 56, 56),
                      'stride': (301056, 3136, 56, 1)}],
 'input_names': ['buf21',
                 'primals_22',
                 'primals_23',
                 'buf15',
                 'primals_16',
                 'primals_17',
                 'primals_18',
                 'primals_19',
                 'primals_24',
                 'primals_25'],
 'output_names': ['buf23',
                  'primals_22',
                  'buf25',
                  'primals_23',
                  'buf17',
                  'primals_16',
                  'buf19',
                  'primals_17',
                  'buf27'],
 'mutated_inputs': ['primals_22', 'primals_23', 'primals_16', 'primals_17'],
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr1': '*fp32', 'out_ptr3': '*fp32', 'out_ptr5': '*fp32', 'out_ptr7': '*fp32', 'out_ptr9': '*fp32', 'out_ptr11': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_1', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_ptr1', 'in_ptr2', 'in_ptr4', 'in_ptr5', 'out_ptr1', 'out_ptr11', 'out_ptr5', 'out_ptr7'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 14, 'num_store': 9, 'num_reduction': 4, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_1(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr1, out_ptr3, out_ptr5, out_ptr7, out_ptr9, out_ptr11, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 3136)
        r0_2 = r0_index // 3136
        tmp0 = tl.load(in_ptr0 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tmp8 = tl.load(in_ptr1 + (x0), xmask)
    tmp4 = tl.full([1, 1], 25088.0, tl.float32)
    tmp5 = (tmp2 / tmp4)
    tmp6 = tl.full([1, 1], 0.1, tl.float32)
    tmp7 = tmp5 * tmp6
    tmp9 = tl.full([1, 1], 0.9, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = tmp7 + tmp10
    tl.store(in_out_ptr0 + (x0), tmp5, xmask)
    tl.store(out_ptr1 + (x0), tmp11, xmask)
    _tmp16 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 3136)
        r0_2 = r0_index // 3136
        tmp12 = tl.load(in_ptr0 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp13 = tmp12 - tmp5
        tmp14 = tmp13 * tmp13
        tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
        tmp17 = _tmp16 + tmp15
        _tmp16 = tl.where(r0_mask & xmask, tmp17, _tmp16)
    tmp16 = tl.sum(_tmp16, 1)[:, None]
    tmp27 = tl.load(in_ptr2 + (x0), xmask)
    tmp18 = tl.full([1, 1], 25088.0, tl.float32)
    tmp19 = (tmp16 / tmp18)
    tmp20 = tl.full([1, 1], 1e-05, tl.float32)
    tmp21 = tmp19 + tmp20
    tmp22 = libdevice.rsqrt(tmp21)
    tmp23 = tl.full([1, 1], 1.0000398612827361, tl.float32)
    tmp24 = tmp19 * tmp23
    tmp25 = tl.full([1, 1], 0.1, tl.float32)
    tmp26 = tmp24 * tmp25
    tmp28 = tl.full([1, 1], 0.9, tl.float32)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp26 + tmp29
    tl.store(out_ptr3 + (x0), tmp22, xmask)
    tl.store(out_ptr5 + (x0), tmp30, xmask)
    _tmp33 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 3136)
        r0_2 = r0_index // 3136
        tmp31 = tl.load(in_ptr3 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp32 = tl.broadcast_to(tmp31, [XBLOCK, R0_BLOCK])
        tmp34 = _tmp33 + tmp32
        _tmp33 = tl.where(r0_mask & xmask, tmp34, _tmp33)
    tmp33 = tl.sum(_tmp33, 1)[:, None]
    tmp39 = tl.load(in_ptr4 + (x0), xmask)
    tmp35 = tl.full([1, 1], 25088.0, tl.float32)
    tmp36 = (tmp33 / tmp35)
    tmp37 = tl.full([1, 1], 0.1, tl.float32)
    tmp38 = tmp36 * tmp37
    tmp40 = tl.full([1, 1], 0.9, tl.float32)
    tmp41 = tmp39 * tmp40
    tmp42 = tmp38 + tmp41
    tl.store(in_out_ptr1 + (x0), tmp36, xmask)
    tl.store(out_ptr7 + (x0), tmp42, xmask)
    _tmp47 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 3136)
        r0_2 = r0_index // 3136
        tmp43 = tl.load(in_ptr3 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp44 = tmp43 - tmp36
        tmp45 = tmp44 * tmp44
        tmp46 = tl.broadcast_to(tmp45, [XBLOCK, R0_BLOCK])
        tmp48 = _tmp47 + tmp46
        _tmp47 = tl.where(r0_mask & xmask, tmp48, _tmp47)
    tmp47 = tl.sum(_tmp47, 1)[:, None]
    tmp58 = tl.load(in_ptr5 + (x0), xmask)
    tmp49 = tl.full([1, 1], 25088.0, tl.float32)
    tmp50 = (tmp47 / tmp49)
    tmp51 = tl.full([1, 1], 1e-05, tl.float32)
    tmp52 = tmp50 + tmp51
    tmp53 = libdevice.rsqrt(tmp52)
    tmp54 = tl.full([1, 1], 1.0000398612827361, tl.float32)
    tmp55 = tmp50 * tmp54
    tmp56 = tl.full([1, 1], 0.1, tl.float32)
    tmp57 = tmp55 * tmp56
    tmp59 = tl.full([1, 1], 0.9, tl.float32)
    tmp60 = tmp58 * tmp59
    tmp61 = tmp57 + tmp60
    tl.store(out_ptr9 + (x0), tmp53, xmask)
    tl.store(out_ptr11 + (x0), tmp61, xmask)
    tmp65 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp67 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp75 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp77 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 3136)
        r0_2 = r0_index // 3136
        tmp62 = tl.load(in_ptr3 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp69 = tl.load(in_ptr0 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp63 = tmp62 - tmp36
        tmp64 = tmp63 * tmp53
        tmp66 = tmp64 * tmp65
        tmp68 = tmp66 + tmp67
        tmp70 = tmp69 - tmp5
        tmp71 = (tmp16 / tmp49)
        tmp72 = tmp71 + tmp51
        tmp73 = libdevice.rsqrt(tmp72)
        tmp74 = tmp70 * tmp73
        tmp76 = tmp74 * tmp75
        tmp78 = tmp76 + tmp77
        tmp79 = tmp68 + tmp78
        tmp80 = tl.full([1, 1], 0, tl.int32)
        tmp81 = triton_helpers.maximum(tmp80, tmp79)
        tl.store(in_out_ptr2 + (r0_1 + 3136*x0 + 301056*r0_2), tmp81, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%convolution_3 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=convolution_3]
%buf22 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=buf22]
%getitem_7 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=getitem_7]
%copy__10 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=copy__10]
%add_18 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=add_18]
%buf24 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=buf24]
%copy__11 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=copy__11]
%add_19 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=add_19]
%convolution_2 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=convolution_2]
%buf16 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=buf16]
%getitem_5 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=getitem_5]
%copy__7 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=copy__7]
%add_13 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=add_13]
%buf18 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=buf18]
%copy__8 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=copy__8]
%add_14 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=add_14]
%primals_18 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_18]
%primals_19 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_19]
%primals_24 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_24]
%primals_25 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_25]
%add_21 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=add_21]
%var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_2, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_12 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-05), kwargs = {})
%rsqrt_2 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
%sub_2 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %getitem_5), kwargs = {})
%mul_14 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
%squeeze_6 : Tensor "f32[96][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_5, [0, 2, 3]), kwargs = {})
%mul_15 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_6, 0.1), kwargs = {})
%mul_16 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_16, 0.9), kwargs = {})
%add_13 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %mul_16), kwargs = {})
%squeeze_8 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_4, [0, 2, 3]), kwargs = {})
%mul_17 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_8, 1.0000398612827361), kwargs = {})
%mul_18 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_17, 0.1), kwargs = {})
%mul_19 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_17, 0.9), kwargs = {})
%add_14 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_18, %mul_19), kwargs = {})
%unsqueeze_8 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_18, -1), kwargs = {})
%unsqueeze_9 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, -1), kwargs = {})
%mul_20 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %unsqueeze_9), kwargs = {})
%unsqueeze_10 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_19, -1), kwargs = {})
%unsqueeze_11 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, -1), kwargs = {})
%add_15 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_20, %unsqueeze_11), kwargs = {})
%var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_3, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_17 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-05), kwargs = {})
%rsqrt_3 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_17,), kwargs = {})
%sub_3 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_3, %getitem_7), kwargs = {})
%mul_21 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
%squeeze_9 : Tensor "f32[96][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_7, [0, 2, 3]), kwargs = {})
%mul_22 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_9, 0.1), kwargs = {})
%mul_23 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_22, 0.9), kwargs = {})
%add_18 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_22, %mul_23), kwargs = {})
%squeeze_11 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_6, [0, 2, 3]), kwargs = {})
%mul_24 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_11, 1.0000398612827361), kwargs = {})
%mul_25 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, 0.1), kwargs = {})
%mul_26 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_23, 0.9), kwargs = {})
%add_19 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_25, %mul_26), kwargs = {})
%unsqueeze_12 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_24, -1), kwargs = {})
%unsqueeze_13 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_12, -1), kwargs = {})
%mul_27 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_21, %unsqueeze_13), kwargs = {})
%unsqueeze_14 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_25, -1), kwargs = {})
%unsqueeze_15 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
%add_20 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %unsqueeze_15), kwargs = {})
%add_21 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %add_20), kwargs = {})
%relu_1 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=5] = call_function[target=torch.ops.aten.relu.default](args = (%add_21,), kwargs = {})
%copy__7 : Tensor "f32[96][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_16, %add_13), kwargs = {})
%copy__8 : Tensor "f32[96][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_17, %add_14), kwargs = {})
%copy__10 : Tensor "f32[96][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_22, %add_18), kwargs = {})
%copy__11 : Tensor "f32[96][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_23, %add_19), kwargs = {})
return %buf22,%getitem_7,%add_18,%buf407,%buf24,%rsqrt_3,%add_19,%buf410,%buf16,%getitem_5,%add_13,%buf399,%buf18,%rsqrt_2,%add_14,%buf402,%add_21,%relu_1'''

INPUT_SPECS = [{'name': 'buf21',
  'original_parameter': 'in_ptr0',
  'shape': (8, 96, 56, 56),
  'stride': (301056, 3136, 56, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'primals_22',
  'original_parameter': 'in_ptr1',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_23',
  'original_parameter': 'in_ptr2',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf15',
  'original_parameter': 'in_ptr3',
  'shape': (8, 96, 56, 56),
  'stride': (301056, 3136, 56, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'primals_16',
  'original_parameter': 'in_ptr4',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_17',
  'original_parameter': 'in_ptr5',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_18',
  'original_parameter': 'in_ptr6',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_19',
  'original_parameter': 'in_ptr7',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_24',
  'original_parameter': 'in_ptr8',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_25',
  'original_parameter': 'in_ptr9',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(buf21, primals_22, primals_23, buf15, primals_16, primals_17, primals_18, primals_19, primals_24, primals_25):
    tmp0 = buf21
    tmp1 = tmp0
    _tmp2 = tmp1
    tmp2 = torch.sum(_tmp2, dim=(0, 2, 3), keepdim=True)
    tmp8 = primals_22.reshape(1, 96, 1, 1)
    tmp4 = 25088.0
    tmp5 = (tmp2 / tmp4)
    tmp6 = 0.1
    tmp7 = (tmp5 * tmp6)
    tmp9 = 0.9
    tmp10 = (tmp8 * tmp9)
    tmp11 = (tmp7 + tmp10)
    tmp12 = buf21
    tmp13 = (tmp12 - tmp5)
    tmp14 = (tmp13 * tmp13)
    tmp15 = tmp14
    _tmp16 = tmp15
    tmp16 = torch.sum(_tmp16, dim=(0, 2, 3), keepdim=True)
    tmp27 = primals_23.reshape(1, 96, 1, 1)
    tmp18 = 25088.0
    tmp19 = (tmp16 / tmp18)
    tmp20 = 1e-05
    tmp21 = (tmp19 + tmp20)
    tmp22 = torch.rsqrt(tmp21)
    tmp23 = 1.0000398612827361
    tmp24 = (tmp19 * tmp23)
    tmp25 = 0.1
    tmp26 = (tmp24 * tmp25)
    tmp28 = 0.9
    tmp29 = (tmp27 * tmp28)
    tmp30 = (tmp26 + tmp29)
    tmp31 = buf15
    tmp32 = tmp31
    _tmp33 = tmp32
    tmp33 = torch.sum(_tmp33, dim=(0, 2, 3), keepdim=True)
    tmp39 = primals_16.reshape(1, 96, 1, 1)
    tmp35 = 25088.0
    tmp36 = (tmp33 / tmp35)
    tmp37 = 0.1
    tmp38 = (tmp36 * tmp37)
    tmp40 = 0.9
    tmp41 = (tmp39 * tmp40)
    tmp42 = (tmp38 + tmp41)
    tmp43 = buf15
    tmp44 = (tmp43 - tmp36)
    tmp45 = (tmp44 * tmp44)
    tmp46 = tmp45
    _tmp47 = tmp46
    tmp47 = torch.sum(_tmp47, dim=(0, 2, 3), keepdim=True)
    tmp58 = primals_17.reshape(1, 96, 1, 1)
    tmp49 = 25088.0
    tmp50 = (tmp47 / tmp49)
    tmp51 = 1e-05
    tmp52 = (tmp50 + tmp51)
    tmp53 = torch.rsqrt(tmp52)
    tmp54 = 1.0000398612827361
    tmp55 = (tmp50 * tmp54)
    tmp56 = 0.1
    tmp57 = (tmp55 * tmp56)
    tmp59 = 0.9
    tmp60 = (tmp58 * tmp59)
    tmp61 = (tmp57 + tmp60)
    tmp65 = primals_18.reshape(1, 96, 1, 1)
    tmp67 = primals_19.reshape(1, 96, 1, 1)
    tmp75 = primals_24.reshape(1, 96, 1, 1)
    tmp77 = primals_25.reshape(1, 96, 1, 1)
    tmp62 = buf15
    tmp69 = buf21
    tmp63 = (tmp62 - tmp36)
    tmp64 = (tmp63 * tmp53)
    tmp66 = (tmp64 * tmp65)
    tmp68 = (tmp66 + tmp67)
    tmp70 = (tmp69 - tmp5)
    tmp71 = (tmp16 / tmp49)
    tmp72 = (tmp71 + tmp51)
    tmp73 = torch.rsqrt(tmp72)
    tmp74 = (tmp70 * tmp73)
    tmp76 = (tmp74 * tmp75)
    tmp78 = (tmp76 + tmp77)
    tmp79 = (tmp68 + tmp78)
    tmp80 = 0
    tmp81 = torch.clamp_min(tmp79, tmp80)
    primals_22.copy_(tmp11.reshape((96,)))
    primals_23.copy_(tmp30.reshape((96,)))
    primals_16.copy_(tmp42.reshape((96,)))
    primals_17.copy_(tmp61.reshape((96,)))
    output_0 = tmp5.reshape(-1).as_strided((1, 96, 1, 1), (96, 1, 96, 96))
    output_1 = primals_22
    output_2 = tmp22.reshape(-1).as_strided((1, 96, 1, 1), (96, 1, 96, 96))
    output_3 = primals_23
    output_4 = tmp36.reshape(-1).as_strided((1, 96, 1, 1), (96, 1, 96, 96))
    output_5 = primals_16
    output_6 = tmp53.reshape(-1).as_strided((1, 96, 1, 1), (96, 1, 96, 96))
    output_7 = primals_17
    output_8 = tmp81.reshape(-1).as_strided((8, 96, 56, 56), (301056, 3136, 56, 1))
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6, output_7, output_8,)

def make_inputs(device):
    buf21 = _tensor((8, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, device, fill='normal')
    primals_22 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_23 = _tensor((96,), (1,), torch.float32, device, fill='positive')
    buf15 = _tensor((8, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, device, fill='normal')
    primals_16 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_17 = _tensor((96,), (1,), torch.float32, device, fill='positive')
    primals_18 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_19 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_24 = _tensor((96,), (1,), torch.float32, device, fill='positive')
    primals_25 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    return (buf21, primals_22, primals_23, buf15, primals_16, primals_17, primals_18, primals_19, primals_24, primals_25,)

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
