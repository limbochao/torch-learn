"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_convolution_backward_div_expand_native_batch_norm_backward_relu_threshold_backward_view_0',
 'model': 'repvgg_a2',
 'scenario': 'training',
 'variant': 'triton_no_layout_opt',
 'layout_optimization': False,
 'capture_category': 'acc_runs',
 'npu_kernel_type': 'simd_simt_mix',
 'selected_config': {'XBLOCK': 64,
                     'compile_mode': 'simt_only',
                     'multibuffer': False,
                     'split_axis': [0],
                     'split_blocks': [64],
                     'R0_BLOCK': 32,
                     'num_warps': 8,
                     'num_stages': 2,
                     'configs_hash': '647af73474d3d4bf2531abd2e86191875e8ddeef75415133fb6e83ab364c2440',
                     'found_by_coordesc': False,
                     'time_taken_ms': 0,
                     'triton_cache_hash': 'BAAX5IUUPPNBUNXJBGRVTIVHNWG33N246ZXVDFVRKAOAUOTTPSHQ'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/ea/ceanwpz2oaoitw44unzlgnubjzii43ier7bvrimfmsvawjqhjilc.py',
 'wrapper_sha256': '9440baa2cdc632b1f9166573481577b491d939330bc0a0b31d53913e3a9cd0fc',
 'dsl_sha256': '37690417357346c1e45f3edfc6c570d6f5b5582e53afe74ad79a485e48ef0adf',
 'original_launch': 'triton_red_fused__native_batch_norm_legit_functional_add_convolution_backward_div_expand_native_batch_norm_backward_relu_threshold_backward_view_0.run(buf7, '
                    'buf14, getitem_119, rsqrt_59, primals_343, primals_344, getitem_121, rsqrt_60, '
                    'primals_349, primals_350, buf0, buf3, buf4, buf11, buf6, buf13, 1408, 392, '
                    'stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf7',
                            'in_out_ptr1': 'buf14',
                            'in_ptr0': 'getitem_119',
                            'in_ptr1': 'rsqrt_59',
                            'in_ptr2': 'primals_343',
                            'in_ptr3': 'primals_344',
                            'in_ptr4': 'getitem_121',
                            'in_ptr5': 'rsqrt_60',
                            'in_ptr6': 'primals_349',
                            'in_ptr7': 'primals_350',
                            'in_ptr8': 'buf0',
                            'out_ptr0': 'buf3',
                            'out_ptr1': 'buf4',
                            'out_ptr3': 'buf11',
                            'out_ptr5': 'buf6',
                            'out_ptr6': 'buf13',
                            'xnumel': '1408',
                            'r0_numel': '392'},
 'original_stores': [{'parameter': 'out_ptr0',
                      'launch_arg': 'buf3',
                      'value': 'tmp18',
                      'layout': 'nchw',
                      'shape': (8, 1408, 7, 7),
                      'stride': (68992, 49, 7, 1)},
                     {'parameter': 'out_ptr1',
                      'launch_arg': 'buf4',
                      'value': 'tmp28',
                      'layout': 'channel',
                      'shape': (1408,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr3',
                      'launch_arg': 'buf11',
                      'value': 'tmp28',
                      'layout': 'channel',
                      'shape': (1408,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'buf6',
                      'value': 'tmp39',
                      'layout': 'channel',
                      'shape': (1408,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr6',
                      'launch_arg': 'buf13',
                      'value': 'tmp41',
                      'layout': 'channel',
                      'shape': (1408,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf7',
                      'value': 'tmp62',
                      'layout': 'nchw',
                      'shape': (8, 1408, 7, 7),
                      'stride': (68992, 49, 7, 1)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf14',
                      'value': 'tmp72',
                      'layout': 'nchw',
                      'shape': (8, 1408, 7, 7),
                      'stride': (68992, 49, 7, 1)}],
 'input_names': ['getitem_119',
                 'rsqrt_59',
                 'primals_343',
                 'primals_344',
                 'getitem_121',
                 'rsqrt_60',
                 'primals_349',
                 'primals_350',
                 'buf14',
                 'buf7',
                 'buf0'],
 'output_names': ['buf3', 'buf4', 'buf11', 'buf6', 'buf13', 'buf7', 'buf14'],
 'mutated_inputs': ['buf7', 'buf14'],
 'shape': (8, 1408, 7, 7),
 'xnumel': 1408,
 'r0_numel': 392,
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
    size_hints={'x': 2048, 'r0_': 512},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr3': '*fp32', 'out_ptr5': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_convolution_backward_div_expand_native_batch_norm_backward_relu_threshold_backward_view_0', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 17, 'num_store': 7, 'num_reduction': 4, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_add_convolution_backward_div_expand_native_batch_norm_backward_relu_threshold_backward_view_0(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, out_ptr1, out_ptr3, out_ptr5, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1408
    r0_numel = 392
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    _tmp28 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp32 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp36 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 49)
        r0_2 = r0_index // 49
        tmp0 = tl.load(in_out_ptr1 + (r0_1 + 49*x0 + 68992*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp9 = tl.load(in_out_ptr0 + (r0_1 + 49*x0 + 68992*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp23 = tl.load(in_ptr8 + (x0 + 1408*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp2 = tmp0 - tmp1
        tmp4 = tmp2 * tmp3
        tmp6 = tmp4 * tmp5
        tmp8 = tmp6 + tmp7
        tmp11 = tmp9 - tmp10
        tmp13 = tmp11 * tmp12
        tmp15 = tmp13 * tmp14
        tmp17 = tmp15 + tmp16
        tmp18 = tmp8 + tmp17
        tmp19 = tl.full([1, 1], 0, tl.int32)
        tmp20 = triton_helpers.maximum(tmp19, tmp18)
        tmp21 = tl.full([1, 1], 0.0, tl.float32)
        tmp22 = tmp20 <= tmp21
        tmp24 = tl.full([1, 1], 0.02040816326530612, tl.float32)
        tmp25 = tmp23 * tmp24
        tmp26 = tl.where(tmp22, tmp21, tmp25)
        tmp27 = tl.broadcast_to(tmp26, [XBLOCK, R0_BLOCK])
        tmp29 = _tmp28 + tmp27
        _tmp28 = tl.where(r0_mask & xmask, tmp29, _tmp28)
        tmp30 = tmp26 * tmp11
        tmp31 = tl.broadcast_to(tmp30, [XBLOCK, R0_BLOCK])
        tmp33 = _tmp32 + tmp31
        _tmp32 = tl.where(r0_mask & xmask, tmp33, _tmp32)
        tmp34 = tmp26 * tmp2
        tmp35 = tl.broadcast_to(tmp34, [XBLOCK, R0_BLOCK])
        tmp37 = _tmp36 + tmp35
        _tmp36 = tl.where(r0_mask & xmask, tmp37, _tmp36)
        tl.store(out_ptr0 + (r0_1 + 49*x0 + 68992*r0_2), tmp18, r0_mask & xmask)
    tmp28 = tl.sum(_tmp28, 1)[:, None]
    tmp32 = tl.sum(_tmp32, 1)[:, None]
    tmp36 = tl.sum(_tmp36, 1)[:, None]
    tl.store(out_ptr1 + (x0), tmp28, xmask)
    tl.store(out_ptr3 + (x0), tmp28, xmask)
    tmp38 = tl.load(in_ptr5 + (x0), xmask)
    tmp40 = tl.load(in_ptr1 + (x0), xmask)
    tmp39 = tmp32 * tmp38
    tmp41 = tmp36 * tmp40
    tl.store(out_ptr5 + (x0), tmp39, xmask)
    tl.store(out_ptr6 + (x0), tmp41, xmask)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 49)
        r0_2 = r0_index // 49
        tmp42 = tl.load(out_ptr0 + (r0_1 + 49*x0 + 68992*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp47 = tl.load(in_ptr8 + (x0 + 1408*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp51 = tl.load(in_out_ptr0 + (r0_1 + 49*x0 + 68992*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp63 = tl.load(in_out_ptr1 + (r0_1 + 49*x0 + 68992*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp43 = tl.full([1, 1], 0, tl.int32)
        tmp44 = triton_helpers.maximum(tmp43, tmp42)
        tmp45 = tl.full([1, 1], 0.0, tl.float32)
        tmp46 = tmp44 <= tmp45
        tmp48 = tl.full([1, 1], 0.02040816326530612, tl.float32)
        tmp49 = tmp47 * tmp48
        tmp50 = tl.where(tmp46, tmp45, tmp49)
        tmp52 = tmp51 - tmp10
        tmp53 = tl.full([1, 1], 0.002551020408163265, tl.float32)
        tmp54 = tmp32 * tmp53
        tmp55 = tmp12 * tmp12
        tmp56 = tmp54 * tmp55
        tmp57 = tmp52 * tmp56
        tmp58 = tmp50 - tmp57
        tmp59 = tmp28 * tmp53
        tmp60 = tmp58 - tmp59
        tmp61 = tmp12 * tmp14
        tmp62 = tmp60 * tmp61
        tmp64 = tmp63 - tmp1
        tmp65 = tmp36 * tmp53
        tmp66 = tmp3 * tmp3
        tmp67 = tmp65 * tmp66
        tmp68 = tmp64 * tmp67
        tmp69 = tmp50 - tmp68
        tmp70 = tmp69 - tmp59
        tmp71 = tmp3 * tmp5
        tmp72 = tmp70 * tmp71
        tl.store(in_out_ptr0 + (r0_1 + 49*x0 + 68992*r0_2), tmp62, r0_mask & xmask)
        tl.store(in_out_ptr1 + (r0_1 + 49*x0 + 68992*r0_2), tmp72, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%convolution_42 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0" = PlaceHolder[target=convolution_42]
%getitem_119 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0" = PlaceHolder[target=getitem_119]
%rsqrt_59 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0" = PlaceHolder[target=rsqrt_59]
%primals_343 : Tensor "f32[1408][1]npu:0" = PlaceHolder[target=primals_343]
%primals_344 : Tensor "f32[1408][1]npu:0" = PlaceHolder[target=primals_344]
%convolution_43 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0" = PlaceHolder[target=convolution_43]
%getitem_121 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0" = PlaceHolder[target=getitem_121]
%rsqrt_60 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0" = PlaceHolder[target=rsqrt_60]
%primals_349 : Tensor "f32[1408][1]npu:0" = PlaceHolder[target=primals_349]
%primals_350 : Tensor "f32[1408][1]npu:0" = PlaceHolder[target=primals_350]
%add_343 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0" = PlaceHolder[target=add_343]
%mm : Tensor "f32[8, 1408][1408, 1]npu:0" = PlaceHolder[target=mm]
%sum_3 : Tensor "f32[1408][1]npu:0" = PlaceHolder[target=sum_3]
%sum_5 : Tensor "f32[1408][1]npu:0" = PlaceHolder[target=sum_5]
%sum_2 : Tensor "f32[1408][1]npu:0" = PlaceHolder[target=sum_2]
%sum_4 : Tensor "f32[1408][1]npu:0" = PlaceHolder[target=sum_4]
%view_2 : Tensor "f32[8, 1408, 1, 1][1408, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [8, 1408, 1, 1]), kwargs = {})
%expand : Tensor "f32[8, 1408, 7, 7][1408, 1, 0, 0]npu:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%view_2, [8, 1408, 7, 7]), kwargs = {})
%div : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.div.Scalar](args = (%expand, 49), kwargs = {})
%sub_59 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_42, %getitem_119), kwargs = {})
%mul_413 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_59, %rsqrt_59), kwargs = {})
%unsqueeze_236 : Tensor "f32[1408, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_343, -1), kwargs = {})
%unsqueeze_237 : Tensor "f32[1408, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_236, -1), kwargs = {})
%mul_419 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_413, %unsqueeze_237), kwargs = {})
%unsqueeze_238 : Tensor "f32[1408, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_344, -1), kwargs = {})
%unsqueeze_239 : Tensor "f32[1408, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_238, -1), kwargs = {})
%add_337 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_419, %unsqueeze_239), kwargs = {})
%sub_60 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_43, %getitem_121), kwargs = {})
%mul_420 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_60, %rsqrt_60), kwargs = {})
%unsqueeze_240 : Tensor "f32[1408, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_349, -1), kwargs = {})
%unsqueeze_241 : Tensor "f32[1408, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_240, -1), kwargs = {})
%mul_426 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_420, %unsqueeze_241), kwargs = {})
%unsqueeze_242 : Tensor "f32[1408, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_350, -1), kwargs = {})
%unsqueeze_243 : Tensor "f32[1408, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_242, -1), kwargs = {})
%add_342 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_426, %unsqueeze_243), kwargs = {})
%add_343 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_337, %add_342), kwargs = {})
%relu_21 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_343,), kwargs = {})
%le : Tensor "b8[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_21, 0), kwargs = {})
%full_default : Tensor "f32[][]npu:0"[num_users=22] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
%where : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=6] = call_function[target=torch.ops.aten.where.self](args = (%le, %full_default, %div), kwargs = {})
%squeeze_180 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_121, [0, 2, 3]), kwargs = {})
%unsqueeze_244 : Tensor "f32[1, 1408][1408, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_180, 0), kwargs = {})
%unsqueeze_245 : Tensor "f32[1, 1408, 1][1408, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_244, 2), kwargs = {})
%unsqueeze_246 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_245, 3), kwargs = {})
%sum_2 : Tensor "f32[1408][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where, [0, 2, 3]), kwargs = {})
%sub_61 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_43, %unsqueeze_246), kwargs = {})
%mul_427 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where, %sub_61), kwargs = {})
%sum_3 : Tensor "f32[1408][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_427, [0, 2, 3]), kwargs = {})
%mul_428 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_2, 0.002551020408163265), kwargs = {})
%unsqueeze_247 : Tensor "f32[1, 1408][1408, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_428, 0), kwargs = {})
%unsqueeze_248 : Tensor "f32[1, 1408, 1][1408, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_247, 2), kwargs = {})
%unsqueeze_249 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_248, 3), kwargs = {})
%mul_429 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_3, 0.002551020408163265), kwargs = {})
%squeeze_181 : Tensor "f32[1408][1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dims](args = (%rsqrt_60, [0, 2, 3]), kwargs = {})
%mul_430 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_181, %squeeze_181), kwargs = {})
%mul_431 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_429, %mul_430), kwargs = {})
%unsqueeze_250 : Tensor "f32[1, 1408][1408, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_431, 0), kwargs = {})
%unsqueeze_251 : Tensor "f32[1, 1408, 1][1408, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_250, 2), kwargs = {})
%unsqueeze_252 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_251, 3), kwargs = {})
%mul_432 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_181, %primals_349), kwargs = {})
%unsqueeze_253 : Tensor "f32[1, 1408][1408, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_432, 0), kwargs = {})
%unsqueeze_254 : Tensor "f32[1, 1408, 1][1408, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_253, 2), kwargs = {})
%unsqueeze_255 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_254, 3), kwargs = {})
%mul_433 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_61, %unsqueeze_252), kwargs = {})
%sub_63 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where, %mul_433), kwargs = {})
%sub_64 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_63, %unsqueeze_249), kwargs = {})
%mul_434 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_64, %unsqueeze_255), kwargs = {})
%mul_435 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_3, %squeeze_181), kwargs = {})
%convolution_backward : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_434, %relu_20, %primals_345, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
%squeeze_177 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_119, [0, 2, 3]), kwargs = {})
%unsqueeze_256 : Tensor "f32[1, 1408][1408, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_177, 0), kwargs = {})
%unsqueeze_257 : Tensor "f32[1, 1408, 1][1408, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_256, 2), kwargs = {})
%unsqueeze_258 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_257, 3), kwargs = {})
%sum_4 : Tensor "f32[1408][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where, [0, 2, 3]), kwargs = {})
%sub_65 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_42, %unsqueeze_258), kwargs = {})
%mul_436 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where, %sub_65), kwargs = {})
%sum_5 : Tensor "f32[1408][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_436, [0, 2, 3]), kwargs = {})
%mul_437 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_4, 0.002551020408163265), kwargs = {})
%unsqueeze_259 : Tensor "f32[1, 1408][1408, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_437, 0), kwargs = {})
%unsqueeze_260 : Tensor "f32[1, 1408, 1][1408, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_259, 2), kwargs = {})
%unsqueeze_261 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_260, 3), kwargs = {})
%mul_438 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_5, 0.002551020408163265), kwargs = {})
%squeeze_178 : Tensor "f32[1408][1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dims](args = (%rsqrt_59, [0, 2, 3]), kwargs = {})
%mul_439 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_178, %squeeze_178), kwargs = {})
%mul_440 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_438, %mul_439), kwargs = {})
%unsqueeze_262 : Tensor "f32[1, 1408][1408, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_440, 0), kwargs = {})
%unsqueeze_263 : Tensor "f32[1, 1408, 1][1408, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_262, 2), kwargs = {})
%unsqueeze_264 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_263, 3), kwargs = {})
%mul_441 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_178, %primals_343), kwargs = {})
%unsqueeze_265 : Tensor "f32[1, 1408][1408, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_441, 0), kwargs = {})
%unsqueeze_266 : Tensor "f32[1, 1408, 1][1408, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_265, 2), kwargs = {})
%unsqueeze_267 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_266, 3), kwargs = {})
%mul_442 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_65, %unsqueeze_264), kwargs = {})
%sub_67 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where, %mul_442), kwargs = {})
%sub_68 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_67, %unsqueeze_261), kwargs = {})
%mul_443 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_68, %unsqueeze_267), kwargs = {})
%mul_444 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_5, %squeeze_178), kwargs = {})
%convolution_backward_1 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_443, %relu_20, %primals_339, [0], [2, 2], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
return %add_343,%sum_2,%sum_3,%sum_4,%sum_5,%mul_435,%mul_444,%buf7,%buf14'''

INPUT_SPECS = [{'name': 'getitem_119',
  'original_parameter': 'in_ptr0',
  'shape': (1, 1408, 1, 1),
  'stride': (1408, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'rsqrt_59',
  'original_parameter': 'in_ptr1',
  'shape': (1, 1408, 1, 1),
  'stride': (1408, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_343',
  'original_parameter': 'in_ptr2',
  'shape': (1408,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_344',
  'original_parameter': 'in_ptr3',
  'shape': (1408,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'getitem_121',
  'original_parameter': 'in_ptr4',
  'shape': (1, 1408, 1, 1),
  'stride': (1408, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'rsqrt_60',
  'original_parameter': 'in_ptr5',
  'shape': (1, 1408, 1, 1),
  'stride': (1408, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_349',
  'original_parameter': 'in_ptr6',
  'shape': (1408,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_350',
  'original_parameter': 'in_ptr7',
  'shape': (1408,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf14',
  'original_parameter': 'in_out_ptr1',
  'shape': (8, 1408, 7, 7),
  'stride': (68992, 49, 7, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf7',
  'original_parameter': 'in_out_ptr0',
  'shape': (8, 1408, 7, 7),
  'stride': (68992, 49, 7, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf0',
  'original_parameter': 'in_ptr8',
  'shape': (8, 1408),
  'stride': (1408, 1),
  'dtype': 'float32',
  'layout': 'pooled',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(getitem_119, rsqrt_59, primals_343, primals_344, getitem_121, rsqrt_60, primals_349, primals_350, buf14, buf7, buf0):
    tmp1 = getitem_119.reshape(1, 1408, 1, 1)
    tmp3 = rsqrt_59.reshape(1, 1408, 1, 1)
    tmp5 = primals_343.reshape(1, 1408, 1, 1)
    tmp7 = primals_344.reshape(1, 1408, 1, 1)
    tmp10 = getitem_121.reshape(1, 1408, 1, 1)
    tmp12 = rsqrt_60.reshape(1, 1408, 1, 1)
    tmp14 = primals_349.reshape(1, 1408, 1, 1)
    tmp16 = primals_350.reshape(1, 1408, 1, 1)
    tmp0 = buf14
    tmp9 = buf7
    tmp23 = buf0.reshape(8, 1408, 1, 1)
    tmp2 = (tmp0 - tmp1)
    tmp4 = (tmp2 * tmp3)
    tmp6 = (tmp4 * tmp5)
    tmp8 = (tmp6 + tmp7)
    tmp11 = (tmp9 - tmp10)
    tmp13 = (tmp11 * tmp12)
    tmp15 = (tmp13 * tmp14)
    tmp17 = (tmp15 + tmp16)
    tmp18 = (tmp8 + tmp17)
    tmp19 = 0
    tmp20 = torch.clamp_min(tmp18, tmp19)
    tmp21 = 0.0
    tmp22 = (tmp20 <= tmp21)
    tmp24 = 0.02040816326530612
    tmp25 = (tmp23 * tmp24)
    tmp26 = torch.where(tmp22, tmp21, tmp25)
    tmp27 = tmp26
    _tmp28 = tmp27
    tmp30 = (tmp26 * tmp11)
    tmp31 = tmp30
    _tmp32 = tmp31
    tmp34 = (tmp26 * tmp2)
    tmp35 = tmp34
    _tmp36 = tmp35
    tmp28 = torch.sum(_tmp28, dim=(0, 2, 3), keepdim=True)
    tmp32 = torch.sum(_tmp32, dim=(0, 2, 3), keepdim=True)
    tmp36 = torch.sum(_tmp36, dim=(0, 2, 3), keepdim=True)
    tmp38 = rsqrt_60.reshape(1, 1408, 1, 1)
    tmp40 = rsqrt_59.reshape(1, 1408, 1, 1)
    tmp39 = (tmp32 * tmp38)
    tmp41 = (tmp36 * tmp40)
    tmp42 = tmp18
    tmp47 = buf0.reshape(8, 1408, 1, 1)
    tmp51 = buf7
    tmp63 = buf14
    tmp43 = 0
    tmp44 = torch.clamp_min(tmp42, tmp43)
    tmp45 = 0.0
    tmp46 = (tmp44 <= tmp45)
    tmp48 = 0.02040816326530612
    tmp49 = (tmp47 * tmp48)
    tmp50 = torch.where(tmp46, tmp45, tmp49)
    tmp52 = (tmp51 - tmp10)
    tmp53 = 0.002551020408163265
    tmp54 = (tmp32 * tmp53)
    tmp55 = (tmp12 * tmp12)
    tmp56 = (tmp54 * tmp55)
    tmp57 = (tmp52 * tmp56)
    tmp58 = (tmp50 - tmp57)
    tmp59 = (tmp28 * tmp53)
    tmp60 = (tmp58 - tmp59)
    tmp61 = (tmp12 * tmp14)
    tmp62 = (tmp60 * tmp61)
    tmp64 = (tmp63 - tmp1)
    tmp65 = (tmp36 * tmp53)
    tmp66 = (tmp3 * tmp3)
    tmp67 = (tmp65 * tmp66)
    tmp68 = (tmp64 * tmp67)
    tmp69 = (tmp50 - tmp68)
    tmp70 = (tmp69 - tmp59)
    tmp71 = (tmp3 * tmp5)
    tmp72 = (tmp70 * tmp71)
    buf7.copy_(tmp62.reshape((8, 1408, 7, 7)))
    buf14.copy_(tmp72.reshape((8, 1408, 7, 7)))
    output_0 = tmp18.reshape(-1).as_strided((8, 1408, 7, 7), (68992, 49, 7, 1))
    output_1 = tmp28.reshape(-1).as_strided((1408,), (1,))
    output_2 = tmp28.reshape(-1).clone().as_strided((1408,), (1,))
    output_3 = tmp39.reshape(-1).as_strided((1408,), (1,))
    output_4 = tmp41.reshape(-1).as_strided((1408,), (1,))
    output_5 = buf7
    output_6 = buf14
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6,)

def make_inputs(device):
    getitem_119 = _tensor((1, 1408, 1, 1), (1408, 1, 1, 1), torch.float32, device, fill='normal')
    rsqrt_59 = _tensor((1, 1408, 1, 1), (1408, 1, 1, 1), torch.float32, device, fill='positive')
    primals_343 = _tensor((1408,), (1,), torch.float32, device, fill='normal')
    primals_344 = _tensor((1408,), (1,), torch.float32, device, fill='normal')
    getitem_121 = _tensor((1, 1408, 1, 1), (1408, 1, 1, 1), torch.float32, device, fill='normal')
    rsqrt_60 = _tensor((1, 1408, 1, 1), (1408, 1, 1, 1), torch.float32, device, fill='positive')
    primals_349 = _tensor((1408,), (1,), torch.float32, device, fill='normal')
    primals_350 = _tensor((1408,), (1,), torch.float32, device, fill='normal')
    buf14 = _tensor((8, 1408, 7, 7), (68992, 49, 7, 1), torch.float32, device, fill='normal')
    buf7 = _tensor((8, 1408, 7, 7), (68992, 49, 7, 1), torch.float32, device, fill='normal')
    buf0 = _tensor((8, 1408), (1408, 1), torch.float32, device, fill='normal')
    return (getitem_119, rsqrt_59, primals_343, primals_344, getitem_121, rsqrt_60, primals_349, primals_350, buf14, buf7, buf0,)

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
