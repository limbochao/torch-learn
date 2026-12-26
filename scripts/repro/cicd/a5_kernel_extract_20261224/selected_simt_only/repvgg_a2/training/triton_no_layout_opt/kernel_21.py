"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused_add_native_batch_norm_backward_threshold_backward_13',
 'model': 'repvgg_a2',
 'scenario': 'training',
 'variant': 'triton_no_layout_opt',
 'layout_optimization': False,
 'capture_category': 'acc_runs',
 'npu_kernel_type': 'simd_simt_mix',
 'selected_config': {'XBLOCK': 2,
                     'compile_mode': 'simt_only',
                     'multibuffer': False,
                     'split_axis': [0],
                     'split_blocks': [2],
                     'R0_BLOCK': 1024,
                     'num_warps': 8,
                     'num_stages': 2,
                     'configs_hash': '955b84ae5ea39ad21f61f699e15323f072807f485a204007bda1a148c3a2d2c0',
                     'found_by_coordesc': False,
                     'time_taken_ms': 0,
                     'triton_cache_hash': 'KYB4LPDDDLENDGXQTHXJRURTBXUK3A5LWEPL5WFALMMZQEZW54SA'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/ea/ceanwpz2oaoitw44unzlgnubjzii43ier7bvrimfmsvawjqhjilc.py',
 'wrapper_sha256': '9440baa2cdc632b1f9166573481577b491d939330bc0a0b31d53913e3a9cd0fc',
 'dsl_sha256': 'fdcaaf1c772c4847f046d88fa31f430c5a1d4eadb3842f831807b537554b8bdb',
 'original_launch': 'triton_red_fused_add_native_batch_norm_backward_threshold_backward_13.run(buf376, '
                    'buf382, relu, buf364, buf372, unsqueeze_954, unsqueeze_966, squeeze_4, squeeze_1, '
                    'primals_12, primals_6, buf374, buf380, buf377, buf383, 64, 100352, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf376',
                            'in_out_ptr1': 'buf382',
                            'in_ptr0': 'relu',
                            'in_ptr1': 'buf364',
                            'in_ptr2': 'buf372',
                            'in_ptr3': 'unsqueeze_954',
                            'in_ptr4': 'unsqueeze_966',
                            'in_ptr5': 'squeeze_4',
                            'in_ptr6': 'squeeze_1',
                            'in_ptr7': 'primals_12',
                            'in_ptr8': 'primals_6',
                            'out_ptr0': 'buf374',
                            'out_ptr2': 'buf380',
                            'out_ptr4': 'buf377',
                            'out_ptr5': 'buf383',
                            'xnumel': '64',
                            'r0_numel': '100352'},
 'original_stores': [{'parameter': 'out_ptr0',
                      'launch_arg': 'buf374',
                      'value': 'tmp8',
                      'layout': 'channel',
                      'shape': (64,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr2',
                      'launch_arg': 'buf380',
                      'value': 'tmp8',
                      'layout': 'channel',
                      'shape': (64,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr4',
                      'launch_arg': 'buf377',
                      'value': 'tmp25',
                      'layout': 'channel',
                      'shape': (64,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'buf383',
                      'value': 'tmp27',
                      'layout': 'channel',
                      'shape': (64,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf376',
                      'value': 'tmp48',
                      'layout': 'nchw',
                      'shape': (8, 64, 112, 112),
                      'stride': (802816, 12544, 112, 1)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf382',
                      'value': 'tmp60',
                      'layout': 'nchw',
                      'shape': (8, 64, 112, 112),
                      'stride': (802816, 12544, 112, 1)}],
 'input_names': ['unsqueeze_954',
                 'unsqueeze_966',
                 'relu',
                 'buf364',
                 'buf372',
                 'buf376',
                 'buf382',
                 'squeeze_4',
                 'squeeze_1',
                 'primals_12',
                 'primals_6'],
 'output_names': ['buf374', 'buf380', 'buf377', 'buf383', 'buf376', 'buf382'],
 'mutated_inputs': ['buf376', 'buf382'],
 'shape': (8, 64, 112, 112),
 'xnumel': 64,
 'r0_numel': 100352,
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
    size_hints={'x': 64, 'r0_': 131072},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_native_batch_norm_backward_threshold_backward_13', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 6, 'num_reduction': 4, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused_add_native_batch_norm_backward_threshold_backward_13(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, out_ptr2, out_ptr4, out_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 100352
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
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 12544)
        r0_2 = r0_index // 12544
        tmp0 = tl.load(in_ptr0 + (r0_1 + 12544*x0 + 802816*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr1 + (r0_1 + 12544*x0 + 802816*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp4 = tl.load(in_ptr2 + (r0_1 + 12544*x0 + 802816*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp10 = tl.load(in_out_ptr0 + (r0_1 + 12544*x0 + 802816*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp17 = tl.load(in_out_ptr1 + (r0_1 + 12544*x0 + 802816*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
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
    tmp8 = tl.sum(_tmp8, 1)[:, None]
    tmp15 = tl.sum(_tmp15, 1)[:, None]
    tmp22 = tl.sum(_tmp22, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp8, xmask)
    tl.store(out_ptr2 + (x0), tmp8, xmask)
    tmp24 = tl.load(in_ptr5 + (x0), xmask)
    tmp26 = tl.load(in_ptr6 + (x0), xmask)
    tmp25 = tmp15 * tmp24
    tmp27 = tmp22 * tmp26
    tl.store(out_ptr4 + (x0), tmp25, xmask)
    tl.store(out_ptr5 + (x0), tmp27, xmask)
    tmp39 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp46 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp52 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp58 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 12544)
        r0_2 = r0_index // 12544
        tmp28 = tl.load(in_ptr0 + (r0_1 + 12544*x0 + 802816*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp31 = tl.load(in_ptr1 + (r0_1 + 12544*x0 + 802816*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp32 = tl.load(in_ptr2 + (r0_1 + 12544*x0 + 802816*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp35 = tl.load(in_out_ptr0 + (r0_1 + 12544*x0 + 802816*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp49 = tl.load(in_out_ptr1 + (r0_1 + 12544*x0 + 802816*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp29 = tl.full([1, 1], 0.0, tl.float32)
        tmp30 = tmp28 <= tmp29
        tmp33 = tmp31 + tmp32
        tmp34 = tl.where(tmp30, tmp29, tmp33)
        tmp36 = tmp35 - tmp11
        tmp37 = tl.full([1, 1], 9.964923469387754e-06, tl.float32)
        tmp38 = tmp15 * tmp37
        tmp40 = tmp39 * tmp39
        tmp41 = tmp38 * tmp40
        tmp42 = tmp36 * tmp41
        tmp43 = tmp34 - tmp42
        tmp44 = tmp8 * tmp37
        tmp45 = tmp43 - tmp44
        tmp47 = tmp39 * tmp46
        tmp48 = tmp45 * tmp47
        tmp50 = tmp49 - tmp18
        tmp51 = tmp22 * tmp37
        tmp53 = tmp52 * tmp52
        tmp54 = tmp51 * tmp53
        tmp55 = tmp50 * tmp54
        tmp56 = tmp34 - tmp55
        tmp57 = tmp56 - tmp44
        tmp59 = tmp52 * tmp58
        tmp60 = tmp57 * tmp59
        tl.store(in_out_ptr0 + (r0_1 + 12544*x0 + 802816*r0_2), tmp48, r0_mask & xmask)
        tl.store(in_out_ptr1 + (r0_1 + 12544*x0 + 802816*r0_2), tmp60, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%relu : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0" = PlaceHolder[target=relu]
%getitem_242 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0" = PlaceHolder[target=getitem_242]
%getitem_245 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0" = PlaceHolder[target=getitem_245]
%convolution_1 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0" = PlaceHolder[target=convolution_1]
%unsqueeze_954 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_954]
%convolution : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0" = PlaceHolder[target=convolution]
%unsqueeze_966 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]npu:0" = PlaceHolder[target=unsqueeze_966]
%sum_121 : Tensor "f32[64][1]npu:0" = PlaceHolder[target=sum_121]
%squeeze_4 : Tensor "f32[64][1]npu:0" = PlaceHolder[target=squeeze_4]
%sum_123 : Tensor "f32[64][1]npu:0" = PlaceHolder[target=sum_123]
%squeeze_1 : Tensor "f32[64][1]npu:0" = PlaceHolder[target=squeeze_1]
%sum_120 : Tensor "f32[64][1]npu:0" = PlaceHolder[target=sum_120]
%primals_12 : Tensor "f32[64][1]npu:0" = PlaceHolder[target=primals_12]
%sum_122 : Tensor "f32[64][1]npu:0" = PlaceHolder[target=sum_122]
%primals_6 : Tensor "f32[64][1]npu:0" = PlaceHolder[target=primals_6]
%full_default : Tensor "f32[][]npu:0"[num_users=22] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
%add_381 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_242, %getitem_245), kwargs = {})
%le_21 : Tensor "b8[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {})
%where_21 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=6] = call_function[target=torch.ops.aten.where.self](args = (%le_21, %full_default, %add_381), kwargs = {})
%sum_120 : Tensor "f32[64][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_21, [0, 2, 3]), kwargs = {})
%sub_297 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %unsqueeze_954), kwargs = {})
%mul_958 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_21, %sub_297), kwargs = {})
%sum_121 : Tensor "f32[64][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_958, [0, 2, 3]), kwargs = {})
%mul_959 : Tensor "f32[64][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_120, 9.964923469387754e-06), kwargs = {})
%unsqueeze_955 : Tensor "f32[1, 64][64, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_959, 0), kwargs = {})
%unsqueeze_956 : Tensor "f32[1, 64, 1][64, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_955, 2), kwargs = {})
%unsqueeze_957 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_956, 3), kwargs = {})
%mul_960 : Tensor "f32[64][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_121, 9.964923469387754e-06), kwargs = {})
%mul_961 : Tensor "f32[64][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_4, %squeeze_4), kwargs = {})
%mul_962 : Tensor "f32[64][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_960, %mul_961), kwargs = {})
%unsqueeze_958 : Tensor "f32[1, 64][64, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_962, 0), kwargs = {})
%unsqueeze_959 : Tensor "f32[1, 64, 1][64, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_958, 2), kwargs = {})
%unsqueeze_960 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_959, 3), kwargs = {})
%mul_963 : Tensor "f32[64][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_4, %primals_12), kwargs = {})
%unsqueeze_961 : Tensor "f32[1, 64][64, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_963, 0), kwargs = {})
%unsqueeze_962 : Tensor "f32[1, 64, 1][64, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_961, 2), kwargs = {})
%unsqueeze_963 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_962, 3), kwargs = {})
%mul_964 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_297, %unsqueeze_960), kwargs = {})
%sub_299 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_21, %mul_964), kwargs = {})
%sub_300 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_299, %unsqueeze_957), kwargs = {})
%mul_965 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_300, %unsqueeze_963), kwargs = {})
%mul_966 : Tensor "f32[64][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_121, %squeeze_4), kwargs = {})
%sum_122 : Tensor "f32[64][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_21, [0, 2, 3]), kwargs = {})
%sub_301 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_966), kwargs = {})
%mul_967 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_21, %sub_301), kwargs = {})
%sum_123 : Tensor "f32[64][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_967, [0, 2, 3]), kwargs = {})
%mul_968 : Tensor "f32[64][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_122, 9.964923469387754e-06), kwargs = {})
%unsqueeze_967 : Tensor "f32[1, 64][64, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_968, 0), kwargs = {})
%unsqueeze_968 : Tensor "f32[1, 64, 1][64, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_967, 2), kwargs = {})
%unsqueeze_969 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_968, 3), kwargs = {})
%mul_969 : Tensor "f32[64][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_123, 9.964923469387754e-06), kwargs = {})
%mul_970 : Tensor "f32[64][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_1, %squeeze_1), kwargs = {})
%mul_971 : Tensor "f32[64][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_969, %mul_970), kwargs = {})
%unsqueeze_970 : Tensor "f32[1, 64][64, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_971, 0), kwargs = {})
%unsqueeze_971 : Tensor "f32[1, 64, 1][64, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_970, 2), kwargs = {})
%unsqueeze_972 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_971, 3), kwargs = {})
%mul_972 : Tensor "f32[64][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_1, %primals_6), kwargs = {})
%unsqueeze_973 : Tensor "f32[1, 64][64, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_972, 0), kwargs = {})
%unsqueeze_974 : Tensor "f32[1, 64, 1][64, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_973, 2), kwargs = {})
%unsqueeze_975 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_974, 3), kwargs = {})
%mul_973 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_301, %unsqueeze_972), kwargs = {})
%sub_303 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_21, %mul_973), kwargs = {})
%sub_304 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_303, %unsqueeze_969), kwargs = {})
%mul_974 : Tensor "f32[8, 64, 112, 112][802816, 12544, 112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_304, %unsqueeze_975), kwargs = {})
%mul_975 : Tensor "f32[64][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_123, %squeeze_1), kwargs = {})
return %sum_120,%sum_121,%sum_122,%sum_123,%mul_966,%mul_975,%mul_965,%mul_974'''

INPUT_SPECS = [{'name': 'unsqueeze_954',
  'original_parameter': 'in_ptr3',
  'shape': (1, 64, 1, 1),
  'stride': (64, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'unsqueeze_966',
  'original_parameter': 'in_ptr4',
  'shape': (1, 64, 1, 1),
  'stride': (64, 1, 1, 1),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'relu',
  'original_parameter': 'in_ptr0',
  'shape': (8, 64, 112, 112),
  'stride': (802816, 12544, 112, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': True,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf364',
  'original_parameter': 'in_ptr1',
  'shape': (8, 64, 112, 112),
  'stride': (802816, 12544, 112, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf372',
  'original_parameter': 'in_ptr2',
  'shape': (8, 64, 112, 112),
  'stride': (802816, 12544, 112, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'buf376',
  'original_parameter': 'in_out_ptr0',
  'shape': (8, 64, 112, 112),
  'stride': (802816, 12544, 112, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf382',
  'original_parameter': 'in_out_ptr1',
  'shape': (8, 64, 112, 112),
  'stride': (802816, 12544, 112, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_4',
  'original_parameter': 'in_ptr5',
  'shape': (64,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'squeeze_1',
  'original_parameter': 'in_ptr6',
  'shape': (64,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_12',
  'original_parameter': 'in_ptr7',
  'shape': (64,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_6',
  'original_parameter': 'in_ptr8',
  'shape': (64,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(unsqueeze_954, unsqueeze_966, relu, buf364, buf372, buf376, buf382, squeeze_4, squeeze_1, primals_12, primals_6):
    tmp11 = unsqueeze_954.reshape(1, 64, 1, 1)
    tmp18 = unsqueeze_966.reshape(1, 64, 1, 1)
    tmp0 = relu
    tmp3 = buf364
    tmp4 = buf372
    tmp10 = buf376
    tmp17 = buf382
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
    tmp8 = torch.sum(_tmp8, dim=(0, 2, 3), keepdim=True)
    tmp15 = torch.sum(_tmp15, dim=(0, 2, 3), keepdim=True)
    tmp22 = torch.sum(_tmp22, dim=(0, 2, 3), keepdim=True)
    tmp24 = squeeze_4.reshape(1, 64, 1, 1)
    tmp26 = squeeze_1.reshape(1, 64, 1, 1)
    tmp25 = (tmp15 * tmp24)
    tmp27 = (tmp22 * tmp26)
    tmp39 = squeeze_4.reshape(1, 64, 1, 1)
    tmp46 = primals_12.reshape(1, 64, 1, 1)
    tmp52 = squeeze_1.reshape(1, 64, 1, 1)
    tmp58 = primals_6.reshape(1, 64, 1, 1)
    tmp28 = relu
    tmp31 = buf364
    tmp32 = buf372
    tmp35 = buf376
    tmp49 = buf382
    tmp29 = 0.0
    tmp30 = (tmp28 <= tmp29)
    tmp33 = (tmp31 + tmp32)
    tmp34 = torch.where(tmp30, tmp29, tmp33)
    tmp36 = (tmp35 - tmp11)
    tmp37 = 9.964923469387754e-06
    tmp38 = (tmp15 * tmp37)
    tmp40 = (tmp39 * tmp39)
    tmp41 = (tmp38 * tmp40)
    tmp42 = (tmp36 * tmp41)
    tmp43 = (tmp34 - tmp42)
    tmp44 = (tmp8 * tmp37)
    tmp45 = (tmp43 - tmp44)
    tmp47 = (tmp39 * tmp46)
    tmp48 = (tmp45 * tmp47)
    tmp50 = (tmp49 - tmp18)
    tmp51 = (tmp22 * tmp37)
    tmp53 = (tmp52 * tmp52)
    tmp54 = (tmp51 * tmp53)
    tmp55 = (tmp50 * tmp54)
    tmp56 = (tmp34 - tmp55)
    tmp57 = (tmp56 - tmp44)
    tmp59 = (tmp52 * tmp58)
    tmp60 = (tmp57 * tmp59)
    buf376.copy_(tmp48.reshape((8, 64, 112, 112)))
    buf382.copy_(tmp60.reshape((8, 64, 112, 112)))
    output_0 = tmp8.reshape(-1).as_strided((64,), (1,))
    output_1 = tmp8.reshape(-1).clone().as_strided((64,), (1,))
    output_2 = tmp25.reshape(-1).as_strided((64,), (1,))
    output_3 = tmp27.reshape(-1).as_strided((64,), (1,))
    output_4 = buf376
    output_5 = buf382
    return (output_0, output_1, output_2, output_3, output_4, output_5,)

def make_inputs(device):
    unsqueeze_954 = _tensor((1, 64, 1, 1), (64, 1, 1, 1), torch.float32, device, fill='normal')
    unsqueeze_966 = _tensor((1, 64, 1, 1), (64, 1, 1, 1), torch.float32, device, fill='normal')
    relu = _tensor((8, 64, 112, 112), (802816, 12544, 112, 1), torch.float32, device, fill='normal')
    relu.clamp_min_(0.0)
    buf364 = _tensor((8, 64, 112, 112), (802816, 12544, 112, 1), torch.float32, device, fill='normal')
    buf372 = _tensor((8, 64, 112, 112), (802816, 12544, 112, 1), torch.float32, device, fill='normal')
    buf376 = _tensor((8, 64, 112, 112), (802816, 12544, 112, 1), torch.float32, device, fill='normal')
    buf382 = _tensor((8, 64, 112, 112), (802816, 12544, 112, 1), torch.float32, device, fill='normal')
    squeeze_4 = _tensor((64,), (1,), torch.float32, device, fill='positive')
    squeeze_1 = _tensor((64,), (1,), torch.float32, device, fill='positive')
    primals_12 = _tensor((64,), (1,), torch.float32, device, fill='normal')
    primals_6 = _tensor((64,), (1,), torch.float32, device, fill='normal')
    return (unsqueeze_954, unsqueeze_966, relu, buf364, buf372, buf376, buf382, squeeze_4, squeeze_1, primals_12, primals_6,)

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
