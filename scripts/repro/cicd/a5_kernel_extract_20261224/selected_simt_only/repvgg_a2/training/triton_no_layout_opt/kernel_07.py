"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_5',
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
                     'triton_cache_hash': 'IRCULIWVUNZRYMNE6ZRWFKLDXUSX4BOSSAT5KU5L2VJV2MYCCPQA'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/g4/cg4j2uxypkk7klyxgmdxhaiddhte57mwa2qgddcth5b6nw4y7pjv.py',
 'wrapper_sha256': 'a5eab959180ca793a3dc914b54ab802bc79ce95020685e376155828b36b625e7',
 'dsl_sha256': 'e5618f53221078bc71f61b454711ab154f5728feff5fa0bda3e883461a80052a',
 'original_launch': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_5.run(buf123, '
                    'buf117, buf127, buf121, primals_114, primals_115, buf115, primals_108, primals_109, '
                    'primals_110, primals_111, primals_116, primals_117, primals_114, buf125, primals_115, '
                    'primals_108, buf119, primals_109, 384, 1568, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf123',
                            'in_out_ptr1': 'buf117',
                            'in_out_ptr2': 'buf127',
                            'in_ptr0': 'buf121',
                            'in_ptr1': 'primals_114',
                            'in_ptr2': 'primals_115',
                            'in_ptr3': 'buf115',
                            'in_ptr4': 'primals_108',
                            'in_ptr5': 'primals_109',
                            'in_ptr6': 'primals_110',
                            'in_ptr7': 'primals_111',
                            'in_ptr8': 'primals_116',
                            'in_ptr9': 'primals_117',
                            'out_ptr1': 'primals_114',
                            'out_ptr3': 'buf125',
                            'out_ptr5': 'primals_115',
                            'out_ptr7': 'primals_108',
                            'out_ptr9': 'buf119',
                            'out_ptr11': 'primals_109',
                            'xnumel': '384',
                            'r0_numel': '1568'},
 'original_stores': [{'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf123',
                      'value': 'tmp5',
                      'layout': 'channel',
                      'shape': (1, 384, 1, 1),
                      'stride': (384, 1, 384, 384)},
                     {'parameter': 'out_ptr1',
                      'launch_arg': 'primals_114',
                      'value': 'tmp11',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr3',
                      'launch_arg': 'buf125',
                      'value': 'tmp22',
                      'layout': 'channel',
                      'shape': (1, 384, 1, 1),
                      'stride': (384, 1, 384, 384)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'primals_115',
                      'value': 'tmp30',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf117',
                      'value': 'tmp36',
                      'layout': 'channel',
                      'shape': (1, 384, 1, 1),
                      'stride': (384, 1, 384, 384)},
                     {'parameter': 'out_ptr7',
                      'launch_arg': 'primals_108',
                      'value': 'tmp42',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr9',
                      'launch_arg': 'buf119',
                      'value': 'tmp53',
                      'layout': 'channel',
                      'shape': (1, 384, 1, 1),
                      'stride': (384, 1, 384, 384)},
                     {'parameter': 'out_ptr11',
                      'launch_arg': 'primals_109',
                      'value': 'tmp61',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr2',
                      'launch_arg': 'buf127',
                      'value': 'tmp81',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)}],
 'input_names': ['buf121',
                 'primals_114',
                 'primals_115',
                 'buf115',
                 'primals_108',
                 'primals_109',
                 'primals_110',
                 'primals_111',
                 'primals_116',
                 'primals_117'],
 'output_names': ['buf123',
                  'primals_114',
                  'buf125',
                  'primals_115',
                  'buf117',
                  'primals_108',
                  'buf119',
                  'primals_109',
                  'buf127'],
 'mutated_inputs': ['primals_114', 'primals_115', 'primals_108', 'primals_109'],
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr1': '*fp32', 'out_ptr3': '*fp32', 'out_ptr5': '*fp32', 'out_ptr7': '*fp32', 'out_ptr9': '*fp32', 'out_ptr11': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_5', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_ptr1', 'in_ptr2', 'in_ptr4', 'in_ptr5', 'out_ptr1', 'out_ptr11', 'out_ptr5', 'out_ptr7'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 14, 'num_store': 9, 'num_reduction': 4, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_5(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr1, out_ptr3, out_ptr5, out_ptr7, out_ptr9, out_ptr11, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp0 = tl.load(in_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tmp8 = tl.load(in_ptr1 + (x0), xmask)
    tmp4 = tl.full([1, 1], 1568.0, tl.float32)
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
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp12 = tl.load(in_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp13 = tmp12 - tmp5
        tmp14 = tmp13 * tmp13
        tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
        tmp17 = _tmp16 + tmp15
        _tmp16 = tl.where(r0_mask & xmask, tmp17, _tmp16)
    tmp16 = tl.sum(_tmp16, 1)[:, None]
    tmp27 = tl.load(in_ptr2 + (x0), xmask)
    tmp18 = tl.full([1, 1], 1568.0, tl.float32)
    tmp19 = (tmp16 / tmp18)
    tmp20 = tl.full([1, 1], 1e-05, tl.float32)
    tmp21 = tmp19 + tmp20
    tmp22 = libdevice.rsqrt(tmp21)
    tmp23 = tl.full([1, 1], 1.0006381620931717, tl.float32)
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
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp31 = tl.load(in_ptr3 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp32 = tl.broadcast_to(tmp31, [XBLOCK, R0_BLOCK])
        tmp34 = _tmp33 + tmp32
        _tmp33 = tl.where(r0_mask & xmask, tmp34, _tmp33)
    tmp33 = tl.sum(_tmp33, 1)[:, None]
    tmp39 = tl.load(in_ptr4 + (x0), xmask)
    tmp35 = tl.full([1, 1], 1568.0, tl.float32)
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
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp43 = tl.load(in_ptr3 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp44 = tmp43 - tmp36
        tmp45 = tmp44 * tmp44
        tmp46 = tl.broadcast_to(tmp45, [XBLOCK, R0_BLOCK])
        tmp48 = _tmp47 + tmp46
        _tmp47 = tl.where(r0_mask & xmask, tmp48, _tmp47)
    tmp47 = tl.sum(_tmp47, 1)[:, None]
    tmp58 = tl.load(in_ptr5 + (x0), xmask)
    tmp49 = tl.full([1, 1], 1568.0, tl.float32)
    tmp50 = (tmp47 / tmp49)
    tmp51 = tl.full([1, 1], 1e-05, tl.float32)
    tmp52 = tmp50 + tmp51
    tmp53 = libdevice.rsqrt(tmp52)
    tmp54 = tl.full([1, 1], 1.0006381620931717, tl.float32)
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
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp62 = tl.load(in_ptr3 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp69 = tl.load(in_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
        tl.store(in_out_ptr2 + (r0_1 + 196*x0 + 75264*r0_2), tmp81, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%convolution_15 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_15]
%buf122 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=buf122]
%getitem_39 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=getitem_39]
%copy__58 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=copy__58]
%add_108 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=add_108]
%buf124 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=buf124]
%copy__59 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=copy__59]
%add_109 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=add_109]
%convolution_14 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_14]
%buf116 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=buf116]
%getitem_37 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=getitem_37]
%copy__55 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=copy__55]
%add_103 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=add_103]
%buf118 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=buf118]
%copy__56 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=copy__56]
%add_104 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=add_104]
%primals_110 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_110]
%primals_111 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_111]
%primals_116 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_116]
%primals_117 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_117]
%add_111 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=add_111]
%var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_14, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_102 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_36, 1e-05), kwargs = {})
%rsqrt_18 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_102,), kwargs = {})
%sub_18 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_14, %getitem_37), kwargs = {})
%mul_126 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %rsqrt_18), kwargs = {})
%squeeze_54 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_37, [0, 2, 3]), kwargs = {})
%mul_127 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_54, 0.1), kwargs = {})
%mul_128 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_108, 0.9), kwargs = {})
%add_103 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_127, %mul_128), kwargs = {})
%squeeze_56 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_36, [0, 2, 3]), kwargs = {})
%mul_129 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_56, 1.0006381620931717), kwargs = {})
%mul_130 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_129, 0.1), kwargs = {})
%mul_131 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_109, 0.9), kwargs = {})
%add_104 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_130, %mul_131), kwargs = {})
%unsqueeze_72 : Tensor "f32[384, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_110, -1), kwargs = {})
%unsqueeze_73 : Tensor "f32[384, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_72, -1), kwargs = {})
%mul_132 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_126, %unsqueeze_73), kwargs = {})
%unsqueeze_74 : Tensor "f32[384, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_111, -1), kwargs = {})
%unsqueeze_75 : Tensor "f32[384, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_74, -1), kwargs = {})
%add_105 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_132, %unsqueeze_75), kwargs = {})
%var_mean_19 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_15, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_107 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_38, 1e-05), kwargs = {})
%rsqrt_19 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_107,), kwargs = {})
%sub_19 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %getitem_39), kwargs = {})
%mul_133 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %rsqrt_19), kwargs = {})
%squeeze_57 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_39, [0, 2, 3]), kwargs = {})
%mul_134 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_57, 0.1), kwargs = {})
%mul_135 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_114, 0.9), kwargs = {})
%add_108 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_134, %mul_135), kwargs = {})
%squeeze_59 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_38, [0, 2, 3]), kwargs = {})
%mul_136 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_59, 1.0006381620931717), kwargs = {})
%mul_137 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_136, 0.1), kwargs = {})
%mul_138 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_115, 0.9), kwargs = {})
%add_109 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_137, %mul_138), kwargs = {})
%unsqueeze_76 : Tensor "f32[384, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_116, -1), kwargs = {})
%unsqueeze_77 : Tensor "f32[384, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_76, -1), kwargs = {})
%mul_139 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_133, %unsqueeze_77), kwargs = {})
%unsqueeze_78 : Tensor "f32[384, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_117, -1), kwargs = {})
%unsqueeze_79 : Tensor "f32[384, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_78, -1), kwargs = {})
%add_110 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_139, %unsqueeze_79), kwargs = {})
%add_111 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %add_110), kwargs = {})
%relu_7 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=5] = call_function[target=torch.ops.aten.relu.default](args = (%add_111,), kwargs = {})
%copy__55 : Tensor "f32[384][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_108, %add_103), kwargs = {})
%copy__56 : Tensor "f32[384][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_109, %add_104), kwargs = {})
%copy__58 : Tensor "f32[384][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_114, %add_108), kwargs = {})
%copy__59 : Tensor "f32[384][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_115, %add_109), kwargs = {})
return %buf122,%getitem_39,%add_108,%buf535,%buf124,%rsqrt_19,%add_109,%buf538,%buf116,%getitem_37,%add_103,%buf527,%buf118,%rsqrt_18,%add_104,%buf530,%add_111,%relu_7'''

INPUT_SPECS = [{'name': 'buf121',
  'original_parameter': 'in_ptr0',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'primals_114',
  'original_parameter': 'in_ptr1',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_115',
  'original_parameter': 'in_ptr2',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf115',
  'original_parameter': 'in_ptr3',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'primals_108',
  'original_parameter': 'in_ptr4',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_109',
  'original_parameter': 'in_ptr5',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_110',
  'original_parameter': 'in_ptr6',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_111',
  'original_parameter': 'in_ptr7',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_116',
  'original_parameter': 'in_ptr8',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_117',
  'original_parameter': 'in_ptr9',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(buf121, primals_114, primals_115, buf115, primals_108, primals_109, primals_110, primals_111, primals_116, primals_117):
    tmp0 = buf121
    tmp1 = tmp0
    _tmp2 = tmp1
    tmp2 = torch.sum(_tmp2, dim=(0, 2, 3), keepdim=True)
    tmp8 = primals_114.reshape(1, 384, 1, 1)
    tmp4 = 1568.0
    tmp5 = (tmp2 / tmp4)
    tmp6 = 0.1
    tmp7 = (tmp5 * tmp6)
    tmp9 = 0.9
    tmp10 = (tmp8 * tmp9)
    tmp11 = (tmp7 + tmp10)
    tmp12 = buf121
    tmp13 = (tmp12 - tmp5)
    tmp14 = (tmp13 * tmp13)
    tmp15 = tmp14
    _tmp16 = tmp15
    tmp16 = torch.sum(_tmp16, dim=(0, 2, 3), keepdim=True)
    tmp27 = primals_115.reshape(1, 384, 1, 1)
    tmp18 = 1568.0
    tmp19 = (tmp16 / tmp18)
    tmp20 = 1e-05
    tmp21 = (tmp19 + tmp20)
    tmp22 = torch.rsqrt(tmp21)
    tmp23 = 1.0006381620931717
    tmp24 = (tmp19 * tmp23)
    tmp25 = 0.1
    tmp26 = (tmp24 * tmp25)
    tmp28 = 0.9
    tmp29 = (tmp27 * tmp28)
    tmp30 = (tmp26 + tmp29)
    tmp31 = buf115
    tmp32 = tmp31
    _tmp33 = tmp32
    tmp33 = torch.sum(_tmp33, dim=(0, 2, 3), keepdim=True)
    tmp39 = primals_108.reshape(1, 384, 1, 1)
    tmp35 = 1568.0
    tmp36 = (tmp33 / tmp35)
    tmp37 = 0.1
    tmp38 = (tmp36 * tmp37)
    tmp40 = 0.9
    tmp41 = (tmp39 * tmp40)
    tmp42 = (tmp38 + tmp41)
    tmp43 = buf115
    tmp44 = (tmp43 - tmp36)
    tmp45 = (tmp44 * tmp44)
    tmp46 = tmp45
    _tmp47 = tmp46
    tmp47 = torch.sum(_tmp47, dim=(0, 2, 3), keepdim=True)
    tmp58 = primals_109.reshape(1, 384, 1, 1)
    tmp49 = 1568.0
    tmp50 = (tmp47 / tmp49)
    tmp51 = 1e-05
    tmp52 = (tmp50 + tmp51)
    tmp53 = torch.rsqrt(tmp52)
    tmp54 = 1.0006381620931717
    tmp55 = (tmp50 * tmp54)
    tmp56 = 0.1
    tmp57 = (tmp55 * tmp56)
    tmp59 = 0.9
    tmp60 = (tmp58 * tmp59)
    tmp61 = (tmp57 + tmp60)
    tmp65 = primals_110.reshape(1, 384, 1, 1)
    tmp67 = primals_111.reshape(1, 384, 1, 1)
    tmp75 = primals_116.reshape(1, 384, 1, 1)
    tmp77 = primals_117.reshape(1, 384, 1, 1)
    tmp62 = buf115
    tmp69 = buf121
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
    primals_114.copy_(tmp11.reshape((384,)))
    primals_115.copy_(tmp30.reshape((384,)))
    primals_108.copy_(tmp42.reshape((384,)))
    primals_109.copy_(tmp61.reshape((384,)))
    output_0 = tmp5.reshape(-1).as_strided((1, 384, 1, 1), (384, 1, 384, 384))
    output_1 = primals_114
    output_2 = tmp22.reshape(-1).as_strided((1, 384, 1, 1), (384, 1, 384, 384))
    output_3 = primals_115
    output_4 = tmp36.reshape(-1).as_strided((1, 384, 1, 1), (384, 1, 384, 384))
    output_5 = primals_108
    output_6 = tmp53.reshape(-1).as_strided((1, 384, 1, 1), (384, 1, 384, 384))
    output_7 = primals_109
    output_8 = tmp81.reshape(-1).as_strided((8, 384, 14, 14), (75264, 196, 14, 1))
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6, output_7, output_8,)

def make_inputs(device):
    buf121 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    primals_114 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_115 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    buf115 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    primals_108 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_109 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    primals_110 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_111 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_116 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    primals_117 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    return (buf121, primals_114, primals_115, buf115, primals_108, primals_109, primals_110, primals_111, primals_116, primals_117,)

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
