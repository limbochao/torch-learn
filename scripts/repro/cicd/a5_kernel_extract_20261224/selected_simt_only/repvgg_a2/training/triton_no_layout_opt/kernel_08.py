"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_6',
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
                     'triton_cache_hash': 'VDGM7EC2SX6MG6HBEIXE6SEWFXPH6NA5LRD6NIHUHNYS45GNPR5A'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/g4/cg4j2uxypkk7klyxgmdxhaiddhte57mwa2qgddcth5b6nw4y7pjv.py',
 'wrapper_sha256': 'a5eab959180ca793a3dc914b54ab802bc79ce95020685e376155828b36b625e7',
 'dsl_sha256': '63fb6a473af50acddb96746b1c4e2567581bba9a01f9953682e6ff171b111d9f',
 'original_launch': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_6.run(buf141, '
                    'buf135, buf129, buf145, buf139, primals_131, primals_132, buf133, primals_125, '
                    'primals_126, buf127, primals_119, primals_120, primals_127, primals_128, primals_133, '
                    'primals_134, primals_121, primals_122, primals_131, buf143, primals_132, primals_125, '
                    'buf137, primals_126, primals_119, buf131, primals_120, 384, 1568, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf141',
                            'in_out_ptr1': 'buf135',
                            'in_out_ptr2': 'buf129',
                            'in_out_ptr3': 'buf145',
                            'in_ptr0': 'buf139',
                            'in_ptr1': 'primals_131',
                            'in_ptr2': 'primals_132',
                            'in_ptr3': 'buf133',
                            'in_ptr4': 'primals_125',
                            'in_ptr5': 'primals_126',
                            'in_ptr6': 'buf127',
                            'in_ptr7': 'primals_119',
                            'in_ptr8': 'primals_120',
                            'in_ptr9': 'primals_127',
                            'in_ptr10': 'primals_128',
                            'in_ptr11': 'primals_133',
                            'in_ptr12': 'primals_134',
                            'in_ptr13': 'primals_121',
                            'in_ptr14': 'primals_122',
                            'out_ptr1': 'primals_131',
                            'out_ptr3': 'buf143',
                            'out_ptr5': 'primals_132',
                            'out_ptr7': 'primals_125',
                            'out_ptr9': 'buf137',
                            'out_ptr11': 'primals_126',
                            'out_ptr13': 'primals_119',
                            'out_ptr15': 'buf131',
                            'out_ptr17': 'primals_120',
                            'xnumel': '384',
                            'r0_numel': '1568'},
 'original_stores': [{'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf141',
                      'value': 'tmp5',
                      'layout': 'channel',
                      'shape': (1, 384, 1, 1),
                      'stride': (384, 1, 384, 384)},
                     {'parameter': 'out_ptr1',
                      'launch_arg': 'primals_131',
                      'value': 'tmp11',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr3',
                      'launch_arg': 'buf143',
                      'value': 'tmp22',
                      'layout': 'channel',
                      'shape': (1, 384, 1, 1),
                      'stride': (384, 1, 384, 384)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'primals_132',
                      'value': 'tmp30',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf135',
                      'value': 'tmp36',
                      'layout': 'channel',
                      'shape': (1, 384, 1, 1),
                      'stride': (384, 1, 384, 384)},
                     {'parameter': 'out_ptr7',
                      'launch_arg': 'primals_125',
                      'value': 'tmp42',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr9',
                      'launch_arg': 'buf137',
                      'value': 'tmp53',
                      'layout': 'channel',
                      'shape': (1, 384, 1, 1),
                      'stride': (384, 1, 384, 384)},
                     {'parameter': 'out_ptr11',
                      'launch_arg': 'primals_126',
                      'value': 'tmp61',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr2',
                      'launch_arg': 'buf129',
                      'value': 'tmp67',
                      'layout': 'channel',
                      'shape': (1, 384, 1, 1),
                      'stride': (384, 1, 384, 384)},
                     {'parameter': 'out_ptr13',
                      'launch_arg': 'primals_119',
                      'value': 'tmp73',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr15',
                      'launch_arg': 'buf131',
                      'value': 'tmp84',
                      'layout': 'channel',
                      'shape': (1, 384, 1, 1),
                      'stride': (384, 1, 384, 384)},
                     {'parameter': 'out_ptr17',
                      'launch_arg': 'primals_120',
                      'value': 'tmp92',
                      'layout': 'channel',
                      'shape': (384,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr3',
                      'launch_arg': 'buf145',
                      'value': 'tmp123',
                      'layout': 'nchw',
                      'shape': (8, 384, 14, 14),
                      'stride': (75264, 196, 14, 1)}],
 'input_names': ['buf139',
                 'primals_131',
                 'primals_132',
                 'buf133',
                 'primals_125',
                 'primals_126',
                 'buf127',
                 'primals_119',
                 'primals_120',
                 'primals_127',
                 'primals_128',
                 'primals_133',
                 'primals_134',
                 'primals_121',
                 'primals_122'],
 'output_names': ['buf141',
                  'primals_131',
                  'buf143',
                  'primals_132',
                  'buf135',
                  'primals_125',
                  'buf137',
                  'primals_126',
                  'buf129',
                  'primals_119',
                  'buf131',
                  'primals_120',
                  'buf145'],
 'mutated_inputs': ['primals_131', 'primals_132', 'primals_125', 'primals_126', 'primals_119', 'primals_120'],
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_out_ptr3': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'out_ptr1': '*fp32', 'out_ptr3': '*fp32', 'out_ptr5': '*fp32', 'out_ptr7': '*fp32', 'out_ptr9': '*fp32', 'out_ptr11': '*fp32', 'out_ptr13': '*fp32', 'out_ptr15': '*fp32', 'out_ptr17': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_6', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_out_ptr3', 'in_ptr1', 'in_ptr2', 'in_ptr4', 'in_ptr5', 'in_ptr7', 'in_ptr8', 'out_ptr1', 'out_ptr11', 'out_ptr13', 'out_ptr17', 'out_ptr5', 'out_ptr7'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 21, 'num_store': 13, 'num_reduction': 6, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_6(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_out_ptr3, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr1, out_ptr3, out_ptr5, out_ptr7, out_ptr9, out_ptr11, out_ptr13, out_ptr15, out_ptr17, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    _tmp64 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp62 = tl.load(in_ptr6 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp63 = tl.broadcast_to(tmp62, [XBLOCK, R0_BLOCK])
        tmp65 = _tmp64 + tmp63
        _tmp64 = tl.where(r0_mask & xmask, tmp65, _tmp64)
    tmp64 = tl.sum(_tmp64, 1)[:, None]
    tmp70 = tl.load(in_ptr7 + (x0), xmask)
    tmp66 = tl.full([1, 1], 1568.0, tl.float32)
    tmp67 = (tmp64 / tmp66)
    tmp68 = tl.full([1, 1], 0.1, tl.float32)
    tmp69 = tmp67 * tmp68
    tmp71 = tl.full([1, 1], 0.9, tl.float32)
    tmp72 = tmp70 * tmp71
    tmp73 = tmp69 + tmp72
    tl.store(in_out_ptr2 + (x0), tmp67, xmask)
    tl.store(out_ptr13 + (x0), tmp73, xmask)
    _tmp78 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp74 = tl.load(in_ptr6 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp75 = tmp74 - tmp67
        tmp76 = tmp75 * tmp75
        tmp77 = tl.broadcast_to(tmp76, [XBLOCK, R0_BLOCK])
        tmp79 = _tmp78 + tmp77
        _tmp78 = tl.where(r0_mask & xmask, tmp79, _tmp78)
    tmp78 = tl.sum(_tmp78, 1)[:, None]
    tmp89 = tl.load(in_ptr8 + (x0), xmask)
    tmp80 = tl.full([1, 1], 1568.0, tl.float32)
    tmp81 = (tmp78 / tmp80)
    tmp82 = tl.full([1, 1], 1e-05, tl.float32)
    tmp83 = tmp81 + tmp82
    tmp84 = libdevice.rsqrt(tmp83)
    tmp85 = tl.full([1, 1], 1.0006381620931717, tl.float32)
    tmp86 = tmp81 * tmp85
    tmp87 = tl.full([1, 1], 0.1, tl.float32)
    tmp88 = tmp86 * tmp87
    tmp90 = tl.full([1, 1], 0.9, tl.float32)
    tmp91 = tmp89 * tmp90
    tmp92 = tmp88 + tmp91
    tl.store(out_ptr15 + (x0), tmp84, xmask)
    tl.store(out_ptr17 + (x0), tmp92, xmask)
    tmp99 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp101 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    tmp109 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp111 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    tmp117 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
    tmp119 = tl.load(in_ptr14 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 196)
        r0_2 = r0_index // 196
        tmp93 = tl.load(in_ptr3 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp103 = tl.load(in_ptr0 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp114 = tl.load(in_ptr6 + (r0_1 + 196*x0 + 75264*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp94 = tmp93 - tmp36
        tmp95 = (tmp47 / tmp80)
        tmp96 = tmp95 + tmp82
        tmp97 = libdevice.rsqrt(tmp96)
        tmp98 = tmp94 * tmp97
        tmp100 = tmp98 * tmp99
        tmp102 = tmp100 + tmp101
        tmp104 = tmp103 - tmp5
        tmp105 = (tmp16 / tmp80)
        tmp106 = tmp105 + tmp82
        tmp107 = libdevice.rsqrt(tmp106)
        tmp108 = tmp104 * tmp107
        tmp110 = tmp108 * tmp109
        tmp112 = tmp110 + tmp111
        tmp113 = tmp102 + tmp112
        tmp115 = tmp114 - tmp67
        tmp116 = tmp115 * tmp84
        tmp118 = tmp116 * tmp117
        tmp120 = tmp118 + tmp119
        tmp121 = tmp113 + tmp120
        tmp122 = tl.full([1, 1], 0, tl.int32)
        tmp123 = triton_helpers.maximum(tmp122, tmp121)
        tl.store(in_out_ptr3 + (r0_1 + 196*x0 + 75264*r0_2), tmp123, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%convolution_17 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_17]
%buf140 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=buf140]
%getitem_45 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=getitem_45]
%copy__67 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=copy__67]
%add_124 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=add_124]
%buf142 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=buf142]
%copy__68 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=copy__68]
%add_125 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=add_125]
%convolution_16 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=convolution_16]
%buf134 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=buf134]
%getitem_43 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=getitem_43]
%copy__64 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=copy__64]
%add_119 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=add_119]
%buf136 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=buf136]
%copy__65 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=copy__65]
%add_120 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=add_120]
%relu_7 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=relu_7]
%buf128 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=buf128]
%getitem_41 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=getitem_41]
%copy__61 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=copy__61]
%add_114 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=add_114]
%buf130 : Tensor "f32[1, 384, 1, 1][384, 1, 384, 384]npu:0" = PlaceHolder[target=buf130]
%copy__62 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=copy__62]
%add_115 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=add_115]
%primals_127 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_127]
%primals_128 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_128]
%primals_133 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_133]
%primals_134 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_134]
%add_127 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0" = PlaceHolder[target=add_127]
%primals_121 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_121]
%primals_122 : Tensor "f32[384][1]npu:0" = PlaceHolder[target=primals_122]
%var_mean_20 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%relu_7, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_113 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_40, 1e-05), kwargs = {})
%rsqrt_20 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_113,), kwargs = {})
%sub_20 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_7, %getitem_41), kwargs = {})
%mul_140 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_20, %rsqrt_20), kwargs = {})
%squeeze_60 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_41, [0, 2, 3]), kwargs = {})
%mul_141 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_60, 0.1), kwargs = {})
%mul_142 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_119, 0.9), kwargs = {})
%add_114 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_141, %mul_142), kwargs = {})
%squeeze_62 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_40, [0, 2, 3]), kwargs = {})
%mul_143 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_62, 1.0006381620931717), kwargs = {})
%mul_144 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_143, 0.1), kwargs = {})
%mul_145 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_120, 0.9), kwargs = {})
%add_115 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_144, %mul_145), kwargs = {})
%unsqueeze_80 : Tensor "f32[384, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_121, -1), kwargs = {})
%unsqueeze_81 : Tensor "f32[384, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_80, -1), kwargs = {})
%mul_146 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_140, %unsqueeze_81), kwargs = {})
%unsqueeze_82 : Tensor "f32[384, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_122, -1), kwargs = {})
%unsqueeze_83 : Tensor "f32[384, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_82, -1), kwargs = {})
%add_116 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_146, %unsqueeze_83), kwargs = {})
%var_mean_21 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_16, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_118 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_42, 1e-05), kwargs = {})
%rsqrt_21 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_118,), kwargs = {})
%sub_21 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %getitem_43), kwargs = {})
%mul_147 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %rsqrt_21), kwargs = {})
%squeeze_63 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_43, [0, 2, 3]), kwargs = {})
%mul_148 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_63, 0.1), kwargs = {})
%mul_149 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_125, 0.9), kwargs = {})
%add_119 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_148, %mul_149), kwargs = {})
%squeeze_65 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_42, [0, 2, 3]), kwargs = {})
%mul_150 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_65, 1.0006381620931717), kwargs = {})
%mul_151 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_150, 0.1), kwargs = {})
%mul_152 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_126, 0.9), kwargs = {})
%add_120 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_151, %mul_152), kwargs = {})
%unsqueeze_84 : Tensor "f32[384, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_127, -1), kwargs = {})
%unsqueeze_85 : Tensor "f32[384, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_84, -1), kwargs = {})
%mul_153 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_147, %unsqueeze_85), kwargs = {})
%unsqueeze_86 : Tensor "f32[384, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_128, -1), kwargs = {})
%unsqueeze_87 : Tensor "f32[384, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_86, -1), kwargs = {})
%add_121 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_153, %unsqueeze_87), kwargs = {})
%var_mean_22 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_17, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_123 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_44, 1e-05), kwargs = {})
%rsqrt_22 : Tensor "f32[1, 384, 1, 1][384, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_123,), kwargs = {})
%sub_22 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_17, %getitem_45), kwargs = {})
%mul_154 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_22, %rsqrt_22), kwargs = {})
%squeeze_66 : Tensor "f32[384][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_45, [0, 2, 3]), kwargs = {})
%mul_155 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_66, 0.1), kwargs = {})
%mul_156 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_131, 0.9), kwargs = {})
%add_124 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_155, %mul_156), kwargs = {})
%squeeze_68 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_44, [0, 2, 3]), kwargs = {})
%mul_157 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_68, 1.0006381620931717), kwargs = {})
%mul_158 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_157, 0.1), kwargs = {})
%mul_159 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_132, 0.9), kwargs = {})
%add_125 : Tensor "f32[384][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_158, %mul_159), kwargs = {})
%unsqueeze_88 : Tensor "f32[384, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_133, -1), kwargs = {})
%unsqueeze_89 : Tensor "f32[384, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
%mul_160 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_154, %unsqueeze_89), kwargs = {})
%unsqueeze_90 : Tensor "f32[384, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_134, -1), kwargs = {})
%unsqueeze_91 : Tensor "f32[384, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
%add_126 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_160, %unsqueeze_91), kwargs = {})
%add_127 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_121, %add_126), kwargs = {})
%add_128 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_127, %add_116), kwargs = {})
%relu_8 : Tensor "f32[8, 384, 14, 14][75264, 196, 14, 1]npu:0"[num_users=5] = call_function[target=torch.ops.aten.relu.default](args = (%add_128,), kwargs = {})
%copy__61 : Tensor "f32[384][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_119, %add_114), kwargs = {})
%copy__62 : Tensor "f32[384][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_120, %add_115), kwargs = {})
%copy__64 : Tensor "f32[384][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_125, %add_119), kwargs = {})
%copy__65 : Tensor "f32[384][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_126, %add_120), kwargs = {})
%copy__67 : Tensor "f32[384][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_131, %add_124), kwargs = {})
%copy__68 : Tensor "f32[384][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_132, %add_125), kwargs = {})
return %buf140,%getitem_45,%add_124,%buf559,%buf142,%rsqrt_22,%add_125,%buf562,%buf134,%getitem_43,%add_119,%buf551,%buf136,%rsqrt_21,%add_120,%buf554,%buf128,%getitem_41,%add_114,%buf543,%buf130,%rsqrt_20,%add_115,%buf546,%add_127,%relu_8'''

INPUT_SPECS = [{'name': 'buf139',
  'original_parameter': 'in_ptr0',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'primals_131',
  'original_parameter': 'in_ptr1',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_132',
  'original_parameter': 'in_ptr2',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf133',
  'original_parameter': 'in_ptr3',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'primals_125',
  'original_parameter': 'in_ptr4',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_126',
  'original_parameter': 'in_ptr5',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf127',
  'original_parameter': 'in_ptr6',
  'shape': (8, 384, 14, 14),
  'stride': (75264, 196, 14, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_119',
  'original_parameter': 'in_ptr7',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_120',
  'original_parameter': 'in_ptr8',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_127',
  'original_parameter': 'in_ptr9',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_128',
  'original_parameter': 'in_ptr10',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_133',
  'original_parameter': 'in_ptr11',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_134',
  'original_parameter': 'in_ptr12',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_121',
  'original_parameter': 'in_ptr13',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_122',
  'original_parameter': 'in_ptr14',
  'shape': (384,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(buf139, primals_131, primals_132, buf133, primals_125, primals_126, buf127, primals_119, primals_120, primals_127, primals_128, primals_133, primals_134, primals_121, primals_122):
    tmp0 = buf139
    tmp1 = tmp0
    _tmp2 = tmp1
    tmp2 = torch.sum(_tmp2, dim=(0, 2, 3), keepdim=True)
    tmp8 = primals_131.reshape(1, 384, 1, 1)
    tmp4 = 1568.0
    tmp5 = (tmp2 / tmp4)
    tmp6 = 0.1
    tmp7 = (tmp5 * tmp6)
    tmp9 = 0.9
    tmp10 = (tmp8 * tmp9)
    tmp11 = (tmp7 + tmp10)
    tmp12 = buf139
    tmp13 = (tmp12 - tmp5)
    tmp14 = (tmp13 * tmp13)
    tmp15 = tmp14
    _tmp16 = tmp15
    tmp16 = torch.sum(_tmp16, dim=(0, 2, 3), keepdim=True)
    tmp27 = primals_132.reshape(1, 384, 1, 1)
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
    tmp31 = buf133
    tmp32 = tmp31
    _tmp33 = tmp32
    tmp33 = torch.sum(_tmp33, dim=(0, 2, 3), keepdim=True)
    tmp39 = primals_125.reshape(1, 384, 1, 1)
    tmp35 = 1568.0
    tmp36 = (tmp33 / tmp35)
    tmp37 = 0.1
    tmp38 = (tmp36 * tmp37)
    tmp40 = 0.9
    tmp41 = (tmp39 * tmp40)
    tmp42 = (tmp38 + tmp41)
    tmp43 = buf133
    tmp44 = (tmp43 - tmp36)
    tmp45 = (tmp44 * tmp44)
    tmp46 = tmp45
    _tmp47 = tmp46
    tmp47 = torch.sum(_tmp47, dim=(0, 2, 3), keepdim=True)
    tmp58 = primals_126.reshape(1, 384, 1, 1)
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
    tmp62 = buf127
    tmp63 = tmp62
    _tmp64 = tmp63
    tmp64 = torch.sum(_tmp64, dim=(0, 2, 3), keepdim=True)
    tmp70 = primals_119.reshape(1, 384, 1, 1)
    tmp66 = 1568.0
    tmp67 = (tmp64 / tmp66)
    tmp68 = 0.1
    tmp69 = (tmp67 * tmp68)
    tmp71 = 0.9
    tmp72 = (tmp70 * tmp71)
    tmp73 = (tmp69 + tmp72)
    tmp74 = buf127
    tmp75 = (tmp74 - tmp67)
    tmp76 = (tmp75 * tmp75)
    tmp77 = tmp76
    _tmp78 = tmp77
    tmp78 = torch.sum(_tmp78, dim=(0, 2, 3), keepdim=True)
    tmp89 = primals_120.reshape(1, 384, 1, 1)
    tmp80 = 1568.0
    tmp81 = (tmp78 / tmp80)
    tmp82 = 1e-05
    tmp83 = (tmp81 + tmp82)
    tmp84 = torch.rsqrt(tmp83)
    tmp85 = 1.0006381620931717
    tmp86 = (tmp81 * tmp85)
    tmp87 = 0.1
    tmp88 = (tmp86 * tmp87)
    tmp90 = 0.9
    tmp91 = (tmp89 * tmp90)
    tmp92 = (tmp88 + tmp91)
    tmp99 = primals_127.reshape(1, 384, 1, 1)
    tmp101 = primals_128.reshape(1, 384, 1, 1)
    tmp109 = primals_133.reshape(1, 384, 1, 1)
    tmp111 = primals_134.reshape(1, 384, 1, 1)
    tmp117 = primals_121.reshape(1, 384, 1, 1)
    tmp119 = primals_122.reshape(1, 384, 1, 1)
    tmp93 = buf133
    tmp103 = buf139
    tmp114 = buf127
    tmp94 = (tmp93 - tmp36)
    tmp95 = (tmp47 / tmp80)
    tmp96 = (tmp95 + tmp82)
    tmp97 = torch.rsqrt(tmp96)
    tmp98 = (tmp94 * tmp97)
    tmp100 = (tmp98 * tmp99)
    tmp102 = (tmp100 + tmp101)
    tmp104 = (tmp103 - tmp5)
    tmp105 = (tmp16 / tmp80)
    tmp106 = (tmp105 + tmp82)
    tmp107 = torch.rsqrt(tmp106)
    tmp108 = (tmp104 * tmp107)
    tmp110 = (tmp108 * tmp109)
    tmp112 = (tmp110 + tmp111)
    tmp113 = (tmp102 + tmp112)
    tmp115 = (tmp114 - tmp67)
    tmp116 = (tmp115 * tmp84)
    tmp118 = (tmp116 * tmp117)
    tmp120 = (tmp118 + tmp119)
    tmp121 = (tmp113 + tmp120)
    tmp122 = 0
    tmp123 = torch.clamp_min(tmp121, tmp122)
    primals_131.copy_(tmp11.reshape((384,)))
    primals_132.copy_(tmp30.reshape((384,)))
    primals_125.copy_(tmp42.reshape((384,)))
    primals_126.copy_(tmp61.reshape((384,)))
    primals_119.copy_(tmp73.reshape((384,)))
    primals_120.copy_(tmp92.reshape((384,)))
    output_0 = tmp5.reshape(-1).as_strided((1, 384, 1, 1), (384, 1, 384, 384))
    output_1 = primals_131
    output_2 = tmp22.reshape(-1).as_strided((1, 384, 1, 1), (384, 1, 384, 384))
    output_3 = primals_132
    output_4 = tmp36.reshape(-1).as_strided((1, 384, 1, 1), (384, 1, 384, 384))
    output_5 = primals_125
    output_6 = tmp53.reshape(-1).as_strided((1, 384, 1, 1), (384, 1, 384, 384))
    output_7 = primals_126
    output_8 = tmp67.reshape(-1).as_strided((1, 384, 1, 1), (384, 1, 384, 384))
    output_9 = primals_119
    output_10 = tmp84.reshape(-1).as_strided((1, 384, 1, 1), (384, 1, 384, 384))
    output_11 = primals_120
    output_12 = tmp123.reshape(-1).as_strided((8, 384, 14, 14), (75264, 196, 14, 1))
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6, output_7, output_8, output_9, output_10, output_11, output_12,)

def make_inputs(device):
    buf139 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    primals_131 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_132 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    buf133 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    primals_125 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_126 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    buf127 = _tensor((8, 384, 14, 14), (75264, 196, 14, 1), torch.float32, device, fill='normal')
    primals_119 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_120 = _tensor((384,), (1,), torch.float32, device, fill='positive')
    primals_127 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_128 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_133 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_134 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_121 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    primals_122 = _tensor((384,), (1,), torch.float32, device, fill='normal')
    return (buf139, primals_131, primals_132, buf133, primals_125, primals_126, buf127, primals_119, primals_120, primals_127, primals_128, primals_133, primals_134, primals_121, primals_122,)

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
