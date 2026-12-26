"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_4',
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
                     'triton_cache_hash': 'K3PVBUP6LQCHXQ5CUO4CKI4NPR3IBUX743MSEEJXCAQOGFR4YBYA'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/g4/cg4j2uxypkk7klyxgmdxhaiddhte57mwa2qgddcth5b6nw4y7pjv.py',
 'wrapper_sha256': 'a5eab959180ca793a3dc914b54ab802bc79ce95020685e376155828b36b625e7',
 'dsl_sha256': '0266856c68d1eae447be517a0e9a8b9ac55689b4d79c218ab7ad2f911aeae43b',
 'original_launch': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_4.run(buf73, buf67, '
                    'buf61, buf77, buf71, primals_68, primals_69, buf65, primals_62, primals_63, buf59, '
                    'primals_56, primals_57, primals_64, primals_65, primals_70, primals_71, primals_58, '
                    'primals_59, primals_68, buf75, primals_69, primals_62, buf69, primals_63, primals_56, '
                    'buf63, primals_57, 192, 6272, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf73',
                            'in_out_ptr1': 'buf67',
                            'in_out_ptr2': 'buf61',
                            'in_out_ptr3': 'buf77',
                            'in_ptr0': 'buf71',
                            'in_ptr1': 'primals_68',
                            'in_ptr2': 'primals_69',
                            'in_ptr3': 'buf65',
                            'in_ptr4': 'primals_62',
                            'in_ptr5': 'primals_63',
                            'in_ptr6': 'buf59',
                            'in_ptr7': 'primals_56',
                            'in_ptr8': 'primals_57',
                            'in_ptr9': 'primals_64',
                            'in_ptr10': 'primals_65',
                            'in_ptr11': 'primals_70',
                            'in_ptr12': 'primals_71',
                            'in_ptr13': 'primals_58',
                            'in_ptr14': 'primals_59',
                            'out_ptr1': 'primals_68',
                            'out_ptr3': 'buf75',
                            'out_ptr5': 'primals_69',
                            'out_ptr7': 'primals_62',
                            'out_ptr9': 'buf69',
                            'out_ptr11': 'primals_63',
                            'out_ptr13': 'primals_56',
                            'out_ptr15': 'buf63',
                            'out_ptr17': 'primals_57',
                            'xnumel': '192',
                            'r0_numel': '6272'},
 'original_stores': [{'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf73',
                      'value': 'tmp5',
                      'layout': 'channel',
                      'shape': (1, 192, 1, 1),
                      'stride': (192, 1, 192, 192)},
                     {'parameter': 'out_ptr1',
                      'launch_arg': 'primals_68',
                      'value': 'tmp11',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr3',
                      'launch_arg': 'buf75',
                      'value': 'tmp22',
                      'layout': 'channel',
                      'shape': (1, 192, 1, 1),
                      'stride': (192, 1, 192, 192)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'primals_69',
                      'value': 'tmp30',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf67',
                      'value': 'tmp36',
                      'layout': 'channel',
                      'shape': (1, 192, 1, 1),
                      'stride': (192, 1, 192, 192)},
                     {'parameter': 'out_ptr7',
                      'launch_arg': 'primals_62',
                      'value': 'tmp42',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr9',
                      'launch_arg': 'buf69',
                      'value': 'tmp53',
                      'layout': 'channel',
                      'shape': (1, 192, 1, 1),
                      'stride': (192, 1, 192, 192)},
                     {'parameter': 'out_ptr11',
                      'launch_arg': 'primals_63',
                      'value': 'tmp61',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr2',
                      'launch_arg': 'buf61',
                      'value': 'tmp67',
                      'layout': 'channel',
                      'shape': (1, 192, 1, 1),
                      'stride': (192, 1, 192, 192)},
                     {'parameter': 'out_ptr13',
                      'launch_arg': 'primals_56',
                      'value': 'tmp73',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr15',
                      'launch_arg': 'buf63',
                      'value': 'tmp84',
                      'layout': 'channel',
                      'shape': (1, 192, 1, 1),
                      'stride': (192, 1, 192, 192)},
                     {'parameter': 'out_ptr17',
                      'launch_arg': 'primals_57',
                      'value': 'tmp92',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr3',
                      'launch_arg': 'buf77',
                      'value': 'tmp123',
                      'layout': 'nchw',
                      'shape': (8, 192, 28, 28),
                      'stride': (150528, 784, 28, 1)}],
 'input_names': ['buf71',
                 'primals_68',
                 'primals_69',
                 'buf65',
                 'primals_62',
                 'primals_63',
                 'buf59',
                 'primals_56',
                 'primals_57',
                 'primals_64',
                 'primals_65',
                 'primals_70',
                 'primals_71',
                 'primals_58',
                 'primals_59'],
 'output_names': ['buf73',
                  'primals_68',
                  'buf75',
                  'primals_69',
                  'buf67',
                  'primals_62',
                  'buf69',
                  'primals_63',
                  'buf61',
                  'primals_56',
                  'buf63',
                  'primals_57',
                  'buf77'],
 'mutated_inputs': ['primals_68', 'primals_69', 'primals_62', 'primals_63', 'primals_56', 'primals_57'],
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_out_ptr3': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'out_ptr1': '*fp32', 'out_ptr3': '*fp32', 'out_ptr5': '*fp32', 'out_ptr7': '*fp32', 'out_ptr9': '*fp32', 'out_ptr11': '*fp32', 'out_ptr13': '*fp32', 'out_ptr15': '*fp32', 'out_ptr17': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_4', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_out_ptr3', 'in_ptr1', 'in_ptr2', 'in_ptr4', 'in_ptr5', 'in_ptr7', 'in_ptr8', 'out_ptr1', 'out_ptr11', 'out_ptr13', 'out_ptr17', 'out_ptr5', 'out_ptr7'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 21, 'num_store': 13, 'num_reduction': 6, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_4(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_out_ptr3, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr1, out_ptr3, out_ptr5, out_ptr7, out_ptr9, out_ptr11, out_ptr13, out_ptr15, out_ptr17, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp0 = tl.load(in_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tmp8 = tl.load(in_ptr1 + (x0), xmask)
    tmp4 = tl.full([1, 1], 6272.0, tl.float32)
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
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp12 = tl.load(in_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp13 = tmp12 - tmp5
        tmp14 = tmp13 * tmp13
        tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
        tmp17 = _tmp16 + tmp15
        _tmp16 = tl.where(r0_mask & xmask, tmp17, _tmp16)
    tmp16 = tl.sum(_tmp16, 1)[:, None]
    tmp27 = tl.load(in_ptr2 + (x0), xmask)
    tmp18 = tl.full([1, 1], 6272.0, tl.float32)
    tmp19 = (tmp16 / tmp18)
    tmp20 = tl.full([1, 1], 1e-05, tl.float32)
    tmp21 = tmp19 + tmp20
    tmp22 = libdevice.rsqrt(tmp21)
    tmp23 = tl.full([1, 1], 1.0001594642002871, tl.float32)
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
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp31 = tl.load(in_ptr3 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp32 = tl.broadcast_to(tmp31, [XBLOCK, R0_BLOCK])
        tmp34 = _tmp33 + tmp32
        _tmp33 = tl.where(r0_mask & xmask, tmp34, _tmp33)
    tmp33 = tl.sum(_tmp33, 1)[:, None]
    tmp39 = tl.load(in_ptr4 + (x0), xmask)
    tmp35 = tl.full([1, 1], 6272.0, tl.float32)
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
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp43 = tl.load(in_ptr3 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp44 = tmp43 - tmp36
        tmp45 = tmp44 * tmp44
        tmp46 = tl.broadcast_to(tmp45, [XBLOCK, R0_BLOCK])
        tmp48 = _tmp47 + tmp46
        _tmp47 = tl.where(r0_mask & xmask, tmp48, _tmp47)
    tmp47 = tl.sum(_tmp47, 1)[:, None]
    tmp58 = tl.load(in_ptr5 + (x0), xmask)
    tmp49 = tl.full([1, 1], 6272.0, tl.float32)
    tmp50 = (tmp47 / tmp49)
    tmp51 = tl.full([1, 1], 1e-05, tl.float32)
    tmp52 = tmp50 + tmp51
    tmp53 = libdevice.rsqrt(tmp52)
    tmp54 = tl.full([1, 1], 1.0001594642002871, tl.float32)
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
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp62 = tl.load(in_ptr6 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp63 = tl.broadcast_to(tmp62, [XBLOCK, R0_BLOCK])
        tmp65 = _tmp64 + tmp63
        _tmp64 = tl.where(r0_mask & xmask, tmp65, _tmp64)
    tmp64 = tl.sum(_tmp64, 1)[:, None]
    tmp70 = tl.load(in_ptr7 + (x0), xmask)
    tmp66 = tl.full([1, 1], 6272.0, tl.float32)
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
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp74 = tl.load(in_ptr6 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp75 = tmp74 - tmp67
        tmp76 = tmp75 * tmp75
        tmp77 = tl.broadcast_to(tmp76, [XBLOCK, R0_BLOCK])
        tmp79 = _tmp78 + tmp77
        _tmp78 = tl.where(r0_mask & xmask, tmp79, _tmp78)
    tmp78 = tl.sum(_tmp78, 1)[:, None]
    tmp89 = tl.load(in_ptr8 + (x0), xmask)
    tmp80 = tl.full([1, 1], 6272.0, tl.float32)
    tmp81 = (tmp78 / tmp80)
    tmp82 = tl.full([1, 1], 1e-05, tl.float32)
    tmp83 = tmp81 + tmp82
    tmp84 = libdevice.rsqrt(tmp83)
    tmp85 = tl.full([1, 1], 1.0001594642002871, tl.float32)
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
        r0_1 = (r0_index % 784)
        r0_2 = r0_index // 784
        tmp93 = tl.load(in_ptr3 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp103 = tl.load(in_ptr0 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp114 = tl.load(in_ptr6 + (r0_1 + 784*x0 + 150528*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
        tl.store(in_out_ptr3 + (r0_1 + 784*x0 + 150528*r0_2), tmp123, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%convolution_9 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=convolution_9]
%buf72 : Tensor "f32[1, 192, 1, 1][192, 1, 192, 192]npu:0" = PlaceHolder[target=buf72]
%getitem_23 : Tensor "f32[1, 192, 1, 1][192, 1, 192, 192]npu:0" = PlaceHolder[target=getitem_23]
%copy__34 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=copy__34]
%add_62 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=add_62]
%buf74 : Tensor "f32[1, 192, 1, 1][192, 1, 192, 192]npu:0" = PlaceHolder[target=buf74]
%copy__35 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=copy__35]
%add_63 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=add_63]
%convolution_8 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=convolution_8]
%buf66 : Tensor "f32[1, 192, 1, 1][192, 1, 192, 192]npu:0" = PlaceHolder[target=buf66]
%getitem_21 : Tensor "f32[1, 192, 1, 1][192, 1, 192, 192]npu:0" = PlaceHolder[target=getitem_21]
%copy__31 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=copy__31]
%add_57 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=add_57]
%buf68 : Tensor "f32[1, 192, 1, 1][192, 1, 192, 192]npu:0" = PlaceHolder[target=buf68]
%copy__32 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=copy__32]
%add_58 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=add_58]
%relu_3 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=relu_3]
%buf60 : Tensor "f32[1, 192, 1, 1][192, 1, 192, 192]npu:0" = PlaceHolder[target=buf60]
%getitem_19 : Tensor "f32[1, 192, 1, 1][192, 1, 192, 192]npu:0" = PlaceHolder[target=getitem_19]
%copy__28 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=copy__28]
%add_52 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=add_52]
%buf62 : Tensor "f32[1, 192, 1, 1][192, 1, 192, 192]npu:0" = PlaceHolder[target=buf62]
%copy__29 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=copy__29]
%add_53 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=add_53]
%primals_64 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_64]
%primals_65 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_65]
%primals_70 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_70]
%primals_71 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_71]
%add_65 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0" = PlaceHolder[target=add_65]
%primals_58 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_58]
%primals_59 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=primals_59]
%var_mean_9 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%relu_3, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_51 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_18, 1e-05), kwargs = {})
%rsqrt_9 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_51,), kwargs = {})
%sub_9 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_3, %getitem_19), kwargs = {})
%mul_63 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %rsqrt_9), kwargs = {})
%squeeze_27 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_19, [0, 2, 3]), kwargs = {})
%mul_64 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_27, 0.1), kwargs = {})
%mul_65 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_56, 0.9), kwargs = {})
%add_52 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_64, %mul_65), kwargs = {})
%squeeze_29 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_18, [0, 2, 3]), kwargs = {})
%mul_66 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_29, 1.0001594642002871), kwargs = {})
%mul_67 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_66, 0.1), kwargs = {})
%mul_68 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_57, 0.9), kwargs = {})
%add_53 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_67, %mul_68), kwargs = {})
%unsqueeze_36 : Tensor "f32[192, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_58, -1), kwargs = {})
%unsqueeze_37 : Tensor "f32[192, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, -1), kwargs = {})
%mul_69 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_63, %unsqueeze_37), kwargs = {})
%unsqueeze_38 : Tensor "f32[192, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_59, -1), kwargs = {})
%unsqueeze_39 : Tensor "f32[192, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, -1), kwargs = {})
%add_54 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_69, %unsqueeze_39), kwargs = {})
%var_mean_10 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_8, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_56 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_20, 1e-05), kwargs = {})
%rsqrt_10 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_56,), kwargs = {})
%sub_10 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %getitem_21), kwargs = {})
%mul_70 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_10, %rsqrt_10), kwargs = {})
%squeeze_30 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_21, [0, 2, 3]), kwargs = {})
%mul_71 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_30, 0.1), kwargs = {})
%mul_72 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_62, 0.9), kwargs = {})
%add_57 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_71, %mul_72), kwargs = {})
%squeeze_32 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_20, [0, 2, 3]), kwargs = {})
%mul_73 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_32, 1.0001594642002871), kwargs = {})
%mul_74 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_73, 0.1), kwargs = {})
%mul_75 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_63, 0.9), kwargs = {})
%add_58 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_74, %mul_75), kwargs = {})
%unsqueeze_40 : Tensor "f32[192, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_64, -1), kwargs = {})
%unsqueeze_41 : Tensor "f32[192, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, -1), kwargs = {})
%mul_76 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_70, %unsqueeze_41), kwargs = {})
%unsqueeze_42 : Tensor "f32[192, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_65, -1), kwargs = {})
%unsqueeze_43 : Tensor "f32[192, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_42, -1), kwargs = {})
%add_59 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_76, %unsqueeze_43), kwargs = {})
%var_mean_11 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_9, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_61 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_22, 1e-05), kwargs = {})
%rsqrt_11 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_61,), kwargs = {})
%sub_11 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_9, %getitem_23), kwargs = {})
%mul_77 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %rsqrt_11), kwargs = {})
%squeeze_33 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_23, [0, 2, 3]), kwargs = {})
%mul_78 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_33, 0.1), kwargs = {})
%mul_79 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_68, 0.9), kwargs = {})
%add_62 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_78, %mul_79), kwargs = {})
%squeeze_35 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_22, [0, 2, 3]), kwargs = {})
%mul_80 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_35, 1.0001594642002871), kwargs = {})
%mul_81 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_80, 0.1), kwargs = {})
%mul_82 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_69, 0.9), kwargs = {})
%add_63 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_81, %mul_82), kwargs = {})
%unsqueeze_44 : Tensor "f32[192, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_70, -1), kwargs = {})
%unsqueeze_45 : Tensor "f32[192, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_44, -1), kwargs = {})
%mul_83 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_77, %unsqueeze_45), kwargs = {})
%unsqueeze_46 : Tensor "f32[192, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_71, -1), kwargs = {})
%unsqueeze_47 : Tensor "f32[192, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_46, -1), kwargs = {})
%add_64 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_83, %unsqueeze_47), kwargs = {})
%add_65 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_59, %add_64), kwargs = {})
%add_66 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_65, %add_54), kwargs = {})
%relu_4 : Tensor "f32[8, 192, 28, 28][150528, 784, 28, 1]npu:0"[num_users=5] = call_function[target=torch.ops.aten.relu.default](args = (%add_66,), kwargs = {})
%copy__28 : Tensor "f32[192][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_56, %add_52), kwargs = {})
%copy__29 : Tensor "f32[192][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_57, %add_53), kwargs = {})
%copy__31 : Tensor "f32[192][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_62, %add_57), kwargs = {})
%copy__32 : Tensor "f32[192][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_63, %add_58), kwargs = {})
%copy__34 : Tensor "f32[192][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_68, %add_62), kwargs = {})
%copy__35 : Tensor "f32[192][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_69, %add_63), kwargs = {})
return %buf72,%getitem_23,%add_62,%buf471,%buf74,%rsqrt_11,%add_63,%buf474,%buf66,%getitem_21,%add_57,%buf463,%buf68,%rsqrt_10,%add_58,%buf466,%buf60,%getitem_19,%add_52,%buf455,%buf62,%rsqrt_9,%add_53,%buf458,%add_65,%relu_4'''

INPUT_SPECS = [{'name': 'buf71',
  'original_parameter': 'in_ptr0',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'primals_68',
  'original_parameter': 'in_ptr1',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_69',
  'original_parameter': 'in_ptr2',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf65',
  'original_parameter': 'in_ptr3',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'primals_62',
  'original_parameter': 'in_ptr4',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_63',
  'original_parameter': 'in_ptr5',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf59',
  'original_parameter': 'in_ptr6',
  'shape': (8, 192, 28, 28),
  'stride': (150528, 784, 28, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_56',
  'original_parameter': 'in_ptr7',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_57',
  'original_parameter': 'in_ptr8',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_64',
  'original_parameter': 'in_ptr9',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_65',
  'original_parameter': 'in_ptr10',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_70',
  'original_parameter': 'in_ptr11',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_71',
  'original_parameter': 'in_ptr12',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_58',
  'original_parameter': 'in_ptr13',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_59',
  'original_parameter': 'in_ptr14',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(buf71, primals_68, primals_69, buf65, primals_62, primals_63, buf59, primals_56, primals_57, primals_64, primals_65, primals_70, primals_71, primals_58, primals_59):
    tmp0 = buf71
    tmp1 = tmp0
    _tmp2 = tmp1
    tmp2 = torch.sum(_tmp2, dim=(0, 2, 3), keepdim=True)
    tmp8 = primals_68.reshape(1, 192, 1, 1)
    tmp4 = 6272.0
    tmp5 = (tmp2 / tmp4)
    tmp6 = 0.1
    tmp7 = (tmp5 * tmp6)
    tmp9 = 0.9
    tmp10 = (tmp8 * tmp9)
    tmp11 = (tmp7 + tmp10)
    tmp12 = buf71
    tmp13 = (tmp12 - tmp5)
    tmp14 = (tmp13 * tmp13)
    tmp15 = tmp14
    _tmp16 = tmp15
    tmp16 = torch.sum(_tmp16, dim=(0, 2, 3), keepdim=True)
    tmp27 = primals_69.reshape(1, 192, 1, 1)
    tmp18 = 6272.0
    tmp19 = (tmp16 / tmp18)
    tmp20 = 1e-05
    tmp21 = (tmp19 + tmp20)
    tmp22 = torch.rsqrt(tmp21)
    tmp23 = 1.0001594642002871
    tmp24 = (tmp19 * tmp23)
    tmp25 = 0.1
    tmp26 = (tmp24 * tmp25)
    tmp28 = 0.9
    tmp29 = (tmp27 * tmp28)
    tmp30 = (tmp26 + tmp29)
    tmp31 = buf65
    tmp32 = tmp31
    _tmp33 = tmp32
    tmp33 = torch.sum(_tmp33, dim=(0, 2, 3), keepdim=True)
    tmp39 = primals_62.reshape(1, 192, 1, 1)
    tmp35 = 6272.0
    tmp36 = (tmp33 / tmp35)
    tmp37 = 0.1
    tmp38 = (tmp36 * tmp37)
    tmp40 = 0.9
    tmp41 = (tmp39 * tmp40)
    tmp42 = (tmp38 + tmp41)
    tmp43 = buf65
    tmp44 = (tmp43 - tmp36)
    tmp45 = (tmp44 * tmp44)
    tmp46 = tmp45
    _tmp47 = tmp46
    tmp47 = torch.sum(_tmp47, dim=(0, 2, 3), keepdim=True)
    tmp58 = primals_63.reshape(1, 192, 1, 1)
    tmp49 = 6272.0
    tmp50 = (tmp47 / tmp49)
    tmp51 = 1e-05
    tmp52 = (tmp50 + tmp51)
    tmp53 = torch.rsqrt(tmp52)
    tmp54 = 1.0001594642002871
    tmp55 = (tmp50 * tmp54)
    tmp56 = 0.1
    tmp57 = (tmp55 * tmp56)
    tmp59 = 0.9
    tmp60 = (tmp58 * tmp59)
    tmp61 = (tmp57 + tmp60)
    tmp62 = buf59
    tmp63 = tmp62
    _tmp64 = tmp63
    tmp64 = torch.sum(_tmp64, dim=(0, 2, 3), keepdim=True)
    tmp70 = primals_56.reshape(1, 192, 1, 1)
    tmp66 = 6272.0
    tmp67 = (tmp64 / tmp66)
    tmp68 = 0.1
    tmp69 = (tmp67 * tmp68)
    tmp71 = 0.9
    tmp72 = (tmp70 * tmp71)
    tmp73 = (tmp69 + tmp72)
    tmp74 = buf59
    tmp75 = (tmp74 - tmp67)
    tmp76 = (tmp75 * tmp75)
    tmp77 = tmp76
    _tmp78 = tmp77
    tmp78 = torch.sum(_tmp78, dim=(0, 2, 3), keepdim=True)
    tmp89 = primals_57.reshape(1, 192, 1, 1)
    tmp80 = 6272.0
    tmp81 = (tmp78 / tmp80)
    tmp82 = 1e-05
    tmp83 = (tmp81 + tmp82)
    tmp84 = torch.rsqrt(tmp83)
    tmp85 = 1.0001594642002871
    tmp86 = (tmp81 * tmp85)
    tmp87 = 0.1
    tmp88 = (tmp86 * tmp87)
    tmp90 = 0.9
    tmp91 = (tmp89 * tmp90)
    tmp92 = (tmp88 + tmp91)
    tmp99 = primals_64.reshape(1, 192, 1, 1)
    tmp101 = primals_65.reshape(1, 192, 1, 1)
    tmp109 = primals_70.reshape(1, 192, 1, 1)
    tmp111 = primals_71.reshape(1, 192, 1, 1)
    tmp117 = primals_58.reshape(1, 192, 1, 1)
    tmp119 = primals_59.reshape(1, 192, 1, 1)
    tmp93 = buf65
    tmp103 = buf71
    tmp114 = buf59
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
    primals_68.copy_(tmp11.reshape((192,)))
    primals_69.copy_(tmp30.reshape((192,)))
    primals_62.copy_(tmp42.reshape((192,)))
    primals_63.copy_(tmp61.reshape((192,)))
    primals_56.copy_(tmp73.reshape((192,)))
    primals_57.copy_(tmp92.reshape((192,)))
    output_0 = tmp5.reshape(-1).as_strided((1, 192, 1, 1), (192, 1, 192, 192))
    output_1 = primals_68
    output_2 = tmp22.reshape(-1).as_strided((1, 192, 1, 1), (192, 1, 192, 192))
    output_3 = primals_69
    output_4 = tmp36.reshape(-1).as_strided((1, 192, 1, 1), (192, 1, 192, 192))
    output_5 = primals_62
    output_6 = tmp53.reshape(-1).as_strided((1, 192, 1, 1), (192, 1, 192, 192))
    output_7 = primals_63
    output_8 = tmp67.reshape(-1).as_strided((1, 192, 1, 1), (192, 1, 192, 192))
    output_9 = primals_56
    output_10 = tmp84.reshape(-1).as_strided((1, 192, 1, 1), (192, 1, 192, 192))
    output_11 = primals_57
    output_12 = tmp123.reshape(-1).as_strided((8, 192, 28, 28), (150528, 784, 28, 1))
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6, output_7, output_8, output_9, output_10, output_11, output_12,)

def make_inputs(device):
    buf71 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    primals_68 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_69 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    buf65 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    primals_62 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_63 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    buf59 = _tensor((8, 192, 28, 28), (150528, 784, 28, 1), torch.float32, device, fill='normal')
    primals_56 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_57 = _tensor((192,), (1,), torch.float32, device, fill='positive')
    primals_64 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_65 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_70 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_71 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_58 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    primals_59 = _tensor((192,), (1,), torch.float32, device, fill='normal')
    return (buf71, primals_68, primals_69, buf65, primals_62, primals_63, buf59, primals_56, primals_57, primals_64, primals_65, primals_70, primals_71, primals_58, primals_59,)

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
