"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_2',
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
                     'triton_cache_hash': 'YKENY6BHMMI2UHG2T75X52CQDN7UYTQKJIVE4XVJGM5OSO3FJ64A'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/g4/cg4j2uxypkk7klyxgmdxhaiddhte57mwa2qgddcth5b6nw4y7pjv.py',
 'wrapper_sha256': 'a5eab959180ca793a3dc914b54ab802bc79ce95020685e376155828b36b625e7',
 'dsl_sha256': 'acc498c0e04a10e2917d5d187d5bde450d793293f20fa30da7e41265db0bd65e',
 'original_launch': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_2.run(buf41, buf35, '
                    'buf29, buf45, buf39, primals_39, primals_40, buf33, primals_33, primals_34, buf27, '
                    'primals_27, primals_28, primals_35, primals_36, primals_41, primals_42, primals_29, '
                    'primals_30, primals_39, buf43, primals_40, primals_33, buf37, primals_34, primals_27, '
                    'buf31, primals_28, 96, 25088, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf41',
                            'in_out_ptr1': 'buf35',
                            'in_out_ptr2': 'buf29',
                            'in_out_ptr3': 'buf45',
                            'in_ptr0': 'buf39',
                            'in_ptr1': 'primals_39',
                            'in_ptr2': 'primals_40',
                            'in_ptr3': 'buf33',
                            'in_ptr4': 'primals_33',
                            'in_ptr5': 'primals_34',
                            'in_ptr6': 'buf27',
                            'in_ptr7': 'primals_27',
                            'in_ptr8': 'primals_28',
                            'in_ptr9': 'primals_35',
                            'in_ptr10': 'primals_36',
                            'in_ptr11': 'primals_41',
                            'in_ptr12': 'primals_42',
                            'in_ptr13': 'primals_29',
                            'in_ptr14': 'primals_30',
                            'out_ptr1': 'primals_39',
                            'out_ptr3': 'buf43',
                            'out_ptr5': 'primals_40',
                            'out_ptr7': 'primals_33',
                            'out_ptr9': 'buf37',
                            'out_ptr11': 'primals_34',
                            'out_ptr13': 'primals_27',
                            'out_ptr15': 'buf31',
                            'out_ptr17': 'primals_28',
                            'xnumel': '96',
                            'r0_numel': '25088'},
 'original_stores': [{'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf41',
                      'value': 'tmp5',
                      'layout': 'channel',
                      'shape': (1, 96, 1, 1),
                      'stride': (96, 1, 96, 96)},
                     {'parameter': 'out_ptr1',
                      'launch_arg': 'primals_39',
                      'value': 'tmp11',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr3',
                      'launch_arg': 'buf43',
                      'value': 'tmp22',
                      'layout': 'channel',
                      'shape': (1, 96, 1, 1),
                      'stride': (96, 1, 96, 96)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'primals_40',
                      'value': 'tmp30',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr1',
                      'launch_arg': 'buf35',
                      'value': 'tmp36',
                      'layout': 'channel',
                      'shape': (1, 96, 1, 1),
                      'stride': (96, 1, 96, 96)},
                     {'parameter': 'out_ptr7',
                      'launch_arg': 'primals_33',
                      'value': 'tmp42',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr9',
                      'launch_arg': 'buf37',
                      'value': 'tmp53',
                      'layout': 'channel',
                      'shape': (1, 96, 1, 1),
                      'stride': (96, 1, 96, 96)},
                     {'parameter': 'out_ptr11',
                      'launch_arg': 'primals_34',
                      'value': 'tmp61',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr2',
                      'launch_arg': 'buf29',
                      'value': 'tmp67',
                      'layout': 'channel',
                      'shape': (1, 96, 1, 1),
                      'stride': (96, 1, 96, 96)},
                     {'parameter': 'out_ptr13',
                      'launch_arg': 'primals_27',
                      'value': 'tmp73',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr15',
                      'launch_arg': 'buf31',
                      'value': 'tmp84',
                      'layout': 'channel',
                      'shape': (1, 96, 1, 1),
                      'stride': (96, 1, 96, 96)},
                     {'parameter': 'out_ptr17',
                      'launch_arg': 'primals_28',
                      'value': 'tmp92',
                      'layout': 'channel',
                      'shape': (96,),
                      'stride': (1,)},
                     {'parameter': 'in_out_ptr3',
                      'launch_arg': 'buf45',
                      'value': 'tmp123',
                      'layout': 'nchw',
                      'shape': (8, 96, 56, 56),
                      'stride': (301056, 3136, 56, 1)}],
 'input_names': ['buf39',
                 'primals_39',
                 'primals_40',
                 'buf33',
                 'primals_33',
                 'primals_34',
                 'buf27',
                 'primals_27',
                 'primals_28',
                 'primals_35',
                 'primals_36',
                 'primals_41',
                 'primals_42',
                 'primals_29',
                 'primals_30'],
 'output_names': ['buf41',
                  'primals_39',
                  'buf43',
                  'primals_40',
                  'buf35',
                  'primals_33',
                  'buf37',
                  'primals_34',
                  'buf29',
                  'primals_27',
                  'buf31',
                  'primals_28',
                  'buf45'],
 'mutated_inputs': ['primals_39', 'primals_40', 'primals_33', 'primals_34', 'primals_27', 'primals_28'],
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_out_ptr3': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'out_ptr1': '*fp32', 'out_ptr3': '*fp32', 'out_ptr5': '*fp32', 'out_ptr7': '*fp32', 'out_ptr9': '*fp32', 'out_ptr11': '*fp32', 'out_ptr13': '*fp32', 'out_ptr15': '*fp32', 'out_ptr17': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_2', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_out_ptr3', 'in_ptr1', 'in_ptr2', 'in_ptr4', 'in_ptr5', 'in_ptr7', 'in_ptr8', 'out_ptr1', 'out_ptr11', 'out_ptr13', 'out_ptr17', 'out_ptr5', 'out_ptr7'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 21, 'num_store': 13, 'num_reduction': 6, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_add_copy__relu_2(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_out_ptr3, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr1, out_ptr3, out_ptr5, out_ptr7, out_ptr9, out_ptr11, out_ptr13, out_ptr15, out_ptr17, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    _tmp64 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 3136)
        r0_2 = r0_index // 3136
        tmp62 = tl.load(in_ptr6 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp63 = tl.broadcast_to(tmp62, [XBLOCK, R0_BLOCK])
        tmp65 = _tmp64 + tmp63
        _tmp64 = tl.where(r0_mask & xmask, tmp65, _tmp64)
    tmp64 = tl.sum(_tmp64, 1)[:, None]
    tmp70 = tl.load(in_ptr7 + (x0), xmask)
    tmp66 = tl.full([1, 1], 25088.0, tl.float32)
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
        r0_1 = (r0_index % 3136)
        r0_2 = r0_index // 3136
        tmp74 = tl.load(in_ptr6 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp75 = tmp74 - tmp67
        tmp76 = tmp75 * tmp75
        tmp77 = tl.broadcast_to(tmp76, [XBLOCK, R0_BLOCK])
        tmp79 = _tmp78 + tmp77
        _tmp78 = tl.where(r0_mask & xmask, tmp79, _tmp78)
    tmp78 = tl.sum(_tmp78, 1)[:, None]
    tmp89 = tl.load(in_ptr8 + (x0), xmask)
    tmp80 = tl.full([1, 1], 25088.0, tl.float32)
    tmp81 = (tmp78 / tmp80)
    tmp82 = tl.full([1, 1], 1e-05, tl.float32)
    tmp83 = tmp81 + tmp82
    tmp84 = libdevice.rsqrt(tmp83)
    tmp85 = tl.full([1, 1], 1.0000398612827361, tl.float32)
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
        r0_1 = (r0_index % 3136)
        r0_2 = r0_index // 3136
        tmp93 = tl.load(in_ptr3 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp103 = tl.load(in_ptr0 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp114 = tl.load(in_ptr6 + (r0_1 + 3136*x0 + 301056*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
        tl.store(in_out_ptr3 + (r0_1 + 3136*x0 + 301056*r0_2), tmp123, r0_mask & xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%convolution_5 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=convolution_5]
%buf40 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=buf40]
%getitem_13 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=getitem_13]
%copy__19 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=copy__19]
%add_34 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=add_34]
%buf42 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=buf42]
%copy__20 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=copy__20]
%add_35 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=add_35]
%convolution_4 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=convolution_4]
%buf34 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=buf34]
%getitem_11 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=getitem_11]
%copy__16 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=copy__16]
%add_29 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=add_29]
%buf36 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=buf36]
%copy__17 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=copy__17]
%add_30 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=add_30]
%relu_1 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=relu_1]
%buf28 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=buf28]
%getitem_9 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=getitem_9]
%copy__13 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=copy__13]
%add_24 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=add_24]
%buf30 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]npu:0" = PlaceHolder[target=buf30]
%copy__14 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=copy__14]
%add_25 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=add_25]
%primals_35 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_35]
%primals_36 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_36]
%primals_41 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_41]
%primals_42 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_42]
%add_37 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0" = PlaceHolder[target=add_37]
%primals_29 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_29]
%primals_30 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_30]
%var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%relu_1, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_23 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, 1e-05), kwargs = {})
%rsqrt_4 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_23,), kwargs = {})
%sub_4 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_1, %getitem_9), kwargs = {})
%mul_28 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_4), kwargs = {})
%squeeze_12 : Tensor "f32[96][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_9, [0, 2, 3]), kwargs = {})
%mul_29 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_12, 0.1), kwargs = {})
%mul_30 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_27, 0.9), kwargs = {})
%add_24 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %mul_30), kwargs = {})
%squeeze_14 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_8, [0, 2, 3]), kwargs = {})
%mul_31 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_14, 1.0000398612827361), kwargs = {})
%mul_32 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_31, 0.1), kwargs = {})
%mul_33 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_28, 0.9), kwargs = {})
%add_25 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_32, %mul_33), kwargs = {})
%unsqueeze_16 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_29, -1), kwargs = {})
%unsqueeze_17 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, -1), kwargs = {})
%mul_34 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_28, %unsqueeze_17), kwargs = {})
%unsqueeze_18 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_30, -1), kwargs = {})
%unsqueeze_19 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, -1), kwargs = {})
%add_26 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_34, %unsqueeze_19), kwargs = {})
%var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_4, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_28 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_10, 1e-05), kwargs = {})
%rsqrt_5 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
%sub_5 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %getitem_11), kwargs = {})
%mul_35 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %rsqrt_5), kwargs = {})
%squeeze_15 : Tensor "f32[96][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_11, [0, 2, 3]), kwargs = {})
%mul_36 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_15, 0.1), kwargs = {})
%mul_37 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_33, 0.9), kwargs = {})
%add_29 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_36, %mul_37), kwargs = {})
%squeeze_17 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_10, [0, 2, 3]), kwargs = {})
%mul_38 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_17, 1.0000398612827361), kwargs = {})
%mul_39 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_38, 0.1), kwargs = {})
%mul_40 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_34, 0.9), kwargs = {})
%add_30 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %mul_40), kwargs = {})
%unsqueeze_20 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_35, -1), kwargs = {})
%unsqueeze_21 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_20, -1), kwargs = {})
%mul_41 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_35, %unsqueeze_21), kwargs = {})
%unsqueeze_22 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_36, -1), kwargs = {})
%unsqueeze_23 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, -1), kwargs = {})
%add_31 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_41, %unsqueeze_23), kwargs = {})
%var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_5, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_33 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_12, 1e-05), kwargs = {})
%rsqrt_6 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_33,), kwargs = {})
%sub_6 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_5, %getitem_13), kwargs = {})
%mul_42 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %rsqrt_6), kwargs = {})
%squeeze_18 : Tensor "f32[96][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_13, [0, 2, 3]), kwargs = {})
%mul_43 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_18, 0.1), kwargs = {})
%mul_44 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_39, 0.9), kwargs = {})
%add_34 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %mul_44), kwargs = {})
%squeeze_20 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_12, [0, 2, 3]), kwargs = {})
%mul_45 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_20, 1.0000398612827361), kwargs = {})
%mul_46 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_45, 0.1), kwargs = {})
%mul_47 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_40, 0.9), kwargs = {})
%add_35 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_46, %mul_47), kwargs = {})
%unsqueeze_24 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_41, -1), kwargs = {})
%unsqueeze_25 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_24, -1), kwargs = {})
%mul_48 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %unsqueeze_25), kwargs = {})
%unsqueeze_26 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_42, -1), kwargs = {})
%unsqueeze_27 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_26, -1), kwargs = {})
%add_36 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_48, %unsqueeze_27), kwargs = {})
%add_37 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_31, %add_36), kwargs = {})
%add_38 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_37, %add_26), kwargs = {})
%relu_2 : Tensor "f32[8, 96, 56, 56][301056, 3136, 56, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.relu.default](args = (%add_38,), kwargs = {})
%copy__13 : Tensor "f32[96][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_27, %add_24), kwargs = {})
%copy__14 : Tensor "f32[96][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_28, %add_25), kwargs = {})
%copy__16 : Tensor "f32[96][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_33, %add_29), kwargs = {})
%copy__17 : Tensor "f32[96][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_34, %add_30), kwargs = {})
%copy__19 : Tensor "f32[96][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_39, %add_34), kwargs = {})
%copy__20 : Tensor "f32[96][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_40, %add_35), kwargs = {})
return %buf40,%getitem_13,%add_34,%buf431,%buf42,%rsqrt_6,%add_35,%buf434,%buf34,%getitem_11,%add_29,%buf423,%buf36,%rsqrt_5,%add_30,%buf426,%buf28,%getitem_9,%add_24,%buf415,%buf30,%rsqrt_4,%add_25,%buf418,%add_37,%relu_2'''

INPUT_SPECS = [{'name': 'buf39',
  'original_parameter': 'in_ptr0',
  'shape': (8, 96, 56, 56),
  'stride': (301056, 3136, 56, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'primals_39',
  'original_parameter': 'in_ptr1',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_40',
  'original_parameter': 'in_ptr2',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf33',
  'original_parameter': 'in_ptr3',
  'shape': (8, 96, 56, 56),
  'stride': (301056, 3136, 56, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'primals_33',
  'original_parameter': 'in_ptr4',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_34',
  'original_parameter': 'in_ptr5',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'buf27',
  'original_parameter': 'in_ptr6',
  'shape': (8, 96, 56, 56),
  'stride': (301056, 3136, 56, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_27',
  'original_parameter': 'in_ptr7',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_28',
  'original_parameter': 'in_ptr8',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_35',
  'original_parameter': 'in_ptr9',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_36',
  'original_parameter': 'in_ptr10',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_41',
  'original_parameter': 'in_ptr11',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_42',
  'original_parameter': 'in_ptr12',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_29',
  'original_parameter': 'in_ptr13',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_30',
  'original_parameter': 'in_ptr14',
  'shape': (96,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(buf39, primals_39, primals_40, buf33, primals_33, primals_34, buf27, primals_27, primals_28, primals_35, primals_36, primals_41, primals_42, primals_29, primals_30):
    tmp0 = buf39
    tmp1 = tmp0
    _tmp2 = tmp1
    tmp2 = torch.sum(_tmp2, dim=(0, 2, 3), keepdim=True)
    tmp8 = primals_39.reshape(1, 96, 1, 1)
    tmp4 = 25088.0
    tmp5 = (tmp2 / tmp4)
    tmp6 = 0.1
    tmp7 = (tmp5 * tmp6)
    tmp9 = 0.9
    tmp10 = (tmp8 * tmp9)
    tmp11 = (tmp7 + tmp10)
    tmp12 = buf39
    tmp13 = (tmp12 - tmp5)
    tmp14 = (tmp13 * tmp13)
    tmp15 = tmp14
    _tmp16 = tmp15
    tmp16 = torch.sum(_tmp16, dim=(0, 2, 3), keepdim=True)
    tmp27 = primals_40.reshape(1, 96, 1, 1)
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
    tmp31 = buf33
    tmp32 = tmp31
    _tmp33 = tmp32
    tmp33 = torch.sum(_tmp33, dim=(0, 2, 3), keepdim=True)
    tmp39 = primals_33.reshape(1, 96, 1, 1)
    tmp35 = 25088.0
    tmp36 = (tmp33 / tmp35)
    tmp37 = 0.1
    tmp38 = (tmp36 * tmp37)
    tmp40 = 0.9
    tmp41 = (tmp39 * tmp40)
    tmp42 = (tmp38 + tmp41)
    tmp43 = buf33
    tmp44 = (tmp43 - tmp36)
    tmp45 = (tmp44 * tmp44)
    tmp46 = tmp45
    _tmp47 = tmp46
    tmp47 = torch.sum(_tmp47, dim=(0, 2, 3), keepdim=True)
    tmp58 = primals_34.reshape(1, 96, 1, 1)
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
    tmp62 = buf27
    tmp63 = tmp62
    _tmp64 = tmp63
    tmp64 = torch.sum(_tmp64, dim=(0, 2, 3), keepdim=True)
    tmp70 = primals_27.reshape(1, 96, 1, 1)
    tmp66 = 25088.0
    tmp67 = (tmp64 / tmp66)
    tmp68 = 0.1
    tmp69 = (tmp67 * tmp68)
    tmp71 = 0.9
    tmp72 = (tmp70 * tmp71)
    tmp73 = (tmp69 + tmp72)
    tmp74 = buf27
    tmp75 = (tmp74 - tmp67)
    tmp76 = (tmp75 * tmp75)
    tmp77 = tmp76
    _tmp78 = tmp77
    tmp78 = torch.sum(_tmp78, dim=(0, 2, 3), keepdim=True)
    tmp89 = primals_28.reshape(1, 96, 1, 1)
    tmp80 = 25088.0
    tmp81 = (tmp78 / tmp80)
    tmp82 = 1e-05
    tmp83 = (tmp81 + tmp82)
    tmp84 = torch.rsqrt(tmp83)
    tmp85 = 1.0000398612827361
    tmp86 = (tmp81 * tmp85)
    tmp87 = 0.1
    tmp88 = (tmp86 * tmp87)
    tmp90 = 0.9
    tmp91 = (tmp89 * tmp90)
    tmp92 = (tmp88 + tmp91)
    tmp99 = primals_35.reshape(1, 96, 1, 1)
    tmp101 = primals_36.reshape(1, 96, 1, 1)
    tmp109 = primals_41.reshape(1, 96, 1, 1)
    tmp111 = primals_42.reshape(1, 96, 1, 1)
    tmp117 = primals_29.reshape(1, 96, 1, 1)
    tmp119 = primals_30.reshape(1, 96, 1, 1)
    tmp93 = buf33
    tmp103 = buf39
    tmp114 = buf27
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
    primals_39.copy_(tmp11.reshape((96,)))
    primals_40.copy_(tmp30.reshape((96,)))
    primals_33.copy_(tmp42.reshape((96,)))
    primals_34.copy_(tmp61.reshape((96,)))
    primals_27.copy_(tmp73.reshape((96,)))
    primals_28.copy_(tmp92.reshape((96,)))
    output_0 = tmp5.reshape(-1).as_strided((1, 96, 1, 1), (96, 1, 96, 96))
    output_1 = primals_39
    output_2 = tmp22.reshape(-1).as_strided((1, 96, 1, 1), (96, 1, 96, 96))
    output_3 = primals_40
    output_4 = tmp36.reshape(-1).as_strided((1, 96, 1, 1), (96, 1, 96, 96))
    output_5 = primals_33
    output_6 = tmp53.reshape(-1).as_strided((1, 96, 1, 1), (96, 1, 96, 96))
    output_7 = primals_34
    output_8 = tmp67.reshape(-1).as_strided((1, 96, 1, 1), (96, 1, 96, 96))
    output_9 = primals_27
    output_10 = tmp84.reshape(-1).as_strided((1, 96, 1, 1), (96, 1, 96, 96))
    output_11 = primals_28
    output_12 = tmp123.reshape(-1).as_strided((8, 96, 56, 56), (301056, 3136, 56, 1))
    return (output_0, output_1, output_2, output_3, output_4, output_5, output_6, output_7, output_8, output_9, output_10, output_11, output_12,)

def make_inputs(device):
    buf39 = _tensor((8, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, device, fill='normal')
    primals_39 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_40 = _tensor((96,), (1,), torch.float32, device, fill='positive')
    buf33 = _tensor((8, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, device, fill='normal')
    primals_33 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_34 = _tensor((96,), (1,), torch.float32, device, fill='positive')
    buf27 = _tensor((8, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, device, fill='normal')
    primals_27 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_28 = _tensor((96,), (1,), torch.float32, device, fill='positive')
    primals_35 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_36 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_41 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_42 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_29 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    primals_30 = _tensor((96,), (1,), torch.float32, device, fill='normal')
    return (buf39, primals_39, primals_40, buf33, primals_33, primals_34, buf27, primals_27, primals_28, primals_35, primals_36, primals_41, primals_42, primals_29, primals_30,)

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
