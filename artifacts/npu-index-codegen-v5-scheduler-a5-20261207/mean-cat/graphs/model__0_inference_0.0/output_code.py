# AOT ID: ['0_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch_npu._C import _npu_getCurrentRawStream as get_raw_stream
from torch._C._dynamo.guards import copy_if_misaligned
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch_npu._C import _npu_getCurrentRawStream as get_raw_stream
import torch_npu
torch_npu.npu._initialized = torch_npu.npu.is_initialized()
has_initialized = False
import torch_npu._inductor.runtime.triton_heuristics as triton_heuristics

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cpu_pinned = torch._C._dynamo.guards._empty_strided_cpu_pinned
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
empty_strided_mtia = torch._C._dynamo.guards._empty_strided_mtia
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p
import torch_npu
empty_strided_npu = torch_npu._C._empty_strided_npu


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/mean-cat/inductor-cache/tmpci7e3rwn/jj/cjjgruualxnsnags6m5gpoc5tu7f675i46htmb6k3ocao7dspdic.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
# SchedulerNodes: [ForeachKernelSchedulerNode(nodes=op0_op4_op1_op2_op5)]

triton_poi_fused_0 = async_compile.triton('triton_poi_fused_0', '''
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
from torch_npu._inductor.runtime import triton_helpers as npu_triton_helpers
from torch_npu._inductor.runtime.triton_helpers import npu_adapted_upstream_helpers as triton_helpers
from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.pointwise(
    size_hints={'z0': 398, 'y1': 10, 'x2': 64, 'r0_3': 10}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp16', 'in_ptr1': '*fp16', 'out_ptr0': '*fp16', 'out_ptr1': '*fp16', 'out_ptr3': '*fp16', 'out_ptr4': '*fp16', 'Z0BLOCK_0': 'i32', 'Z0BLOCK_1': 'i32', 'NPU_SUBKERNEL': 'constexpr', 'Z0BLOCK_SUB_0': 'constexpr', 'Z0BLOCK_SUB_1': 'constexpr', 'Y1BLOCK_SUB_1': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_0', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [1, 2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 199), ('y1', 10), ('x2', 64)), 'low_dims': {2}, 'num_load': 6, 'num_store': 2, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float16, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK_0', 'Z0BLOCK_1'), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': (), 'axis_shape_multiples': (), 'optimize_mem': True, 'combo_grid_meta': {'num_kernels': 2, 'subkernel_grids': [[(199, 'Z0BLOCK_0')], [(199, 'Z0BLOCK_1')]]}, 'combo_subkernel_meta': [{'axis_names': ['z0', 'y1', 'x2'], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [1, 2], 'split_axis': [0], 'low_dims': {2}, 'split_axis_dtype': torch.float16, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'size_hints': {'z0': 199, 'y1': 10, 'x2': 64}, 'persistent_reduction': False}, {'axis_names': ['z0', 'y1', 'x2', 'r0_3'], 'tiling_axis': [0, 1, 2, 3], 'no_loop_axis': [2], 'split_axis': [0], 'low_dims': {2}, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'size_hints': {'z0': 199, 'y1': 10, 'x2': 64, 'r0_3': 10}, 'persistent_reduction': True}], 'npu_combo_per_subkernel': True, 'declared_constexpr_names': ('NPU_SUBKERNEL', 'Z0BLOCK_SUB_0', 'Z0BLOCK_SUB_1', 'Y1BLOCK_SUB_1')}
)
@triton.jit
def triton_poi_fused_0(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr3, out_ptr4, Z0BLOCK_0, Z0BLOCK_1, NPU_SUBKERNEL : tl.constexpr, Z0BLOCK_SUB_0 : tl.constexpr, Z0BLOCK_SUB_1 : tl.constexpr, Y1BLOCK_SUB_1 : tl.constexpr):
    pid = tl.program_id(0)
    num_blocks_0 = ((199 // Z0BLOCK_0) + (199 % Z0BLOCK_0 != 0))
    num_blocks_1 = num_blocks_0 + ((199 // Z0BLOCK_1) + (199 % Z0BLOCK_1 != 0))
    if NPU_SUBKERNEL == 0 or (NPU_SUBKERNEL == -1 and pid < num_blocks_0):
        pid_offset = pid
        combo_pid_0 = pid_offset
        z0_numel = 199
        y1_numel = 10
        x2_numel = 64
        znumel = z0_numel
        ynumel = y1_numel
        Y1BLOCK_SUB: tl.constexpr = 10
        xnumel = x2_numel
        X2BLOCK_SUB: tl.constexpr = 64
        z0_offset = combo_pid_0 * Z0BLOCK_0
        base_z0= tl.arange(0, Z0BLOCK_SUB_0)
        loops_z0 = (Z0BLOCK_0 + Z0BLOCK_SUB_0 - 1) // Z0BLOCK_SUB_0
        base_y1= tl.arange(0, Y1BLOCK_SUB)
        base_x2= tl.arange(0, X2BLOCK_SUB)
        for loop_z0 in range(loops_z0):
            zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB_0
            z0_index_1d = zoffset + base_z0
            z0 = z0_index_1d[:, None, None]
            zindex = z0
            z0_mask_1d = z0_index_1d < min(Z0BLOCK_0+z0_offset, z0_numel)
            z0_mask = z0_mask_1d[:, None, None]
            yoffset = 0
            y1_index_1d = yoffset + base_y1
            y1 = y1_index_1d[None, :, None]
            yindex = y1
            y1_mask_1d = y1_index_1d < y1_numel
            y1_mask = y1_mask_1d[None, :, None]
            xoffset = 0
            x2_index_1d = xoffset + base_x2
            x2 = x2_index_1d[None, None, :]
            xindex = x2
            x2_mask_1d = x2_index_1d < x2_numel
            x2_mask = x2_mask_1d[None, None, :]
            tmp0 = tl.load(in_ptr0 + (x2 + 384*y1 + 3840*z0), x2_mask & y1_mask & z0_mask).to(tl.float32)
            tmp2 = tl.load(in_ptr0 + (64 + x2 + 384*y1 + 3840*z0), x2_mask & y1_mask & z0_mask).to(tl.float32)
            tmp5 = tl.load(in_ptr0 + (128 + x2 + 384*y1 + 3840*z0), x2_mask & y1_mask & z0_mask).to(tl.float32)
            tmp8 = tl.load(in_ptr0 + (192 + x2 + 384*y1 + 3840*z0), x2_mask & y1_mask & z0_mask).to(tl.float32)
            tmp11 = tl.load(in_ptr0 + (256 + x2 + 384*y1 + 3840*z0), x2_mask & y1_mask & z0_mask).to(tl.float32)
            tmp14 = tl.load(in_ptr0 + (320 + x2 + 384*y1 + 3840*z0), x2_mask & y1_mask & z0_mask).to(tl.float32)
            tmp1 = tmp0.to(tl.float32)
            tmp3 = tmp2.to(tl.float32)
            tmp4 = tmp1 + tmp3
            tmp6 = tmp5.to(tl.float32)
            tmp7 = tmp4 + tmp6
            tmp9 = tmp8.to(tl.float32)
            tmp10 = tmp7 + tmp9
            tmp12 = tmp11.to(tl.float32)
            tmp13 = tmp10 + tmp12
            tmp15 = tmp14.to(tl.float32)
            tmp16 = tmp13 + tmp15
            tmp17 = tl.full([1, 1, 1], 6.0, tl.float32)
            tmp18 = (tmp16 / tmp17)
            tmp19 = tmp18.to(tl.float32)
            tl.store(out_ptr0 + (x2 + 64*y1 + 640*z0), tmp19, x2_mask & y1_mask & z0_mask)
            tl.store(out_ptr1 + (x2 + 64*y1 + 3200*z0), tmp19, x2_mask & y1_mask & z0_mask)
    elif NPU_SUBKERNEL == 1 or (NPU_SUBKERNEL == -1 and pid < num_blocks_1):
        pid_offset = pid if NPU_SUBKERNEL == 1 else pid - num_blocks_0
        combo_pid_0 = pid_offset
        z0_numel = 199
        y1_numel = 10
        x2_numel = 64
        r0_3_numel = 10
        znumel = z0_numel
        ynumel = y1_numel
        xnumel = x2_numel
        X2BLOCK_SUB: tl.constexpr = 64
        r0_numel = r0_3_numel
        R0_3BLOCK_SUB: tl.constexpr = 10
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_3BLOCK_SUB
        z0_offset = combo_pid_0 * Z0BLOCK_1
        base_z0= tl.arange(0, Z0BLOCK_SUB_1)
        loops_z0 = (Z0BLOCK_1 + Z0BLOCK_SUB_1 - 1) // Z0BLOCK_SUB_1
        base_y1= tl.arange(0, Y1BLOCK_SUB_1)
        loops_y1 = (y1_numel + Y1BLOCK_SUB_1 - 1) // Y1BLOCK_SUB_1
        base_x2= tl.arange(0, X2BLOCK_SUB)
        base_r0_3= tl.arange(0, R0_3BLOCK_SUB)
        for loop_z0 in range(loops_z0):
            zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB_1
            z0_index_1d = zoffset + base_z0
            z0 = z0_index_1d[:, None, None, None]
            zindex = z0
            z0_mask_1d = z0_index_1d < min(Z0BLOCK_1+z0_offset, z0_numel)
            z0_mask = z0_mask_1d[:, None, None, None]
            for loop_y1 in range(loops_y1):
                yoffset = loop_y1 * Y1BLOCK_SUB_1
                y1_index_1d = yoffset + base_y1
                y1 = y1_index_1d[None, :, None, None]
                yindex = y1
                y1_mask_1d = y1_index_1d < y1_numel
                y1_mask = y1_mask_1d[None, :, None, None]
                xoffset = 0
                x2_index_1d = xoffset + base_x2
                x2 = x2_index_1d[None, None, :, None]
                xindex = x2
                x2_mask_1d = x2_index_1d < x2_numel
                x2_mask = x2_mask_1d[None, None, :, None]
                r0_offset = 0
                r0_3_index_1d = r0_offset + base_r0_3
                r0_3 = r0_3_index_1d[None, None, None, :]
                r0_index = r0_3
                r0_3_mask_1d = r0_3_index_1d < r0_3_numel
                r0_3_mask = r0_3_mask_1d[None, None, None, :]
                roffset = r0_offset
                rindex = r0_index
                tmp20 = tl.load(in_ptr1 + (x2 + 64*r0_3 + 640*y1 + 6400*z0), r0_3_mask & x2_mask & y1_mask & z0_mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
                tmp21 = tmp20.to(tl.float32)
                tmp22 = tl.broadcast_to(tmp21, [Z0BLOCK_SUB_1, Y1BLOCK_SUB_1, X2BLOCK_SUB, R0_3BLOCK_SUB])
                tmp24 = tl.where(r0_3_mask, tmp22, 0)
                tmp25 = tl.sum(tmp24, 3)[:, :, :, None].to(tl.float32)
                tmp26 = tl.full([1, 1, 1, 1], 10.0, tl.float32)
                tmp27 = (tmp25 / tmp26)
                tmp28 = tmp27.to(tl.float32)
                tl.store(out_ptr3 + (x2 + 64*y1 + 640*z0), tmp28, x2_mask & y1_mask & z0_mask)
                tl.store(out_ptr4 + (x2 + 64*y1 + 3200*z0), tmp28, x2_mask & y1_mask & z0_mask)
    else:
        pass
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/mean-cat/inductor-cache/tmpci7e3rwn/o4/co4uneakovluoecitsmam7a5xqnni2d7c2tphd2gyjnyg7kpedzz.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
# SchedulerNodes: [ForeachKernelSchedulerNode(nodes=op3_op6_op7)]

triton_for_fused_1 = async_compile.triton('triton_for_fused_1', '''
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
from torch_npu._inductor.runtime import triton_helpers as npu_triton_helpers
from torch_npu._inductor.runtime.triton_helpers import npu_adapted_upstream_helpers as triton_helpers
from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.foreach(
    size_hints={'y0': 597, 'x1': 640},
    num_warps=8,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp16', 'out_ptr0': '*fp16', 'out_ptr1': '*fp16', 'out_ptr2': '*fp16', 'Y0BLOCK_0': 'i32', 'Y0BLOCK_1': 'i32', 'Y0BLOCK_2': 'i32', 'NPU_SUBKERNEL': 'constexpr', 'Y0BLOCK_SUB_0': 'constexpr', 'Y0BLOCK_SUB_1': 'constexpr', 'Y0BLOCK_SUB_2': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'autotune_hints': set(), 'kernel_name': 'triton_for_fused_1', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [1], 'axis_names': ['y0', 'x1'], 'axis_static_values': (('y0', 199), ('x1', 640)), 'low_dims': {1}, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float16, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Y0BLOCK_0', 'Y0BLOCK_1', 'Y0BLOCK_2'), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': (), 'axis_shape_multiples': (), 'optimize_mem': True, 'combo_grid_meta': {'num_kernels': 3, 'subkernel_grids': [[(199, 'Y0BLOCK_0')], [(199, 'Y0BLOCK_1')], [(199, 'Y0BLOCK_2')]]}, 'combo_subkernel_meta': [{'axis_names': ['y0', 'x1'], 'tiling_axis': [0, 1], 'no_loop_axis': [1], 'split_axis': [0], 'low_dims': {1}, 'split_axis_dtype': torch.float16, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'size_hints': {'y0': 199, 'x1': 640}, 'persistent_reduction': False}, {'axis_names': ['y0', 'x1'], 'tiling_axis': [0, 1], 'no_loop_axis': [1], 'split_axis': [0], 'low_dims': {1}, 'split_axis_dtype': torch.float16, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'size_hints': {'y0': 199, 'x1': 640}, 'persistent_reduction': False}, {'axis_names': ['y0', 'x1'], 'tiling_axis': [0, 1], 'no_loop_axis': [1], 'split_axis': [0], 'low_dims': {1}, 'split_axis_dtype': torch.float16, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'size_hints': {'y0': 199, 'x1': 640}, 'persistent_reduction': False}], 'npu_combo_per_subkernel': True, 'declared_constexpr_names': ('NPU_SUBKERNEL', 'Y0BLOCK_SUB_0', 'Y0BLOCK_SUB_1', 'Y0BLOCK_SUB_2')},
)
@triton.jit
def triton_for_fused_1(in_ptr0, out_ptr0, out_ptr1, out_ptr2, Y0BLOCK_0, Y0BLOCK_1, Y0BLOCK_2, NPU_SUBKERNEL : tl.constexpr, Y0BLOCK_SUB_0 : tl.constexpr, Y0BLOCK_SUB_1 : tl.constexpr, Y0BLOCK_SUB_2 : tl.constexpr):
    pid = tl.program_id(0)
    num_blocks_0 = ((199 // Y0BLOCK_0) + (199 % Y0BLOCK_0 != 0))
    num_blocks_1 = num_blocks_0 + ((199 // Y0BLOCK_1) + (199 % Y0BLOCK_1 != 0))
    num_blocks_2 = num_blocks_1 + ((199 // Y0BLOCK_2) + (199 % Y0BLOCK_2 != 0))
    if NPU_SUBKERNEL == 0 or (NPU_SUBKERNEL == -1 and pid < num_blocks_0):
        pid_offset = pid
        combo_pid_0 = pid_offset
        y0_numel = 199
        x1_numel = 640
        ynumel = y0_numel
        xnumel = x1_numel
        X1BLOCK_SUB: tl.constexpr = 640
        y0_offset = combo_pid_0 * Y0BLOCK_0
        base_y0= tl.arange(0, Y0BLOCK_SUB_0)
        loops_y0 = (Y0BLOCK_0 + Y0BLOCK_SUB_0 - 1) // Y0BLOCK_SUB_0
        base_x1= tl.arange(0, X1BLOCK_SUB)
        for loop_y0 in range(loops_y0):
            yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB_0
            y0_index_1d = yoffset + base_y0
            y0 = y0_index_1d[:, None]
            yindex = y0
            y0_mask_1d = y0_index_1d < min(Y0BLOCK_0+y0_offset, y0_numel)
            y0_mask = y0_mask_1d[:, None]
            xoffset = 0
            x1_index_1d = xoffset + base_x1
            x1 = x1_index_1d[None, :]
            xindex = x1
            tmp0 = tl.load(in_ptr0 + (x1 + 640*y0), y0_mask)
            tl.store(out_ptr0 + (x1 + 3200*y0), tmp0, y0_mask)
    elif NPU_SUBKERNEL == 1 or (NPU_SUBKERNEL == -1 and pid < num_blocks_1):
        pid_offset = pid if NPU_SUBKERNEL == 1 else pid - num_blocks_0
        combo_pid_0 = pid_offset
        y0_numel = 199
        x1_numel = 640
        ynumel = y0_numel
        xnumel = x1_numel
        X1BLOCK_SUB: tl.constexpr = 640
        y0_offset = combo_pid_0 * Y0BLOCK_1
        base_y0= tl.arange(0, Y0BLOCK_SUB_1)
        loops_y0 = (Y0BLOCK_1 + Y0BLOCK_SUB_1 - 1) // Y0BLOCK_SUB_1
        base_x1= tl.arange(0, X1BLOCK_SUB)
        for loop_y0 in range(loops_y0):
            yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB_1
            y0_index_1d = yoffset + base_y0
            y0 = y0_index_1d[:, None]
            yindex = y0
            y0_mask_1d = y0_index_1d < min(Y0BLOCK_1+y0_offset, y0_numel)
            y0_mask = y0_mask_1d[:, None]
            xoffset = 0
            x1_index_1d = xoffset + base_x1
            x1 = x1_index_1d[None, :]
            xindex = x1
            tmp1 = tl.load(in_ptr0 + (x1 + 640*y0), y0_mask)
            tl.store(out_ptr1 + (x1 + 3200*y0), tmp1, y0_mask)
    elif NPU_SUBKERNEL == 2 or (NPU_SUBKERNEL == -1 and pid < num_blocks_2):
        pid_offset = pid if NPU_SUBKERNEL == 2 else pid - num_blocks_1
        combo_pid_0 = pid_offset
        y0_numel = 199
        x1_numel = 640
        ynumel = y0_numel
        xnumel = x1_numel
        X1BLOCK_SUB: tl.constexpr = 640
        y0_offset = combo_pid_0 * Y0BLOCK_2
        base_y0= tl.arange(0, Y0BLOCK_SUB_2)
        loops_y0 = (Y0BLOCK_2 + Y0BLOCK_SUB_2 - 1) // Y0BLOCK_SUB_2
        base_x1= tl.arange(0, X1BLOCK_SUB)
        for loop_y0 in range(loops_y0):
            yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB_2
            y0_index_1d = yoffset + base_y0
            y0 = y0_index_1d[:, None]
            yindex = y0
            y0_mask_1d = y0_index_1d < min(Y0BLOCK_2+y0_offset, y0_numel)
            y0_mask = y0_mask_1d[:, None]
            xoffset = 0
            x1_index_1d = xoffset + base_x1
            x1 = x1_index_1d[None, :]
            xindex = x1
            tmp2 = tl.load(in_ptr0 + (x1 + 640*y0), y0_mask)
            tl.store(out_ptr2 + (x1 + 3200*y0), tmp2, y0_mask)
    else:
        pass
''', device_str='npu')


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, arg1_1, arg2_1 = args
        args.clear()
        with torch.npu.utils.device(0):
            torch.npu.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            arg1_1 = copy_if_misaligned(arg1_1)
            buf0 = empty_strided_npu((199, 10, 64), (640, 64, 1), torch.float16)
            buf8 = empty_strided_npu((199, 3200), (3200, 1), torch.float16)
            buf4 = reinterpret_tensor(buf8, (199, 640), (3200, 1), 640)  # alias
            buf2 = empty_strided_npu((199, 10, 64), (640, 64, 1), torch.float16)
            buf5 = reinterpret_tensor(buf8, (199, 640), (3200, 1), 1280)  # alias
            # Unsorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] triton_poi_fused_0:1
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_0.run(arg0_1, arg1_1, buf0, buf4, buf2, buf5, stream=raw_stream0)
            del arg0_1
            del arg1_1
            arg2_1 = copy_if_misaligned(arg2_1)
            buf3 = reinterpret_tensor(buf8, (199, 640), (3200, 1), 0)  # alias
            buf6 = reinterpret_tensor(buf8, (199, 640), (3200, 1), 1920)  # alias
            buf7 = reinterpret_tensor(buf8, (199, 640), (3200, 1), 2560)  # alias
            # Topologically Sorted Source Nodes: [mean_dim, a, mean_dim_1, b, cat_default], Original ATen: [aten.mean, aten.view, aten.cat]
            # [Provenance debug handles] triton_for_fused_1:2
            raw_stream0 = get_raw_stream(0)
            triton_for_fused_1.run(arg2_1, buf3, buf6, buf7, stream=raw_stream0)
            del arg2_1
        return (reinterpret_tensor(buf0, (199, 640), (640, 1), 0), reinterpret_tensor(buf2, (199, 640), (640, 1), 0), buf8, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((199, 10, 6, 64), (3840, 384, 64, 1), device='npu:0', dtype=torch.float16)
    arg1_1 = rand_strided((199, 10, 10, 64), (6400, 640, 64, 1), device='npu:0', dtype=torch.float16)
    arg2_1 = rand_strided((199, 640), (640, 1), device='npu:0', dtype=torch.float16)
    return [arg0_1, arg1_1, arg2_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='npu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
