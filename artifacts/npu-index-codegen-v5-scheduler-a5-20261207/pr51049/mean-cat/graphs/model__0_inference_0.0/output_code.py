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


# kernel path: /home/l30023782/PTA_210/pr51001-three-path-profile-20261207.cT4ArbT8/results-tiling/pr51049-no-linear/inductor-cache/tmppa6bp1ex/2e/c2eqakhtv4fighpeytjzqq45hwn2yugpbpbodl2z5cpmdyuxuhzp.py
# Topologically Sorted Source Nodes: [mean_dim], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   mean_dim => mean
# Graph fragment:
#   %arg0_1 : Tensor "f16[199, 10, 6, 64][3840, 384, 64, 1]npu:0" = PlaceHolder[target=arg0_1]
#   %mean : Tensor "f16[199, 10, 64][640, 64, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%arg0_1, [2]), kwargs = {})
#   return %mean
triton_poi_fused_mean_0 = async_compile.triton('triton_poi_fused_mean_0', '''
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

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp16', 'out_ptr0': '*fp16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_mean_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0], 'low_dims': [0], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x']},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mean_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 127360
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 64)
    x1 = xindex // 64
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 384*x1), xmask).to(tl.float32)
    tmp2 = tl.load(in_ptr0 + (64 + x0 + 384*x1), xmask).to(tl.float32)
    tmp5 = tl.load(in_ptr0 + (128 + x0 + 384*x1), xmask).to(tl.float32)
    tmp8 = tl.load(in_ptr0 + (192 + x0 + 384*x1), xmask).to(tl.float32)
    tmp11 = tl.load(in_ptr0 + (256 + x0 + 384*x1), xmask).to(tl.float32)
    tmp14 = tl.load(in_ptr0 + (320 + x0 + 384*x1), xmask).to(tl.float32)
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
    tmp17 = tl.full([1], 6.0, tl.float32)
    tmp18 = (tmp16 / tmp17)
    tmp19 = tmp18.to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp19, xmask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/pr51001-three-path-profile-20261207.cT4ArbT8/results-tiling/pr51049-no-linear/inductor-cache/tmppa6bp1ex/me/cmervdolcrqsdh4ncznebxqso7ri6a4w26zmzf6mehkf237ppwnq.py
# Topologically Sorted Source Nodes: [mean_dim, a, mean_dim_1, b, cat_default], Original ATen: [aten.mean, aten.view, aten.cat]
# Source node to ATen node mapping:
#   a => view
#   b => view_1
#   cat_default => cat
#   mean_dim => mean
#   mean_dim_1 => mean_1
# Graph fragment:
#   %arg1_1 : Tensor "f16[199, 10, 10, 64][6400, 640, 64, 1]npu:0" = PlaceHolder[target=arg1_1]
#   %buf1 : Tensor "f32[199, 10, 64][640, 64, 1]npu:0" = PlaceHolder[target=buf1]
#   %mean_1 : Tensor "f16[199, 10, 64][640, 64, 1]npu:0" = PlaceHolder[target=mean_1]
#   %mean : Tensor "f16[199, 10, 64][640, 64, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%arg0_1, [2]), kwargs = {})
#   %view : Tensor "f16[199, 640][640, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mean, [199, 640]), kwargs = {})
#   %mean_1 : Tensor "f16[199, 10, 64][640, 64, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%arg1_1, [2]), kwargs = {})
#   %view_1 : Tensor "f16[199, 640][640, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_1, [199, 640]), kwargs = {})
#   %cat : Tensor "f16[199, 3200][3200, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%arg2_1, %view, %view_1, %arg2_1, %arg2_1], 1), kwargs = {})
#   return %buf1,%mean_1,%buf5
triton_per_fused_cat_mean_view_1 = async_compile.triton('triton_per_fused_cat_mean_view_1', '''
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

@triton_heuristics.persistent_reduction(
    size_hints={'x': 131072, 'r0_': 16},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp16', 'out_ptr1': '*fp16', 'out_ptr2': '*fp16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_cat_mean_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': set(), 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_per_fused_cat_mean_view_1(in_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 127360
    r0_numel = 10
    R0_BLOCK: tl.constexpr = 16
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_2 = r0_index
    x0 = (xindex % 64)
    x1 = xindex // 64
    x3 = xindex
    x4 = (xindex % 640)
    x5 = xindex // 640
    tmp0 = tl.load(in_ptr0 + (x0 + 64*r0_2 + 640*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.where(r0_mask & xmask, tmp2, 0)
    tmp5 = tl.sum(tmp4, 1)[:, None].to(tl.float32)
    tmp6 = tl.full([1, 1], 10.0, tl.float32)
    tmp7 = (tmp5 / tmp6)
    tmp8 = tmp7.to(tl.float32)
    tl.store(out_ptr1 + (x3), tmp8, xmask)
    tl.store(out_ptr2 + (x4 + 3200*x5), tmp8, xmask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/pr51001-three-path-profile-20261207.cT4ArbT8/results-tiling/pr51049-no-linear/inductor-cache/tmppa6bp1ex/5s/c5s7okwsrdk4dym2zscdgtgm33zfzcagogdxipghis7ud7lhou3t.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
# SchedulerNodes: [ForeachKernelSchedulerNode(nodes=op3_op6_op7)]

triton_for_fused_2 = async_compile.triton('triton_for_fused_2', '''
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

@triton_heuristics.foreach(
    size_hints={'y0': 597, 'x1': 640},
    num_warps=8,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp16', 'out_ptr0': '*fp16', 'out_ptr1': '*fp16', 'out_ptr2': '*fp16', 'Y0BLOCK_0': 'i32', 'Y0BLOCK_1': 'i32', 'Y0BLOCK_2': 'i32', 'NPU_SUBKERNEL': 'constexpr', 'Y0BLOCK_SUB_0': 'constexpr', 'Y0BLOCK_SUB_1': 'constexpr', 'Y0BLOCK_SUB_2': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'autotune_hints': set(), 'kernel_name': 'triton_for_fused_2', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [1], 'axis_names': ['y0', 'x1'], 'axis_static_values': (('y0', 199), ('x1', 640)), 'low_dims': {1}, 'num_load': 1, 'num_store': 0, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float16, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Y0BLOCK_0', 'Y0BLOCK_1', 'Y0BLOCK_2'), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': (), 'optimize_mem': True, 'combo_grid_meta': {'num_kernels': 3, 'min_blocks': 0, 'default_config': {'XBLOCK': 'Y0BLOCK_0'}, 'split_numels': [199, 199, 199], 'no_split': [False, False, False], 'split_block': 'Y0BLOCK_0', 'no_x_dim_0': False, 'xnumel_0': 199, 'no_x_dim_1': False, 'xnumel_1': 199, 'no_x_dim_2': False, 'xnumel_2': 199, 'subkernel_grids': [[(199, 'Y0BLOCK_0')], [(199, 'Y0BLOCK_1')], [(199, 'Y0BLOCK_2')]]}, 'combo_subkernel_meta': [{'axis_names': ['y0', 'x1'], 'tiling_axis': [0, 1], 'no_loop_axis': [1], 'split_axis': [0], 'low_dims': {1}, 'split_axis_dtype': torch.float16, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'size_hints': {'y0': 199, 'x1': 640}, 'persistent_reduction': False}, {'axis_names': ['y0', 'x1'], 'tiling_axis': [0, 1], 'no_loop_axis': [1], 'split_axis': [0], 'low_dims': {1}, 'split_axis_dtype': torch.float16, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'size_hints': {'y0': 199, 'x1': 640}, 'persistent_reduction': False}, {'axis_names': ['y0', 'x1'], 'tiling_axis': [0, 1], 'no_loop_axis': [1], 'split_axis': [0], 'low_dims': {1}, 'split_axis_dtype': torch.float16, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'size_hints': {'y0': 199, 'x1': 640}, 'persistent_reduction': False}], 'npu_combo_per_subkernel': True, 'declared_constexpr_names': ('NPU_SUBKERNEL', 'Y0BLOCK_SUB_0', 'Y0BLOCK_SUB_1', 'Y0BLOCK_SUB_2')},
)
@triton.jit
def triton_for_fused_2(in_ptr0, out_ptr0, out_ptr1, out_ptr2, Y0BLOCK_0, Y0BLOCK_1, Y0BLOCK_2, NPU_SUBKERNEL : tl.constexpr, Y0BLOCK_SUB_0 : tl.constexpr, Y0BLOCK_SUB_1 : tl.constexpr, Y0BLOCK_SUB_2 : tl.constexpr):
    pid = tl.program_id(0)
    num_blocks_0 = tl.cdiv(199, Y0BLOCK_0)
    num_blocks_1 = num_blocks_0 + tl.cdiv(199, Y0BLOCK_1)
    num_blocks_2 = num_blocks_1 + tl.cdiv(199, Y0BLOCK_2)
    if NPU_SUBKERNEL == 0 or (NPU_SUBKERNEL == -1 and pid < num_blocks_0):
        pid_offset = pid if NPU_SUBKERNEL == 0 else pid
        y0_numel = 199
        x1_numel = 640
        X1BLOCK_SUB: tl.constexpr = 640
        local_pid = pid_offset
        pid_offset_y0 = local_pid
        y0_offset = pid_offset_y0 * Y0BLOCK_0
        base_y0= tl.arange(0, Y0BLOCK_SUB_0)
        loops_y0 = (Y0BLOCK_0 + Y0BLOCK_SUB_0 - 1) // Y0BLOCK_SUB_0
        base_x1= tl.arange(0, X1BLOCK_SUB)
        for loop_y0 in range(loops_y0):
            y0 = y0_offset + (loop_y0 * Y0BLOCK_SUB_0) + base_y0[:,None]
            y0_mask = y0 < min(Y0BLOCK_0+y0_offset, y0_numel)
            x1 = base_x1[None,:]
            tmp0 = tl.load(in_ptr0 + (x1 + 640*y0), y0_mask)
            tl.store(out_ptr0 + (x1 + 3200*y0), tmp0, y0_mask)
    elif NPU_SUBKERNEL == 1 or (NPU_SUBKERNEL == -1 and pid < num_blocks_1):
        pid_offset = pid if NPU_SUBKERNEL == 1 else pid - num_blocks_0
        y0_numel = 199
        x1_numel = 640
        X1BLOCK_SUB: tl.constexpr = 640
        local_pid = pid_offset
        pid_offset_y0 = local_pid
        y0_offset = pid_offset_y0 * Y0BLOCK_1
        base_y0= tl.arange(0, Y0BLOCK_SUB_1)
        loops_y0 = (Y0BLOCK_1 + Y0BLOCK_SUB_1 - 1) // Y0BLOCK_SUB_1
        base_x1= tl.arange(0, X1BLOCK_SUB)
        for loop_y0 in range(loops_y0):
            y0 = y0_offset + (loop_y0 * Y0BLOCK_SUB_1) + base_y0[:,None]
            y0_mask = y0 < min(Y0BLOCK_1+y0_offset, y0_numel)
            x1 = base_x1[None,:]
            tmp1 = tl.load(in_ptr0 + (x1 + 640*y0), y0_mask)
            tl.store(out_ptr1 + (x1 + 3200*y0), tmp1, y0_mask)
    elif NPU_SUBKERNEL == 2 or (NPU_SUBKERNEL == -1 and pid < num_blocks_2):
        pid_offset = pid if NPU_SUBKERNEL == 2 else pid - num_blocks_1
        y0_numel = 199
        x1_numel = 640
        X1BLOCK_SUB: tl.constexpr = 640
        local_pid = pid_offset
        pid_offset_y0 = local_pid
        y0_offset = pid_offset_y0 * Y0BLOCK_2
        base_y0= tl.arange(0, Y0BLOCK_SUB_2)
        loops_y0 = (Y0BLOCK_2 + Y0BLOCK_SUB_2 - 1) // Y0BLOCK_SUB_2
        base_x1= tl.arange(0, X1BLOCK_SUB)
        for loop_y0 in range(loops_y0):
            y0 = y0_offset + (loop_y0 * Y0BLOCK_SUB_2) + base_y0[:,None]
            y0_mask = y0 < min(Y0BLOCK_2+y0_offset, y0_numel)
            x1 = base_x1[None,:]
            tmp2 = tl.load(in_ptr0 + (x1 + 640*y0), y0_mask)
            tl.store(out_ptr2 + (x1 + 3200*y0), tmp2, y0_mask)
    else:
        pass
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/pr51001-three-path-profile-20261207.cT4ArbT8/results-tiling/pr51049-no-linear/inductor-cache/tmppa6bp1ex/sp/csp2appi7upodageq6x4nckyo4z42vnrqb2t6lhbnjaujrzyemxt.py
# Topologically Sorted Source Nodes: [mean_dim, a, mean_dim_1, b, cat_default], Original ATen: [aten.mean, aten.view, aten.cat]
# Source node to ATen node mapping:
#   a => view
#   b => view_1
#   cat_default => cat
#   mean_dim => mean
#   mean_dim_1 => mean_1
# Graph fragment:
#   %mean : Tensor "f16[199, 10, 64][640, 64, 1]npu:0" = PlaceHolder[target=mean]
#   %mean : Tensor "f16[199, 10, 64][640, 64, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%arg0_1, [2]), kwargs = {})
#   %view : Tensor "f16[199, 640][640, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mean, [199, 640]), kwargs = {})
#   %mean_1 : Tensor "f16[199, 10, 64][640, 64, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%arg1_1, [2]), kwargs = {})
#   %view_1 : Tensor "f16[199, 640][640, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_1, [199, 640]), kwargs = {})
#   %cat : Tensor "f16[199, 3200][3200, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%arg2_1, %view, %view_1, %arg2_1, %arg2_1], 1), kwargs = {})
#   return %buf4
# SchedulerNodes: [SchedulerNode(name='op4')]

triton_poi_fused_cat_mean_view_3 = async_compile.triton('triton_poi_fused_cat_mean_view_3', '''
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

@triton_heuristics.pointwise(
    size_hints={'y0': 199, 'x1': 640}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp16', 'out_ptr0': '*fp16', 'y0_numel': 'i32', 'x1_numel': 'i32', 'Y0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_mean_view_3', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [1], 'axis_names': ['y0', 'x1'], 'axis_static_values': (('y0', 199), ('x1', 640)), 'low_dims': {1}, 'num_load': 1, 'num_store': 0, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float16, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Y0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_mean_view_3(in_ptr0, out_ptr0, y0_numel, x1_numel, Y0BLOCK, Y0BLOCK_SUB : tl.constexpr):
    x1_numel = 640
    X1BLOCK_SUB: tl.constexpr = 640
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    base_x1= tl.arange(0, X1BLOCK_SUB)
    for loop_y0 in range(loops_y0):
        y0 = y0_offset + (loop_y0 * Y0BLOCK_SUB) + base_y0[:,None]
        y0_mask = y0 < min(Y0BLOCK+y0_offset, y0_numel)
        x1 = base_x1[None,:]
        tmp0 = tl.load(in_ptr0 + (x1 + 640*y0), y0_mask)
        tl.store(out_ptr0 + (x1 + 3200*y0), tmp0, y0_mask)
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
            # Topologically Sorted Source Nodes: [mean_dim], Original ATen: [aten.mean]
            # [Provenance debug handles] triton_poi_fused_mean_0:1
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mean_0.run(arg0_1, buf0, 127360, stream=raw_stream0)
            del arg0_1
            buf2 = empty_strided_npu((199, 10, 64), (640, 64, 1), torch.float16)
            buf8 = empty_strided_npu((199, 3200), (3200, 1), torch.float16)
            buf5 = reinterpret_tensor(buf8, (199, 640), (3200, 1), 1280)  # alias
            # Topologically Sorted Source Nodes: [mean_dim, a, mean_dim_1, b, cat_default], Original ATen: [aten.mean, aten.view, aten.cat]
            # [Provenance debug handles] triton_per_fused_cat_mean_view_1:2
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_cat_mean_view_1.run(arg1_1, buf2, buf5, 127360, 10, stream=raw_stream0)
            del arg1_1
            arg2_1 = copy_if_misaligned(arg2_1)
            buf3 = reinterpret_tensor(buf8, (199, 640), (3200, 1), 0)  # alias
            buf6 = reinterpret_tensor(buf8, (199, 640), (3200, 1), 1920)  # alias
            buf7 = reinterpret_tensor(buf8, (199, 640), (3200, 1), 2560)  # alias
            # Topologically Sorted Source Nodes: [mean_dim, a, mean_dim_1, b, cat_default], Original ATen: [aten.mean, aten.view, aten.cat]
            # [Provenance debug handles] triton_for_fused_2:3
            raw_stream0 = get_raw_stream(0)
            triton_for_fused_2.run(arg2_1, buf3, buf6, buf7, stream=raw_stream0)
            del arg2_1
            buf4 = reinterpret_tensor(buf8, (199, 640), (3200, 1), 640)  # alias
            # Topologically Sorted Source Nodes: [mean_dim, a, mean_dim_1, b, cat_default], Original ATen: [aten.mean, aten.view, aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_mean_view_3:4
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mean_view_3.run(buf0, buf4, 199, 640, stream=raw_stream0)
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
