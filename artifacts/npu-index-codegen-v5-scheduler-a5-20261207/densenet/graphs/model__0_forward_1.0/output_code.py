# AOT ID: ['0_forward']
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
from torch_npu._C import _npu_getCurrentRawStreamNoWait as get_raw_stream
from torch._C._dynamo.guards import copy_if_misaligned
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch_npu._C import _npu_getCurrentRawStreamNoWait as get_raw_stream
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


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/mo/cmovbgawoykmanlkw2ye557jd5oezws2tybqhhz5ao2xmmcsda6n.py
# Topologically Sorted Source Nodes: [input_1, input_2, input_7], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   input_1 => add, add_1, mul_1, mul_2, reciprocal, sqrt, sub, unsqueeze, unsqueeze_1, unsqueeze_2, unsqueeze_3, unsqueeze_4, unsqueeze_5, unsqueeze_6, unsqueeze_7
#   input_2 => relu
#   input_7 => cat
# Graph fragment:
#   %primals_1 : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0" = PlaceHolder[target=primals_1]
#   %primals_2 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_3]
#   %primals_4 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_4]
#   %primals_5 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_5]
#   %add : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_3, 1e-05), kwargs = {})
#   %sqrt : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add,), kwargs = {})
#   %reciprocal : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt,), kwargs = {})
#   %unsqueeze : Tensor "f32[144, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_2, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[144, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, -1), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[144, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal, -1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[144, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, -1), kwargs = {})
#   %sub : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %unsqueeze_1), kwargs = {})
#   %mul_1 : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %unsqueeze_3), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[144, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_4, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[144, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, -1), kwargs = {})
#   %mul_2 : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1, %unsqueeze_5), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[144, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_5, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f32[144, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -1), kwargs = {})
#   %add_1 : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_2, %unsqueeze_7), kwargs = {})
#   %relu : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_1,), kwargs = {})
#   %cat : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_1, %primals_1], 1), kwargs = {})
#   return %relu,%buf7
# SchedulerNodes: [SchedulerNode(name='op0'), SchedulerNode(name='op7')]

triton_poi_fused__native_batch_norm_legit_no_tr_0 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_tr_0', '''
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
    size_hints={'z0': 128, 'y1': 144, 'x2': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_tr_0', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 144), ('x2', 256)), 'low_dims': {2}, 'num_load': 5, 'num_store': 2, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_tr_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
    znumel = z0_numel
    ynumel = y1_numel
    xnumel = x2_numel
    X2BLOCK_SUB: tl.constexpr = 256
    z0_offset = tl.program_id(0) * Z0BLOCK
    base_z0= tl.arange(0, Z0BLOCK_SUB)
    loops_z0 = (Z0BLOCK + Z0BLOCK_SUB - 1) // Z0BLOCK_SUB
    y1_offset = tl.program_id(1) * Y1BLOCK
    base_y1= tl.arange(0, Y1BLOCK_SUB)
    loops_y1 = (Y1BLOCK + Y1BLOCK_SUB - 1) // Y1BLOCK_SUB
    base_x2= tl.arange(0, X2BLOCK_SUB)
    for loop_z0 in range(loops_z0):
        zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB
        z0_index_1d = zoffset + base_z0
        z0 = z0_index_1d[:, None, None]
        zindex = z0
        z0_mask_1d = z0_index_1d < min(Z0BLOCK+z0_offset, z0_numel)
        z0_mask = z0_mask_1d[:, None, None]
        for loop_y1 in range(loops_y1):
            yoffset = y1_offset + loop_y1 * Y1BLOCK_SUB
            y1_index_1d = yoffset + base_y1
            y1 = y1_index_1d[None, :, None]
            yindex = y1
            y1_mask_1d = y1_index_1d < min(Y1BLOCK+y1_offset, y1_numel)
            y1_mask = y1_mask_1d[None, :, None]
            xoffset = 0
            x2_index_1d = xoffset + base_x2
            x2 = x2_index_1d[None, None, :]
            xindex = x2
            tmp0 = tl.load(in_ptr0 + (x2 + 256*y1 + 36864*z0), y1_mask & z0_mask)
            tmp1 = tl.load(in_ptr1 + (y1), y1_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp10 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp12 = tl.load(in_ptr4 + (y1), y1_mask, eviction_policy='evict_last')
            tmp2 = tmp0 - tmp1
            tmp4 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp5 = tmp3 + tmp4
            tmp6 = tl.sqrt_rn(tmp5)
            tmp7 = tl.full([1, 1, 1], 1.0, tl.float32)
            tmp8 = (tmp7 / tmp6)
            tmp9 = tmp2 * tmp8
            tmp11 = tmp9 * tmp10
            tmp13 = tmp11 + tmp12
            tmp14 = tl.full([1, 1, 1], 0, tl.int32)
            tmp15 = triton_helpers.maximum(tmp14, tmp13)
            tl.store(out_ptr0 + (x2 + 256*y1 + 36864*z0), tmp15, y1_mask & z0_mask)
            tl.store(out_ptr1 + (x2 + 256*y1 + 40960*z0), tmp0, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/3l/c3l2k2o2fl2eja5ylo2vtcpmpjyaml3vbyn7ambwd2kaww2tu6rx.py
# Topologically Sorted Source Nodes: [input_4, input_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_4 => add_2, add_3, mul_4, mul_5, reciprocal_1, sqrt_1, sub_1, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, unsqueeze_8, unsqueeze_9
#   input_5 => relu_1
# Graph fragment:
#   %convolution : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0" = PlaceHolder[target=convolution]
#   %primals_7 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_7]
#   %primals_8 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_8]
#   %primals_9 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_9]
#   %primals_10 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_10]
#   %add_2 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_8, 1e-05), kwargs = {})
#   %sqrt_1 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_2,), kwargs = {})
#   %reciprocal_1 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt_1,), kwargs = {})
#   %unsqueeze_8 : Tensor "f32[32, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_7, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[32, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, -1), kwargs = {})
#   %unsqueeze_10 : Tensor "f32[32, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal_1, -1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[32, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, -1), kwargs = {})
#   %sub_1 : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_9), kwargs = {})
#   %mul_4 : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %unsqueeze_11), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[32, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_9, -1), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[32, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_12, -1), kwargs = {})
#   %mul_5 : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %unsqueeze_13), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[32, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_10, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[32, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %add_3 : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %unsqueeze_15), kwargs = {})
#   %relu_1 : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_3,), kwargs = {})
#   return %relu_1
# SchedulerNodes: [SchedulerNode(name='op3')]

triton_poi_fused__native_batch_norm_legit_no_tr_1 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_tr_1', '''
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
    size_hints={'z0': 128, 'y1': 32, 'x2': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_tr_1', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 32), ('x2', 256)), 'low_dims': {2}, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_tr_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
    znumel = z0_numel
    ynumel = y1_numel
    xnumel = x2_numel
    X2BLOCK_SUB: tl.constexpr = 256
    z0_offset = tl.program_id(0) * Z0BLOCK
    base_z0= tl.arange(0, Z0BLOCK_SUB)
    loops_z0 = (Z0BLOCK + Z0BLOCK_SUB - 1) // Z0BLOCK_SUB
    y1_offset = tl.program_id(1) * Y1BLOCK
    base_y1= tl.arange(0, Y1BLOCK_SUB)
    loops_y1 = (Y1BLOCK + Y1BLOCK_SUB - 1) // Y1BLOCK_SUB
    base_x2= tl.arange(0, X2BLOCK_SUB)
    for loop_z0 in range(loops_z0):
        zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB
        z0_index_1d = zoffset + base_z0
        z0 = z0_index_1d[:, None, None]
        zindex = z0
        z0_mask_1d = z0_index_1d < min(Z0BLOCK+z0_offset, z0_numel)
        z0_mask = z0_mask_1d[:, None, None]
        for loop_y1 in range(loops_y1):
            yoffset = y1_offset + loop_y1 * Y1BLOCK_SUB
            y1_index_1d = yoffset + base_y1
            y1 = y1_index_1d[None, :, None]
            yindex = y1
            y1_mask_1d = y1_index_1d < min(Y1BLOCK+y1_offset, y1_numel)
            y1_mask = y1_mask_1d[None, :, None]
            xoffset = 0
            x2_index_1d = xoffset + base_x2
            x2 = x2_index_1d[None, None, :]
            xindex = x2
            tmp0 = tl.load(in_ptr0 + (x2 + 256*y1 + 8192*z0), y1_mask & z0_mask)
            tmp1 = tl.load(in_ptr1 + (y1), y1_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp10 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp12 = tl.load(in_ptr4 + (y1), y1_mask, eviction_policy='evict_last')
            tmp2 = tmp0 - tmp1
            tmp4 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp5 = tmp3 + tmp4
            tmp6 = tl.sqrt_rn(tmp5)
            tmp7 = tl.full([1, 1, 1], 1.0, tl.float32)
            tmp8 = (tmp7 / tmp6)
            tmp9 = tmp2 * tmp8
            tmp11 = tmp9 * tmp10
            tmp13 = tmp11 + tmp12
            tmp14 = tl.full([1, 1, 1], 0, tl.int32)
            tmp15 = triton_helpers.maximum(tmp14, tmp13)
            tl.store(out_ptr0 + (x2 + 256*y1 + 8192*z0), tmp15, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/ay/caym5nzzlljbyohcolnsjga7ygd54m5a5ovnqtb7yhgart4wm5wv.py
# Topologically Sorted Source Nodes: [input_7], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   input_7 => cat
# Graph fragment:
#   %convolution_1 : Tensor "f32[128, 16, 16, 16][4096, 256, 16, 1]npu:0" = PlaceHolder[target=convolution_1]
#   %cat : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_1, %primals_1], 1), kwargs = {})
#   return %buf6
# SchedulerNodes: [SchedulerNode(name='op6')]

triton_poi_fused_cat_2 = async_compile.triton('triton_poi_fused_cat_2', '''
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
    size_hints={'y0': 128, 'x1': 4096}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'y0_numel': 'i32', 'x1_numel': 'i32', 'Y0BLOCK': 'i32', 'X1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_2', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['y0', 'x1'], 'axis_static_values': (('y0', 128), ('x1', 4096)), 'low_dims': {1}, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Y0BLOCK', 'X1BLOCK'), 'runtime_grid_axes': (('Y0BLOCK', 0), ('X1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_2(in_ptr0, out_ptr0, y0_numel, x1_numel, Y0BLOCK, X1BLOCK, Y0BLOCK_SUB : tl.constexpr, X1BLOCK_SUB : tl.constexpr):
    ynumel = y0_numel
    xnumel = x1_numel
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    x1_offset = tl.program_id(1) * X1BLOCK
    base_x1= tl.arange(0, X1BLOCK_SUB)
    loops_x1 = (X1BLOCK + X1BLOCK_SUB - 1) // X1BLOCK_SUB
    for loop_y0 in range(loops_y0):
        yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB
        y0_index_1d = yoffset + base_y0
        y0 = y0_index_1d[:, None]
        yindex = y0
        y0_mask_1d = y0_index_1d < min(Y0BLOCK+y0_offset, y0_numel)
        y0_mask = y0_mask_1d[:, None]
        for loop_x1 in range(loops_x1):
            xoffset = x1_offset + loop_x1 * X1BLOCK_SUB
            x1_index_1d = xoffset + base_x1
            x1 = x1_index_1d[None, :]
            xindex = x1
            x1_mask_1d = x1_index_1d < min(X1BLOCK+x1_offset, x1_numel)
            x1_mask = x1_mask_1d[None, :]
            tmp0 = tl.load(in_ptr0 + (x1 + 4096*y0), x1_mask & y0_mask)
            tl.store(out_ptr0 + (x1 + 40960*y0), tmp0, x1_mask & y0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/nn/cnnezn576luufk6co7g7oszqpkbrgdcatfsk2l6gkxio2p277obl.py
# Topologically Sorted Source Nodes: [input_8, input_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_8 => add_4, add_5, mul_7, mul_8, reciprocal_2, sqrt_2, sub_2, unsqueeze_16, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23
#   input_9 => relu_2
# Graph fragment:
#   %cat : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0" = PlaceHolder[target=cat]
#   %primals_12 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_12]
#   %primals_13 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_13]
#   %primals_14 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_14]
#   %primals_15 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_15]
#   %add_4 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_13, 1e-05), kwargs = {})
#   %sqrt_2 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_4,), kwargs = {})
#   %reciprocal_2 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt_2,), kwargs = {})
#   %unsqueeze_16 : Tensor "f32[160, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_12, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[160, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, -1), kwargs = {})
#   %unsqueeze_18 : Tensor "f32[160, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal_2, -1), kwargs = {})
#   %unsqueeze_19 : Tensor "f32[160, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, -1), kwargs = {})
#   %sub_2 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %unsqueeze_17), kwargs = {})
#   %mul_7 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %unsqueeze_19), kwargs = {})
#   %unsqueeze_20 : Tensor "f32[160, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_14, -1), kwargs = {})
#   %unsqueeze_21 : Tensor "f32[160, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_20, -1), kwargs = {})
#   %mul_8 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_7, %unsqueeze_21), kwargs = {})
#   %unsqueeze_22 : Tensor "f32[160, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_15, -1), kwargs = {})
#   %unsqueeze_23 : Tensor "f32[160, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, -1), kwargs = {})
#   %add_5 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %unsqueeze_23), kwargs = {})
#   %relu_2 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_5,), kwargs = {})
#   return %relu_2
# SchedulerNodes: [SchedulerNode(name='op9')]

triton_poi_fused__native_batch_norm_legit_no_tr_3 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_tr_3', '''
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
    size_hints={'z0': 128, 'y1': 160, 'x2': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_tr_3', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 160), ('x2', 256)), 'low_dims': {2}, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_tr_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
    znumel = z0_numel
    ynumel = y1_numel
    xnumel = x2_numel
    X2BLOCK_SUB: tl.constexpr = 256
    z0_offset = tl.program_id(0) * Z0BLOCK
    base_z0= tl.arange(0, Z0BLOCK_SUB)
    loops_z0 = (Z0BLOCK + Z0BLOCK_SUB - 1) // Z0BLOCK_SUB
    y1_offset = tl.program_id(1) * Y1BLOCK
    base_y1= tl.arange(0, Y1BLOCK_SUB)
    loops_y1 = (Y1BLOCK + Y1BLOCK_SUB - 1) // Y1BLOCK_SUB
    base_x2= tl.arange(0, X2BLOCK_SUB)
    for loop_z0 in range(loops_z0):
        zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB
        z0_index_1d = zoffset + base_z0
        z0 = z0_index_1d[:, None, None]
        zindex = z0
        z0_mask_1d = z0_index_1d < min(Z0BLOCK+z0_offset, z0_numel)
        z0_mask = z0_mask_1d[:, None, None]
        for loop_y1 in range(loops_y1):
            yoffset = y1_offset + loop_y1 * Y1BLOCK_SUB
            y1_index_1d = yoffset + base_y1
            y1 = y1_index_1d[None, :, None]
            yindex = y1
            y1_mask_1d = y1_index_1d < min(Y1BLOCK+y1_offset, y1_numel)
            y1_mask = y1_mask_1d[None, :, None]
            xoffset = 0
            x2_index_1d = xoffset + base_x2
            x2 = x2_index_1d[None, None, :]
            xindex = x2
            tmp0 = tl.load(in_ptr0 + (x2 + 256*y1 + 40960*z0), y1_mask & z0_mask)
            tmp1 = tl.load(in_ptr1 + (y1), y1_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp10 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp12 = tl.load(in_ptr4 + (y1), y1_mask, eviction_policy='evict_last')
            tmp2 = tmp0 - tmp1
            tmp4 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp5 = tmp3 + tmp4
            tmp6 = tl.sqrt_rn(tmp5)
            tmp7 = tl.full([1, 1, 1], 1.0, tl.float32)
            tmp8 = (tmp7 / tmp6)
            tmp9 = tmp2 * tmp8
            tmp11 = tmp9 * tmp10
            tmp13 = tmp11 + tmp12
            tmp14 = tl.full([1, 1, 1], 0, tl.int32)
            tmp15 = triton_helpers.maximum(tmp14, tmp13)
            tl.store(out_ptr0 + (x2 + 256*y1 + 40960*z0), tmp15, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/bb/cbb54utnsttlroumwbmz3ms3ivzrqiqh2purvx7corimxv66xyd2.py
# Topologically Sorted Source Nodes: [input_11, input_12, input_13, input_18], Original ATen: [aten.avg_pool2d, aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   input_11 => avg_pool2d
#   input_12 => add_6, add_7, mul_10, mul_11, reciprocal_3, sqrt_3, sub_3, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30, unsqueeze_31
#   input_13 => relu_3
#   input_18 => cat_1
# Graph fragment:
#   %convolution_2 : Tensor "f32[128, 80, 16, 16][20480, 256, 16, 1]npu:0" = PlaceHolder[target=convolution_2]
#   %avg_pool2d : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0" = PlaceHolder[target=avg_pool2d]
#   %primals_17 : Tensor "f32[80][1]npu:0" = PlaceHolder[target=primals_17]
#   %primals_18 : Tensor "f32[80][1]npu:0" = PlaceHolder[target=primals_18]
#   %primals_19 : Tensor "f32[80][1]npu:0" = PlaceHolder[target=primals_19]
#   %primals_20 : Tensor "f32[80][1]npu:0" = PlaceHolder[target=primals_20]
#   %avg_pool2d : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.avg_pool2d.default](args = (%convolution_2, [2, 2], [2, 2]), kwargs = {})
#   %add_6 : Tensor "f32[80][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_18, 1e-05), kwargs = {})
#   %sqrt_3 : Tensor "f32[80][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_6,), kwargs = {})
#   %reciprocal_3 : Tensor "f32[80][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt_3,), kwargs = {})
#   %unsqueeze_24 : Tensor "f32[80, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_17, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f32[80, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_24, -1), kwargs = {})
#   %unsqueeze_26 : Tensor "f32[80, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal_3, -1), kwargs = {})
#   %unsqueeze_27 : Tensor "f32[80, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_26, -1), kwargs = {})
#   %sub_3 : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%avg_pool2d, %unsqueeze_25), kwargs = {})
#   %mul_10 : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %unsqueeze_27), kwargs = {})
#   %unsqueeze_28 : Tensor "f32[80, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_19, -1), kwargs = {})
#   %unsqueeze_29 : Tensor "f32[80, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_28, -1), kwargs = {})
#   %mul_11 : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %unsqueeze_29), kwargs = {})
#   %unsqueeze_30 : Tensor "f32[80, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_20, -1), kwargs = {})
#   %unsqueeze_31 : Tensor "f32[80, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_30, -1), kwargs = {})
#   %add_7 : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %unsqueeze_31), kwargs = {})
#   %relu_3 : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_7,), kwargs = {})
#   %cat_1 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_4, %avg_pool2d], 1), kwargs = {})
#   return %avg_pool2d,%relu_3,%buf20
# SchedulerNodes: [SchedulerNode(name='op12'), SchedulerNode(name='op13'), SchedulerNode(name='op20')]

triton_poi_fused__native_batch_norm_legit_no_tr_4 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_tr_4', '''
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
    size_hints={'t0': 128, 'z1': 80, 'y2': 8, 'x3': 8}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 't0_numel': 'i32', 'z1_numel': 'i32', 'y2_numel': 'i32', 'x3_numel': 'i32', 'T0BLOCK': 'i32', 'Y2BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_tr_4', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 2], 'tiling_axis': [0, 1, 2, 3], 'no_loop_axis': [1, 3], 'axis_names': ['t0', 'z1', 'y2', 'x3'], 'axis_static_values': (('t0', 128), ('z1', 80), ('y2', 8), ('x3', 8)), 'low_dims': {1, 3}, 'num_load': 8, 'num_store': 3, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('T0BLOCK', 'Y2BLOCK'), 'runtime_grid_axes': (('T0BLOCK', 0), ('Y2BLOCK', 2)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_tr_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, t0_numel, z1_numel, y2_numel, x3_numel, T0BLOCK, Y2BLOCK, T0BLOCK_SUB : tl.constexpr, Y2BLOCK_SUB : tl.constexpr):
    tnumel = t0_numel
    znumel = z1_numel
    Z1BLOCK_SUB: tl.constexpr = 80
    ynumel = y2_numel
    xnumel = x3_numel
    X3BLOCK_SUB: tl.constexpr = 8
    t0_offset = tl.program_id(0) * T0BLOCK
    base_t0= tl.arange(0, T0BLOCK_SUB)
    loops_t0 = (T0BLOCK + T0BLOCK_SUB - 1) // T0BLOCK_SUB
    base_z1= tl.arange(0, Z1BLOCK_SUB)
    y2_offset = tl.program_id(1) * Y2BLOCK
    base_y2= tl.arange(0, Y2BLOCK_SUB)
    loops_y2 = (Y2BLOCK + Y2BLOCK_SUB - 1) // Y2BLOCK_SUB
    base_x3= tl.arange(0, X3BLOCK_SUB)
    for loop_t0 in range(loops_t0):
        toffset = t0_offset + loop_t0 * T0BLOCK_SUB
        t0_index_1d = toffset + base_t0
        t0 = t0_index_1d[:, None, None, None]
        tindex = t0
        t0_mask_1d = t0_index_1d < min(T0BLOCK+t0_offset, t0_numel)
        t0_mask = t0_mask_1d[:, None, None, None]
        for loop_y2 in range(loops_y2):
            yoffset = y2_offset + loop_y2 * Y2BLOCK_SUB
            y2_index_1d = yoffset + base_y2
            y2 = y2_index_1d[None, None, :, None]
            yindex = y2
            y2_mask_1d = y2_index_1d < min(Y2BLOCK+y2_offset, y2_numel)
            y2_mask = y2_mask_1d[None, None, :, None]
            zoffset = 0
            z1_index_1d = zoffset + base_z1
            z1 = z1_index_1d[None, :, None, None]
            zindex = z1
            xoffset = 0
            x3_index_1d = xoffset + base_x3
            x3 = x3_index_1d[None, None, None, :]
            xindex = x3
            tmp0 = tl.load(in_ptr0 + (2*x3 + 32*y2 + 256*z1 + 20480*t0), t0_mask & y2_mask, eviction_policy='evict_last')
            tmp1 = tl.load(in_ptr0 + (1 + 2*x3 + 32*y2 + 256*z1 + 20480*t0), t0_mask & y2_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr0 + (16 + 2*x3 + 32*y2 + 256*z1 + 20480*t0), t0_mask & y2_mask, eviction_policy='evict_last')
            tmp5 = tl.load(in_ptr0 + (17 + 2*x3 + 32*y2 + 256*z1 + 20480*t0), t0_mask & y2_mask, eviction_policy='evict_last')
            tmp9 = tl.load(in_ptr1 + (z1), None, eviction_policy='evict_last')
            tmp11 = tl.load(in_ptr2 + (z1), None, eviction_policy='evict_last')
            tmp18 = tl.load(in_ptr3 + (z1), None, eviction_policy='evict_last')
            tmp20 = tl.load(in_ptr4 + (z1), None, eviction_policy='evict_last')
            tmp2 = tmp0 + tmp1
            tmp4 = tmp2 + tmp3
            tmp6 = tmp4 + tmp5
            tmp7 = tl.full([1, 1, 1, 1], 4.0, tl.float32)
            tmp8 = (tmp6 / tmp7)
            tmp10 = tmp8 - tmp9
            tmp12 = tl.full([1, 1, 1, 1], 1e-05, tl.float32)
            tmp13 = tmp11 + tmp12
            tmp14 = tl.sqrt_rn(tmp13)
            tmp15 = tl.full([1, 1, 1, 1], 1.0, tl.float32)
            tmp16 = (tmp15 / tmp14)
            tmp17 = tmp10 * tmp16
            tmp19 = tmp17 * tmp18
            tmp21 = tmp19 + tmp20
            tmp22 = tl.full([1, 1, 1, 1], 0, tl.int32)
            tmp23 = triton_helpers.maximum(tmp22, tmp21)
            tl.store(out_ptr0 + (x3 + 8*y2 + 64*z1 + 5120*t0), tmp8, t0_mask & y2_mask)
            tl.store(out_ptr1 + (x3 + 8*y2 + 64*z1 + 5120*t0), tmp23, t0_mask & y2_mask)
            tl.store(out_ptr2 + (x3 + 8*y2 + 64*z1 + 6144*t0), tmp8, t0_mask & y2_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/3h/c3hot25n4wdfl6kncw3u5xqlditwdj2xhswipghkz4vpu5braosw.py
# Topologically Sorted Source Nodes: [input_15, input_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_15 => add_8, add_9, mul_13, mul_14, reciprocal_4, sqrt_4, sub_4, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39
#   input_16 => relu_4
# Graph fragment:
#   %convolution_3 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0" = PlaceHolder[target=convolution_3]
#   %primals_22 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_22]
#   %primals_23 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_23]
#   %primals_24 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_24]
#   %primals_25 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_25]
#   %add_8 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_23, 1e-05), kwargs = {})
#   %sqrt_4 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_8,), kwargs = {})
#   %reciprocal_4 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt_4,), kwargs = {})
#   %unsqueeze_32 : Tensor "f32[32, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_22, -1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[32, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, -1), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[32, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal_4, -1), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[32, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, -1), kwargs = {})
#   %sub_4 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_3, %unsqueeze_33), kwargs = {})
#   %mul_13 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %unsqueeze_35), kwargs = {})
#   %unsqueeze_36 : Tensor "f32[32, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_24, -1), kwargs = {})
#   %unsqueeze_37 : Tensor "f32[32, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, -1), kwargs = {})
#   %mul_14 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_13, %unsqueeze_37), kwargs = {})
#   %unsqueeze_38 : Tensor "f32[32, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_25, -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f32[32, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, -1), kwargs = {})
#   %add_9 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_14, %unsqueeze_39), kwargs = {})
#   %relu_4 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_9,), kwargs = {})
#   return %relu_4
# SchedulerNodes: [SchedulerNode(name='op16')]

triton_poi_fused__native_batch_norm_legit_no_tr_5 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_tr_5', '''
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
    size_hints={'z0': 128, 'y1': 32, 'x2': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_tr_5', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 32), ('x2', 64)), 'low_dims': {2}, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_tr_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
    znumel = z0_numel
    ynumel = y1_numel
    xnumel = x2_numel
    X2BLOCK_SUB: tl.constexpr = 64
    z0_offset = tl.program_id(0) * Z0BLOCK
    base_z0= tl.arange(0, Z0BLOCK_SUB)
    loops_z0 = (Z0BLOCK + Z0BLOCK_SUB - 1) // Z0BLOCK_SUB
    y1_offset = tl.program_id(1) * Y1BLOCK
    base_y1= tl.arange(0, Y1BLOCK_SUB)
    loops_y1 = (Y1BLOCK + Y1BLOCK_SUB - 1) // Y1BLOCK_SUB
    base_x2= tl.arange(0, X2BLOCK_SUB)
    for loop_z0 in range(loops_z0):
        zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB
        z0_index_1d = zoffset + base_z0
        z0 = z0_index_1d[:, None, None]
        zindex = z0
        z0_mask_1d = z0_index_1d < min(Z0BLOCK+z0_offset, z0_numel)
        z0_mask = z0_mask_1d[:, None, None]
        for loop_y1 in range(loops_y1):
            yoffset = y1_offset + loop_y1 * Y1BLOCK_SUB
            y1_index_1d = yoffset + base_y1
            y1 = y1_index_1d[None, :, None]
            yindex = y1
            y1_mask_1d = y1_index_1d < min(Y1BLOCK+y1_offset, y1_numel)
            y1_mask = y1_mask_1d[None, :, None]
            xoffset = 0
            x2_index_1d = xoffset + base_x2
            x2 = x2_index_1d[None, None, :]
            xindex = x2
            tmp0 = tl.load(in_ptr0 + (x2 + 64*y1 + 2048*z0), y1_mask & z0_mask)
            tmp1 = tl.load(in_ptr1 + (y1), y1_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp10 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp12 = tl.load(in_ptr4 + (y1), y1_mask, eviction_policy='evict_last')
            tmp2 = tmp0 - tmp1
            tmp4 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp5 = tmp3 + tmp4
            tmp6 = tl.sqrt_rn(tmp5)
            tmp7 = tl.full([1, 1, 1], 1.0, tl.float32)
            tmp8 = (tmp7 / tmp6)
            tmp9 = tmp2 * tmp8
            tmp11 = tmp9 * tmp10
            tmp13 = tmp11 + tmp12
            tmp14 = tl.full([1, 1, 1], 0, tl.int32)
            tmp15 = triton_helpers.maximum(tmp14, tmp13)
            tl.store(out_ptr0 + (x2 + 64*y1 + 2048*z0), tmp15, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/fa/cfauqjoyou64ar7iwfafk3np5chtldhuev3z2un3bb6fp4rgq3xz.py
# Topologically Sorted Source Nodes: [input_18], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   input_18 => cat_1
# Graph fragment:
#   %convolution_4 : Tensor "f32[128, 16, 8, 8][1024, 64, 8, 1]npu:0" = PlaceHolder[target=convolution_4]
#   %cat_1 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_4, %avg_pool2d], 1), kwargs = {})
#   return %buf19
# SchedulerNodes: [SchedulerNode(name='op19')]

triton_poi_fused_cat_6 = async_compile.triton('triton_poi_fused_cat_6', '''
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
    size_hints={'y0': 128, 'x1': 1024}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'y0_numel': 'i32', 'x1_numel': 'i32', 'Y0BLOCK': 'i32', 'X1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_6', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['y0', 'x1'], 'axis_static_values': (('y0', 128), ('x1', 1024)), 'low_dims': {1}, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Y0BLOCK', 'X1BLOCK'), 'runtime_grid_axes': (('Y0BLOCK', 0), ('X1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_6(in_ptr0, out_ptr0, y0_numel, x1_numel, Y0BLOCK, X1BLOCK, Y0BLOCK_SUB : tl.constexpr, X1BLOCK_SUB : tl.constexpr):
    ynumel = y0_numel
    xnumel = x1_numel
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    x1_offset = tl.program_id(1) * X1BLOCK
    base_x1= tl.arange(0, X1BLOCK_SUB)
    loops_x1 = (X1BLOCK + X1BLOCK_SUB - 1) // X1BLOCK_SUB
    for loop_y0 in range(loops_y0):
        yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB
        y0_index_1d = yoffset + base_y0
        y0 = y0_index_1d[:, None]
        yindex = y0
        y0_mask_1d = y0_index_1d < min(Y0BLOCK+y0_offset, y0_numel)
        y0_mask = y0_mask_1d[:, None]
        for loop_x1 in range(loops_x1):
            xoffset = x1_offset + loop_x1 * X1BLOCK_SUB
            x1_index_1d = xoffset + base_x1
            x1 = x1_index_1d[None, :]
            xindex = x1
            x1_mask_1d = x1_index_1d < min(X1BLOCK+x1_offset, x1_numel)
            x1_mask = x1_mask_1d[None, :]
            tmp0 = tl.load(in_ptr0 + (x1 + 1024*y0), x1_mask & y0_mask)
            tl.store(out_ptr0 + (x1 + 6144*y0), tmp0, x1_mask & y0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/lq/clqu3aeyltnz7lmzm43p2q6ju3vpgymfm7iy67khbcfe6rlaona3.py
# Topologically Sorted Source Nodes: [input_19, input_20, input_25], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   input_19 => add_10, add_11, mul_16, mul_17, reciprocal_5, sqrt_5, sub_5, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47
#   input_20 => relu_5
#   input_25 => cat_2
# Graph fragment:
#   %cat_1 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0" = PlaceHolder[target=cat_1]
#   %primals_27 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_27]
#   %primals_28 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_28]
#   %primals_29 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_29]
#   %primals_30 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_30]
#   %add_10 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_28, 1e-05), kwargs = {})
#   %sqrt_5 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_10,), kwargs = {})
#   %reciprocal_5 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt_5,), kwargs = {})
#   %unsqueeze_40 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_27, -1), kwargs = {})
#   %unsqueeze_41 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, -1), kwargs = {})
#   %unsqueeze_42 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal_5, -1), kwargs = {})
#   %unsqueeze_43 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_42, -1), kwargs = {})
#   %sub_5 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_1, %unsqueeze_41), kwargs = {})
#   %mul_16 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %unsqueeze_43), kwargs = {})
#   %unsqueeze_44 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_29, -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_44, -1), kwargs = {})
#   %mul_17 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %unsqueeze_45), kwargs = {})
#   %unsqueeze_46 : Tensor "f32[96, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_30, -1), kwargs = {})
#   %unsqueeze_47 : Tensor "f32[96, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_46, -1), kwargs = {})
#   %add_11 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %unsqueeze_47), kwargs = {})
#   %relu_5 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_11,), kwargs = {})
#   %cat_2 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_6, %cat_1], 1), kwargs = {})
#   return %relu_5,%buf29
# SchedulerNodes: [SchedulerNode(name='op22'), SchedulerNode(name='op29')]

triton_poi_fused__native_batch_norm_legit_no_tr_7 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_tr_7', '''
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
    size_hints={'z0': 128, 'y1': 96, 'x2': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_tr_7', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 96), ('x2', 64)), 'low_dims': {2}, 'num_load': 5, 'num_store': 2, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_tr_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
    znumel = z0_numel
    ynumel = y1_numel
    xnumel = x2_numel
    X2BLOCK_SUB: tl.constexpr = 64
    z0_offset = tl.program_id(0) * Z0BLOCK
    base_z0= tl.arange(0, Z0BLOCK_SUB)
    loops_z0 = (Z0BLOCK + Z0BLOCK_SUB - 1) // Z0BLOCK_SUB
    y1_offset = tl.program_id(1) * Y1BLOCK
    base_y1= tl.arange(0, Y1BLOCK_SUB)
    loops_y1 = (Y1BLOCK + Y1BLOCK_SUB - 1) // Y1BLOCK_SUB
    base_x2= tl.arange(0, X2BLOCK_SUB)
    for loop_z0 in range(loops_z0):
        zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB
        z0_index_1d = zoffset + base_z0
        z0 = z0_index_1d[:, None, None]
        zindex = z0
        z0_mask_1d = z0_index_1d < min(Z0BLOCK+z0_offset, z0_numel)
        z0_mask = z0_mask_1d[:, None, None]
        for loop_y1 in range(loops_y1):
            yoffset = y1_offset + loop_y1 * Y1BLOCK_SUB
            y1_index_1d = yoffset + base_y1
            y1 = y1_index_1d[None, :, None]
            yindex = y1
            y1_mask_1d = y1_index_1d < min(Y1BLOCK+y1_offset, y1_numel)
            y1_mask = y1_mask_1d[None, :, None]
            xoffset = 0
            x2_index_1d = xoffset + base_x2
            x2 = x2_index_1d[None, None, :]
            xindex = x2
            tmp0 = tl.load(in_ptr0 + (x2 + 64*y1 + 6144*z0), y1_mask & z0_mask)
            tmp1 = tl.load(in_ptr1 + (y1), y1_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp10 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp12 = tl.load(in_ptr4 + (y1), y1_mask, eviction_policy='evict_last')
            tmp2 = tmp0 - tmp1
            tmp4 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp5 = tmp3 + tmp4
            tmp6 = tl.sqrt_rn(tmp5)
            tmp7 = tl.full([1, 1, 1], 1.0, tl.float32)
            tmp8 = (tmp7 / tmp6)
            tmp9 = tmp2 * tmp8
            tmp11 = tmp9 * tmp10
            tmp13 = tmp11 + tmp12
            tmp14 = tl.full([1, 1, 1], 0, tl.int32)
            tmp15 = triton_helpers.maximum(tmp14, tmp13)
            tl.store(out_ptr0 + (x2 + 64*y1 + 6144*z0), tmp15, y1_mask & z0_mask)
            tl.store(out_ptr1 + (x2 + 64*y1 + 7168*z0), tmp0, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/ve/cvek7upy5x572e2auqr5z6vaowb6662nogqq57o3gkz7uizf6qwx.py
# Topologically Sorted Source Nodes: [input_25], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   input_25 => cat_2
# Graph fragment:
#   %convolution_6 : Tensor "f32[128, 16, 8, 8][1024, 64, 8, 1]npu:0" = PlaceHolder[target=convolution_6]
#   %cat_2 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_6, %cat_1], 1), kwargs = {})
#   return %buf28
# SchedulerNodes: [SchedulerNode(name='op28')]

triton_poi_fused_cat_8 = async_compile.triton('triton_poi_fused_cat_8', '''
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
    size_hints={'y0': 128, 'x1': 1024}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'y0_numel': 'i32', 'x1_numel': 'i32', 'Y0BLOCK': 'i32', 'X1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_8', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['y0', 'x1'], 'axis_static_values': (('y0', 128), ('x1', 1024)), 'low_dims': {1}, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Y0BLOCK', 'X1BLOCK'), 'runtime_grid_axes': (('Y0BLOCK', 0), ('X1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_8(in_ptr0, out_ptr0, y0_numel, x1_numel, Y0BLOCK, X1BLOCK, Y0BLOCK_SUB : tl.constexpr, X1BLOCK_SUB : tl.constexpr):
    ynumel = y0_numel
    xnumel = x1_numel
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    x1_offset = tl.program_id(1) * X1BLOCK
    base_x1= tl.arange(0, X1BLOCK_SUB)
    loops_x1 = (X1BLOCK + X1BLOCK_SUB - 1) // X1BLOCK_SUB
    for loop_y0 in range(loops_y0):
        yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB
        y0_index_1d = yoffset + base_y0
        y0 = y0_index_1d[:, None]
        yindex = y0
        y0_mask_1d = y0_index_1d < min(Y0BLOCK+y0_offset, y0_numel)
        y0_mask = y0_mask_1d[:, None]
        for loop_x1 in range(loops_x1):
            xoffset = x1_offset + loop_x1 * X1BLOCK_SUB
            x1_index_1d = xoffset + base_x1
            x1 = x1_index_1d[None, :]
            xindex = x1
            x1_mask_1d = x1_index_1d < min(X1BLOCK+x1_offset, x1_numel)
            x1_mask = x1_mask_1d[None, :]
            tmp0 = tl.load(in_ptr0 + (x1 + 1024*y0), x1_mask & y0_mask)
            tl.store(out_ptr0 + (x1 + 7168*y0), tmp0, x1_mask & y0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/l4/cl4dvc4xsqe6mvb3posy7xyausqorf3rztagfiszrlw4sikvkmvn.py
# Topologically Sorted Source Nodes: [input_26, input_27, input_32], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   input_26 => add_14, add_15, mul_22, mul_23, reciprocal_7, sqrt_7, sub_7, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62, unsqueeze_63
#   input_27 => relu_7
#   input_32 => cat_3
# Graph fragment:
#   %cat_2 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0" = PlaceHolder[target=cat_2]
#   %primals_37 : Tensor "f32[112][1]npu:0" = PlaceHolder[target=primals_37]
#   %primals_38 : Tensor "f32[112][1]npu:0" = PlaceHolder[target=primals_38]
#   %primals_39 : Tensor "f32[112][1]npu:0" = PlaceHolder[target=primals_39]
#   %primals_40 : Tensor "f32[112][1]npu:0" = PlaceHolder[target=primals_40]
#   %add_14 : Tensor "f32[112][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_38, 1e-05), kwargs = {})
#   %sqrt_7 : Tensor "f32[112][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_14,), kwargs = {})
#   %reciprocal_7 : Tensor "f32[112][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt_7,), kwargs = {})
#   %unsqueeze_56 : Tensor "f32[112, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_37, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[112, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[112, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal_7, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[112, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %sub_7 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_2, %unsqueeze_57), kwargs = {})
#   %mul_22 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[112, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_39, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[112, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %mul_23 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %unsqueeze_61), kwargs = {})
#   %unsqueeze_62 : Tensor "f32[112, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_40, -1), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[112, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, -1), kwargs = {})
#   %add_15 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %unsqueeze_63), kwargs = {})
#   %relu_7 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_15,), kwargs = {})
#   %cat_3 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_8, %cat_2], 1), kwargs = {})
#   return %relu_7,%buf38
# SchedulerNodes: [SchedulerNode(name='op31'), SchedulerNode(name='op38')]

triton_poi_fused__native_batch_norm_legit_no_tr_9 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_tr_9', '''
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
    size_hints={'z0': 128, 'y1': 112, 'x2': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_tr_9', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 112), ('x2', 64)), 'low_dims': {2}, 'num_load': 5, 'num_store': 2, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_tr_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
    znumel = z0_numel
    ynumel = y1_numel
    xnumel = x2_numel
    X2BLOCK_SUB: tl.constexpr = 64
    z0_offset = tl.program_id(0) * Z0BLOCK
    base_z0= tl.arange(0, Z0BLOCK_SUB)
    loops_z0 = (Z0BLOCK + Z0BLOCK_SUB - 1) // Z0BLOCK_SUB
    y1_offset = tl.program_id(1) * Y1BLOCK
    base_y1= tl.arange(0, Y1BLOCK_SUB)
    loops_y1 = (Y1BLOCK + Y1BLOCK_SUB - 1) // Y1BLOCK_SUB
    base_x2= tl.arange(0, X2BLOCK_SUB)
    for loop_z0 in range(loops_z0):
        zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB
        z0_index_1d = zoffset + base_z0
        z0 = z0_index_1d[:, None, None]
        zindex = z0
        z0_mask_1d = z0_index_1d < min(Z0BLOCK+z0_offset, z0_numel)
        z0_mask = z0_mask_1d[:, None, None]
        for loop_y1 in range(loops_y1):
            yoffset = y1_offset + loop_y1 * Y1BLOCK_SUB
            y1_index_1d = yoffset + base_y1
            y1 = y1_index_1d[None, :, None]
            yindex = y1
            y1_mask_1d = y1_index_1d < min(Y1BLOCK+y1_offset, y1_numel)
            y1_mask = y1_mask_1d[None, :, None]
            xoffset = 0
            x2_index_1d = xoffset + base_x2
            x2 = x2_index_1d[None, None, :]
            xindex = x2
            tmp0 = tl.load(in_ptr0 + (x2 + 64*y1 + 7168*z0), y1_mask & z0_mask)
            tmp1 = tl.load(in_ptr1 + (y1), y1_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp10 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp12 = tl.load(in_ptr4 + (y1), y1_mask, eviction_policy='evict_last')
            tmp2 = tmp0 - tmp1
            tmp4 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp5 = tmp3 + tmp4
            tmp6 = tl.sqrt_rn(tmp5)
            tmp7 = tl.full([1, 1, 1], 1.0, tl.float32)
            tmp8 = (tmp7 / tmp6)
            tmp9 = tmp2 * tmp8
            tmp11 = tmp9 * tmp10
            tmp13 = tmp11 + tmp12
            tmp14 = tl.full([1, 1, 1], 0, tl.int32)
            tmp15 = triton_helpers.maximum(tmp14, tmp13)
            tl.store(out_ptr0 + (x2 + 64*y1 + 7168*z0), tmp15, y1_mask & z0_mask)
            tl.store(out_ptr1 + (x2 + 64*y1 + 8192*z0), tmp0, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/sj/csjnr3ybukqfktvb4r3skvl2mdchsff46a7nh6wqr5asmblposlk.py
# Topologically Sorted Source Nodes: [input_32], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   input_32 => cat_3
# Graph fragment:
#   %convolution_8 : Tensor "f32[128, 16, 8, 8][1024, 64, 8, 1]npu:0" = PlaceHolder[target=convolution_8]
#   %cat_3 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_8, %cat_2], 1), kwargs = {})
#   return %buf37
# SchedulerNodes: [SchedulerNode(name='op37')]

triton_poi_fused_cat_10 = async_compile.triton('triton_poi_fused_cat_10', '''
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
    size_hints={'y0': 128, 'x1': 1024}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'y0_numel': 'i32', 'x1_numel': 'i32', 'Y0BLOCK': 'i32', 'X1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_10', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['y0', 'x1'], 'axis_static_values': (('y0', 128), ('x1', 1024)), 'low_dims': {1}, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Y0BLOCK', 'X1BLOCK'), 'runtime_grid_axes': (('Y0BLOCK', 0), ('X1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_10(in_ptr0, out_ptr0, y0_numel, x1_numel, Y0BLOCK, X1BLOCK, Y0BLOCK_SUB : tl.constexpr, X1BLOCK_SUB : tl.constexpr):
    ynumel = y0_numel
    xnumel = x1_numel
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    x1_offset = tl.program_id(1) * X1BLOCK
    base_x1= tl.arange(0, X1BLOCK_SUB)
    loops_x1 = (X1BLOCK + X1BLOCK_SUB - 1) // X1BLOCK_SUB
    for loop_y0 in range(loops_y0):
        yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB
        y0_index_1d = yoffset + base_y0
        y0 = y0_index_1d[:, None]
        yindex = y0
        y0_mask_1d = y0_index_1d < min(Y0BLOCK+y0_offset, y0_numel)
        y0_mask = y0_mask_1d[:, None]
        for loop_x1 in range(loops_x1):
            xoffset = x1_offset + loop_x1 * X1BLOCK_SUB
            x1_index_1d = xoffset + base_x1
            x1 = x1_index_1d[None, :]
            xindex = x1
            x1_mask_1d = x1_index_1d < min(X1BLOCK+x1_offset, x1_numel)
            x1_mask = x1_mask_1d[None, :]
            tmp0 = tl.load(in_ptr0 + (x1 + 1024*y0), x1_mask & y0_mask)
            tl.store(out_ptr0 + (x1 + 8192*y0), tmp0, x1_mask & y0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/ci/cciiwtrves4phpzdnhixcoafseiirbxwqfr6ovpohv4kk4i7ui7w.py
# Topologically Sorted Source Nodes: [input_33, input_34, input_39], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   input_33 => add_18, add_19, mul_28, mul_29, reciprocal_9, sqrt_9, sub_9, unsqueeze_72, unsqueeze_73, unsqueeze_74, unsqueeze_75, unsqueeze_76, unsqueeze_77, unsqueeze_78, unsqueeze_79
#   input_34 => relu_9
#   input_39 => cat_4
# Graph fragment:
#   %cat_3 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0" = PlaceHolder[target=cat_3]
#   %primals_47 : Tensor "f32[128][1]npu:0" = PlaceHolder[target=primals_47]
#   %primals_48 : Tensor "f32[128][1]npu:0" = PlaceHolder[target=primals_48]
#   %primals_49 : Tensor "f32[128][1]npu:0" = PlaceHolder[target=primals_49]
#   %primals_50 : Tensor "f32[128][1]npu:0" = PlaceHolder[target=primals_50]
#   %add_18 : Tensor "f32[128][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_48, 1e-05), kwargs = {})
#   %sqrt_9 : Tensor "f32[128][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_18,), kwargs = {})
#   %reciprocal_9 : Tensor "f32[128][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt_9,), kwargs = {})
#   %unsqueeze_72 : Tensor "f32[128, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_47, -1), kwargs = {})
#   %unsqueeze_73 : Tensor "f32[128, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_72, -1), kwargs = {})
#   %unsqueeze_74 : Tensor "f32[128, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal_9, -1), kwargs = {})
#   %unsqueeze_75 : Tensor "f32[128, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_74, -1), kwargs = {})
#   %sub_9 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_3, %unsqueeze_73), kwargs = {})
#   %mul_28 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %unsqueeze_75), kwargs = {})
#   %unsqueeze_76 : Tensor "f32[128, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_49, -1), kwargs = {})
#   %unsqueeze_77 : Tensor "f32[128, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_76, -1), kwargs = {})
#   %mul_29 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_28, %unsqueeze_77), kwargs = {})
#   %unsqueeze_78 : Tensor "f32[128, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_50, -1), kwargs = {})
#   %unsqueeze_79 : Tensor "f32[128, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_78, -1), kwargs = {})
#   %add_19 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_79), kwargs = {})
#   %relu_9 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_19,), kwargs = {})
#   %cat_4 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_10, %cat_3], 1), kwargs = {})
#   return %relu_9,%buf47
# SchedulerNodes: [SchedulerNode(name='op40'), SchedulerNode(name='op47')]

triton_poi_fused__native_batch_norm_legit_no_t_11 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_t_11', '''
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
    size_hints={'z0': 128, 'y1': 128, 'x2': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_t_11', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 128), ('x2', 64)), 'low_dims': {2}, 'num_load': 5, 'num_store': 2, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_t_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
    znumel = z0_numel
    ynumel = y1_numel
    xnumel = x2_numel
    X2BLOCK_SUB: tl.constexpr = 64
    z0_offset = tl.program_id(0) * Z0BLOCK
    base_z0= tl.arange(0, Z0BLOCK_SUB)
    loops_z0 = (Z0BLOCK + Z0BLOCK_SUB - 1) // Z0BLOCK_SUB
    y1_offset = tl.program_id(1) * Y1BLOCK
    base_y1= tl.arange(0, Y1BLOCK_SUB)
    loops_y1 = (Y1BLOCK + Y1BLOCK_SUB - 1) // Y1BLOCK_SUB
    base_x2= tl.arange(0, X2BLOCK_SUB)
    for loop_z0 in range(loops_z0):
        zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB
        z0_index_1d = zoffset + base_z0
        z0 = z0_index_1d[:, None, None]
        zindex = z0
        z0_mask_1d = z0_index_1d < min(Z0BLOCK+z0_offset, z0_numel)
        z0_mask = z0_mask_1d[:, None, None]
        for loop_y1 in range(loops_y1):
            yoffset = y1_offset + loop_y1 * Y1BLOCK_SUB
            y1_index_1d = yoffset + base_y1
            y1 = y1_index_1d[None, :, None]
            yindex = y1
            y1_mask_1d = y1_index_1d < min(Y1BLOCK+y1_offset, y1_numel)
            y1_mask = y1_mask_1d[None, :, None]
            xoffset = 0
            x2_index_1d = xoffset + base_x2
            x2 = x2_index_1d[None, None, :]
            xindex = x2
            tmp0 = tl.load(in_ptr0 + (x2 + 64*y1 + 8192*z0), y1_mask & z0_mask)
            tmp1 = tl.load(in_ptr1 + (y1), y1_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp10 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp12 = tl.load(in_ptr4 + (y1), y1_mask, eviction_policy='evict_last')
            tmp2 = tmp0 - tmp1
            tmp4 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp5 = tmp3 + tmp4
            tmp6 = tl.sqrt_rn(tmp5)
            tmp7 = tl.full([1, 1, 1], 1.0, tl.float32)
            tmp8 = (tmp7 / tmp6)
            tmp9 = tmp2 * tmp8
            tmp11 = tmp9 * tmp10
            tmp13 = tmp11 + tmp12
            tmp14 = tl.full([1, 1, 1], 0, tl.int32)
            tmp15 = triton_helpers.maximum(tmp14, tmp13)
            tl.store(out_ptr0 + (x2 + 64*y1 + 8192*z0), tmp15, y1_mask & z0_mask)
            tl.store(out_ptr1 + (x2 + 64*y1 + 9216*z0), tmp0, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/uw/cuw3bmx62gdqy7phhgrvtpieqac53vnkgurugelepzokx52ihgee.py
# Topologically Sorted Source Nodes: [input_39], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   input_39 => cat_4
# Graph fragment:
#   %convolution_10 : Tensor "f32[128, 16, 8, 8][1024, 64, 8, 1]npu:0" = PlaceHolder[target=convolution_10]
#   %cat_4 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_10, %cat_3], 1), kwargs = {})
#   return %buf46
# SchedulerNodes: [SchedulerNode(name='op46')]

triton_poi_fused_cat_12 = async_compile.triton('triton_poi_fused_cat_12', '''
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
    size_hints={'y0': 128, 'x1': 1024}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'y0_numel': 'i32', 'x1_numel': 'i32', 'Y0BLOCK': 'i32', 'X1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_12', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['y0', 'x1'], 'axis_static_values': (('y0', 128), ('x1', 1024)), 'low_dims': {1}, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Y0BLOCK', 'X1BLOCK'), 'runtime_grid_axes': (('Y0BLOCK', 0), ('X1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_12(in_ptr0, out_ptr0, y0_numel, x1_numel, Y0BLOCK, X1BLOCK, Y0BLOCK_SUB : tl.constexpr, X1BLOCK_SUB : tl.constexpr):
    ynumel = y0_numel
    xnumel = x1_numel
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    x1_offset = tl.program_id(1) * X1BLOCK
    base_x1= tl.arange(0, X1BLOCK_SUB)
    loops_x1 = (X1BLOCK + X1BLOCK_SUB - 1) // X1BLOCK_SUB
    for loop_y0 in range(loops_y0):
        yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB
        y0_index_1d = yoffset + base_y0
        y0 = y0_index_1d[:, None]
        yindex = y0
        y0_mask_1d = y0_index_1d < min(Y0BLOCK+y0_offset, y0_numel)
        y0_mask = y0_mask_1d[:, None]
        for loop_x1 in range(loops_x1):
            xoffset = x1_offset + loop_x1 * X1BLOCK_SUB
            x1_index_1d = xoffset + base_x1
            x1 = x1_index_1d[None, :]
            xindex = x1
            x1_mask_1d = x1_index_1d < min(X1BLOCK+x1_offset, x1_numel)
            x1_mask = x1_mask_1d[None, :]
            tmp0 = tl.load(in_ptr0 + (x1 + 1024*y0), x1_mask & y0_mask)
            tl.store(out_ptr0 + (x1 + 9216*y0), tmp0, x1_mask & y0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/tb/ctb6lrb7noesravktyjftkb6fwoempbvf6uf5pbmrwfvzmihjhht.py
# Topologically Sorted Source Nodes: [input_40, input_41, input_46], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   input_40 => add_22, add_23, mul_34, mul_35, reciprocal_11, sqrt_11, sub_11, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95
#   input_41 => relu_11
#   input_46 => cat_5
# Graph fragment:
#   %cat_4 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0" = PlaceHolder[target=cat_4]
#   %primals_57 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_57]
#   %primals_58 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_58]
#   %primals_59 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_59]
#   %primals_60 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_60]
#   %add_22 : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_58, 1e-05), kwargs = {})
#   %sqrt_11 : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_22,), kwargs = {})
#   %reciprocal_11 : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt_11,), kwargs = {})
#   %unsqueeze_88 : Tensor "f32[144, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_57, -1), kwargs = {})
#   %unsqueeze_89 : Tensor "f32[144, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[144, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal_11, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[144, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %sub_11 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_4, %unsqueeze_89), kwargs = {})
#   %mul_34 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[144, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_59, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[144, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %mul_35 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_34, %unsqueeze_93), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[144, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_60, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[144, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %add_23 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %unsqueeze_95), kwargs = {})
#   %relu_11 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_23,), kwargs = {})
#   %cat_5 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_12, %cat_4], 1), kwargs = {})
#   return %relu_11,%buf56
# SchedulerNodes: [SchedulerNode(name='op49'), SchedulerNode(name='op56')]

triton_poi_fused__native_batch_norm_legit_no_t_13 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_t_13', '''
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
    size_hints={'z0': 128, 'y1': 144, 'x2': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_t_13', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 144), ('x2', 64)), 'low_dims': {2}, 'num_load': 5, 'num_store': 2, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_t_13(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
    znumel = z0_numel
    ynumel = y1_numel
    xnumel = x2_numel
    X2BLOCK_SUB: tl.constexpr = 64
    z0_offset = tl.program_id(0) * Z0BLOCK
    base_z0= tl.arange(0, Z0BLOCK_SUB)
    loops_z0 = (Z0BLOCK + Z0BLOCK_SUB - 1) // Z0BLOCK_SUB
    y1_offset = tl.program_id(1) * Y1BLOCK
    base_y1= tl.arange(0, Y1BLOCK_SUB)
    loops_y1 = (Y1BLOCK + Y1BLOCK_SUB - 1) // Y1BLOCK_SUB
    base_x2= tl.arange(0, X2BLOCK_SUB)
    for loop_z0 in range(loops_z0):
        zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB
        z0_index_1d = zoffset + base_z0
        z0 = z0_index_1d[:, None, None]
        zindex = z0
        z0_mask_1d = z0_index_1d < min(Z0BLOCK+z0_offset, z0_numel)
        z0_mask = z0_mask_1d[:, None, None]
        for loop_y1 in range(loops_y1):
            yoffset = y1_offset + loop_y1 * Y1BLOCK_SUB
            y1_index_1d = yoffset + base_y1
            y1 = y1_index_1d[None, :, None]
            yindex = y1
            y1_mask_1d = y1_index_1d < min(Y1BLOCK+y1_offset, y1_numel)
            y1_mask = y1_mask_1d[None, :, None]
            xoffset = 0
            x2_index_1d = xoffset + base_x2
            x2 = x2_index_1d[None, None, :]
            xindex = x2
            tmp0 = tl.load(in_ptr0 + (x2 + 64*y1 + 9216*z0), y1_mask & z0_mask)
            tmp1 = tl.load(in_ptr1 + (y1), y1_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp10 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp12 = tl.load(in_ptr4 + (y1), y1_mask, eviction_policy='evict_last')
            tmp2 = tmp0 - tmp1
            tmp4 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp5 = tmp3 + tmp4
            tmp6 = tl.sqrt_rn(tmp5)
            tmp7 = tl.full([1, 1, 1], 1.0, tl.float32)
            tmp8 = (tmp7 / tmp6)
            tmp9 = tmp2 * tmp8
            tmp11 = tmp9 * tmp10
            tmp13 = tmp11 + tmp12
            tmp14 = tl.full([1, 1, 1], 0, tl.int32)
            tmp15 = triton_helpers.maximum(tmp14, tmp13)
            tl.store(out_ptr0 + (x2 + 64*y1 + 9216*z0), tmp15, y1_mask & z0_mask)
            tl.store(out_ptr1 + (x2 + 64*y1 + 10240*z0), tmp0, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/oh/cohbdwwxzco4vt4hhfkipjb43cigztw63ydyyyu75yf62v4ce3p5.py
# Topologically Sorted Source Nodes: [input_46], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   input_46 => cat_5
# Graph fragment:
#   %convolution_12 : Tensor "f32[128, 16, 8, 8][1024, 64, 8, 1]npu:0" = PlaceHolder[target=convolution_12]
#   %cat_5 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_12, %cat_4], 1), kwargs = {})
#   return %buf55
# SchedulerNodes: [SchedulerNode(name='op55')]

triton_poi_fused_cat_14 = async_compile.triton('triton_poi_fused_cat_14', '''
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
    size_hints={'y0': 128, 'x1': 1024}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'y0_numel': 'i32', 'x1_numel': 'i32', 'Y0BLOCK': 'i32', 'X1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_14', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['y0', 'x1'], 'axis_static_values': (('y0', 128), ('x1', 1024)), 'low_dims': {1}, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Y0BLOCK', 'X1BLOCK'), 'runtime_grid_axes': (('Y0BLOCK', 0), ('X1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_14(in_ptr0, out_ptr0, y0_numel, x1_numel, Y0BLOCK, X1BLOCK, Y0BLOCK_SUB : tl.constexpr, X1BLOCK_SUB : tl.constexpr):
    ynumel = y0_numel
    xnumel = x1_numel
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    x1_offset = tl.program_id(1) * X1BLOCK
    base_x1= tl.arange(0, X1BLOCK_SUB)
    loops_x1 = (X1BLOCK + X1BLOCK_SUB - 1) // X1BLOCK_SUB
    for loop_y0 in range(loops_y0):
        yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB
        y0_index_1d = yoffset + base_y0
        y0 = y0_index_1d[:, None]
        yindex = y0
        y0_mask_1d = y0_index_1d < min(Y0BLOCK+y0_offset, y0_numel)
        y0_mask = y0_mask_1d[:, None]
        for loop_x1 in range(loops_x1):
            xoffset = x1_offset + loop_x1 * X1BLOCK_SUB
            x1_index_1d = xoffset + base_x1
            x1 = x1_index_1d[None, :]
            xindex = x1
            x1_mask_1d = x1_index_1d < min(X1BLOCK+x1_offset, x1_numel)
            x1_mask = x1_mask_1d[None, :]
            tmp0 = tl.load(in_ptr0 + (x1 + 1024*y0), x1_mask & y0_mask)
            tl.store(out_ptr0 + (x1 + 10240*y0), tmp0, x1_mask & y0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/is/cisstlwybqesoyayd75piajkbkmhb2px67u4m2wm7n4lquvi75i4.py
# Topologically Sorted Source Nodes: [input_47, input_48, input_53], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   input_47 => add_26, add_27, mul_40, mul_41, reciprocal_13, sqrt_13, sub_13, unsqueeze_104, unsqueeze_105, unsqueeze_106, unsqueeze_107, unsqueeze_108, unsqueeze_109, unsqueeze_110, unsqueeze_111
#   input_48 => relu_13
#   input_53 => cat_6
# Graph fragment:
#   %cat_5 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0" = PlaceHolder[target=cat_5]
#   %primals_67 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_67]
#   %primals_68 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_68]
#   %primals_69 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_69]
#   %primals_70 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_70]
#   %add_26 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_68, 1e-05), kwargs = {})
#   %sqrt_13 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_26,), kwargs = {})
#   %reciprocal_13 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt_13,), kwargs = {})
#   %unsqueeze_104 : Tensor "f32[160, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_67, -1), kwargs = {})
#   %unsqueeze_105 : Tensor "f32[160, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_104, -1), kwargs = {})
#   %unsqueeze_106 : Tensor "f32[160, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal_13, -1), kwargs = {})
#   %unsqueeze_107 : Tensor "f32[160, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_106, -1), kwargs = {})
#   %sub_13 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_5, %unsqueeze_105), kwargs = {})
#   %mul_40 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %unsqueeze_107), kwargs = {})
#   %unsqueeze_108 : Tensor "f32[160, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_69, -1), kwargs = {})
#   %unsqueeze_109 : Tensor "f32[160, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_108, -1), kwargs = {})
#   %mul_41 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_40, %unsqueeze_109), kwargs = {})
#   %unsqueeze_110 : Tensor "f32[160, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_70, -1), kwargs = {})
#   %unsqueeze_111 : Tensor "f32[160, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_110, -1), kwargs = {})
#   %add_27 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_41, %unsqueeze_111), kwargs = {})
#   %relu_13 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_27,), kwargs = {})
#   %cat_6 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_14, %cat_5], 1), kwargs = {})
#   return %relu_13,%buf65
# SchedulerNodes: [SchedulerNode(name='op58'), SchedulerNode(name='op65')]

triton_poi_fused__native_batch_norm_legit_no_t_15 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_t_15', '''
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
    size_hints={'z0': 128, 'y1': 160, 'x2': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_t_15', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 160), ('x2', 64)), 'low_dims': {2}, 'num_load': 5, 'num_store': 2, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_t_15(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
    znumel = z0_numel
    ynumel = y1_numel
    xnumel = x2_numel
    X2BLOCK_SUB: tl.constexpr = 64
    z0_offset = tl.program_id(0) * Z0BLOCK
    base_z0= tl.arange(0, Z0BLOCK_SUB)
    loops_z0 = (Z0BLOCK + Z0BLOCK_SUB - 1) // Z0BLOCK_SUB
    y1_offset = tl.program_id(1) * Y1BLOCK
    base_y1= tl.arange(0, Y1BLOCK_SUB)
    loops_y1 = (Y1BLOCK + Y1BLOCK_SUB - 1) // Y1BLOCK_SUB
    base_x2= tl.arange(0, X2BLOCK_SUB)
    for loop_z0 in range(loops_z0):
        zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB
        z0_index_1d = zoffset + base_z0
        z0 = z0_index_1d[:, None, None]
        zindex = z0
        z0_mask_1d = z0_index_1d < min(Z0BLOCK+z0_offset, z0_numel)
        z0_mask = z0_mask_1d[:, None, None]
        for loop_y1 in range(loops_y1):
            yoffset = y1_offset + loop_y1 * Y1BLOCK_SUB
            y1_index_1d = yoffset + base_y1
            y1 = y1_index_1d[None, :, None]
            yindex = y1
            y1_mask_1d = y1_index_1d < min(Y1BLOCK+y1_offset, y1_numel)
            y1_mask = y1_mask_1d[None, :, None]
            xoffset = 0
            x2_index_1d = xoffset + base_x2
            x2 = x2_index_1d[None, None, :]
            xindex = x2
            tmp0 = tl.load(in_ptr0 + (x2 + 64*y1 + 10240*z0), y1_mask & z0_mask)
            tmp1 = tl.load(in_ptr1 + (y1), y1_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp10 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp12 = tl.load(in_ptr4 + (y1), y1_mask, eviction_policy='evict_last')
            tmp2 = tmp0 - tmp1
            tmp4 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp5 = tmp3 + tmp4
            tmp6 = tl.sqrt_rn(tmp5)
            tmp7 = tl.full([1, 1, 1], 1.0, tl.float32)
            tmp8 = (tmp7 / tmp6)
            tmp9 = tmp2 * tmp8
            tmp11 = tmp9 * tmp10
            tmp13 = tmp11 + tmp12
            tmp14 = tl.full([1, 1, 1], 0, tl.int32)
            tmp15 = triton_helpers.maximum(tmp14, tmp13)
            tl.store(out_ptr0 + (x2 + 64*y1 + 10240*z0), tmp15, y1_mask & z0_mask)
            tl.store(out_ptr1 + (x2 + 64*y1 + 11264*z0), tmp0, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/sz/cszjyaoqksf7zpmnagvv4452ahspzwlpmbf6vek3jppc6s5r5bna.py
# Topologically Sorted Source Nodes: [input_53], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   input_53 => cat_6
# Graph fragment:
#   %convolution_14 : Tensor "f32[128, 16, 8, 8][1024, 64, 8, 1]npu:0" = PlaceHolder[target=convolution_14]
#   %cat_6 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_14, %cat_5], 1), kwargs = {})
#   return %buf64
# SchedulerNodes: [SchedulerNode(name='op64')]

triton_poi_fused_cat_16 = async_compile.triton('triton_poi_fused_cat_16', '''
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
    size_hints={'y0': 128, 'x1': 1024}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'y0_numel': 'i32', 'x1_numel': 'i32', 'Y0BLOCK': 'i32', 'X1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_16', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['y0', 'x1'], 'axis_static_values': (('y0', 128), ('x1', 1024)), 'low_dims': {1}, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Y0BLOCK', 'X1BLOCK'), 'runtime_grid_axes': (('Y0BLOCK', 0), ('X1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_16(in_ptr0, out_ptr0, y0_numel, x1_numel, Y0BLOCK, X1BLOCK, Y0BLOCK_SUB : tl.constexpr, X1BLOCK_SUB : tl.constexpr):
    ynumel = y0_numel
    xnumel = x1_numel
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    x1_offset = tl.program_id(1) * X1BLOCK
    base_x1= tl.arange(0, X1BLOCK_SUB)
    loops_x1 = (X1BLOCK + X1BLOCK_SUB - 1) // X1BLOCK_SUB
    for loop_y0 in range(loops_y0):
        yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB
        y0_index_1d = yoffset + base_y0
        y0 = y0_index_1d[:, None]
        yindex = y0
        y0_mask_1d = y0_index_1d < min(Y0BLOCK+y0_offset, y0_numel)
        y0_mask = y0_mask_1d[:, None]
        for loop_x1 in range(loops_x1):
            xoffset = x1_offset + loop_x1 * X1BLOCK_SUB
            x1_index_1d = xoffset + base_x1
            x1 = x1_index_1d[None, :]
            xindex = x1
            x1_mask_1d = x1_index_1d < min(X1BLOCK+x1_offset, x1_numel)
            x1_mask = x1_mask_1d[None, :]
            tmp0 = tl.load(in_ptr0 + (x1 + 1024*y0), x1_mask & y0_mask)
            tl.store(out_ptr0 + (x1 + 11264*y0), tmp0, x1_mask & y0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/e5/ce5kz5hle4ilwgypku372bwrkvqfqquu7s7s4akyrxe5wtg2npvo.py
# Topologically Sorted Source Nodes: [input_54, input_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_54 => add_30, add_31, mul_46, mul_47, reciprocal_15, sqrt_15, sub_15, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127
#   input_55 => relu_15
# Graph fragment:
#   %cat_6 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0" = PlaceHolder[target=cat_6]
#   %primals_77 : Tensor "f32[176][1]npu:0" = PlaceHolder[target=primals_77]
#   %primals_78 : Tensor "f32[176][1]npu:0" = PlaceHolder[target=primals_78]
#   %primals_79 : Tensor "f32[176][1]npu:0" = PlaceHolder[target=primals_79]
#   %primals_80 : Tensor "f32[176][1]npu:0" = PlaceHolder[target=primals_80]
#   %add_30 : Tensor "f32[176][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_78, 1e-05), kwargs = {})
#   %sqrt_15 : Tensor "f32[176][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_30,), kwargs = {})
#   %reciprocal_15 : Tensor "f32[176][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt_15,), kwargs = {})
#   %unsqueeze_120 : Tensor "f32[176, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_77, -1), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[176, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_120, -1), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[176, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal_15, -1), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[176, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_122, -1), kwargs = {})
#   %sub_15 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_6, %unsqueeze_121), kwargs = {})
#   %mul_46 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %unsqueeze_123), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[176, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_79, -1), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[176, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, -1), kwargs = {})
#   %mul_47 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_46, %unsqueeze_125), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[176, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_80, -1), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[176, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_126, -1), kwargs = {})
#   %add_31 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_47, %unsqueeze_127), kwargs = {})
#   %relu_15 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_31,), kwargs = {})
#   return %relu_15
# SchedulerNodes: [SchedulerNode(name='op67')]

triton_poi_fused__native_batch_norm_legit_no_t_17 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_t_17', '''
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
    size_hints={'z0': 128, 'y1': 176, 'x2': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_t_17', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 176), ('x2', 64)), 'low_dims': {2}, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_t_17(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
    znumel = z0_numel
    ynumel = y1_numel
    xnumel = x2_numel
    X2BLOCK_SUB: tl.constexpr = 64
    z0_offset = tl.program_id(0) * Z0BLOCK
    base_z0= tl.arange(0, Z0BLOCK_SUB)
    loops_z0 = (Z0BLOCK + Z0BLOCK_SUB - 1) // Z0BLOCK_SUB
    y1_offset = tl.program_id(1) * Y1BLOCK
    base_y1= tl.arange(0, Y1BLOCK_SUB)
    loops_y1 = (Y1BLOCK + Y1BLOCK_SUB - 1) // Y1BLOCK_SUB
    base_x2= tl.arange(0, X2BLOCK_SUB)
    for loop_z0 in range(loops_z0):
        zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB
        z0_index_1d = zoffset + base_z0
        z0 = z0_index_1d[:, None, None]
        zindex = z0
        z0_mask_1d = z0_index_1d < min(Z0BLOCK+z0_offset, z0_numel)
        z0_mask = z0_mask_1d[:, None, None]
        for loop_y1 in range(loops_y1):
            yoffset = y1_offset + loop_y1 * Y1BLOCK_SUB
            y1_index_1d = yoffset + base_y1
            y1 = y1_index_1d[None, :, None]
            yindex = y1
            y1_mask_1d = y1_index_1d < min(Y1BLOCK+y1_offset, y1_numel)
            y1_mask = y1_mask_1d[None, :, None]
            xoffset = 0
            x2_index_1d = xoffset + base_x2
            x2 = x2_index_1d[None, None, :]
            xindex = x2
            tmp0 = tl.load(in_ptr0 + (x2 + 64*y1 + 11264*z0), y1_mask & z0_mask)
            tmp1 = tl.load(in_ptr1 + (y1), y1_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp10 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp12 = tl.load(in_ptr4 + (y1), y1_mask, eviction_policy='evict_last')
            tmp2 = tmp0 - tmp1
            tmp4 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp5 = tmp3 + tmp4
            tmp6 = tl.sqrt_rn(tmp5)
            tmp7 = tl.full([1, 1, 1], 1.0, tl.float32)
            tmp8 = (tmp7 / tmp6)
            tmp9 = tmp2 * tmp8
            tmp11 = tmp9 * tmp10
            tmp13 = tmp11 + tmp12
            tmp14 = tl.full([1, 1, 1], 0, tl.int32)
            tmp15 = triton_helpers.maximum(tmp14, tmp13)
            tl.store(out_ptr0 + (x2 + 64*y1 + 11264*z0), tmp15, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/pe/cpewqsdfn2vcnfpratjcrkxyke7jb7cv6nsseq5ox4g2ph44cpay.py
# Topologically Sorted Source Nodes: [input_57, input_58, input_59, input_64], Original ATen: [aten.avg_pool2d, aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   input_57 => avg_pool2d_1
#   input_58 => add_32, add_33, mul_49, mul_50, reciprocal_16, sqrt_16, sub_16, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
#   input_59 => relu_16
#   input_64 => cat_7
# Graph fragment:
#   %convolution_15 : Tensor "f32[128, 88, 8, 8][5632, 64, 8, 1]npu:0" = PlaceHolder[target=convolution_15]
#   %avg_pool2d_1 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0" = PlaceHolder[target=avg_pool2d_1]
#   %primals_82 : Tensor "f32[88][1]npu:0" = PlaceHolder[target=primals_82]
#   %primals_83 : Tensor "f32[88][1]npu:0" = PlaceHolder[target=primals_83]
#   %primals_84 : Tensor "f32[88][1]npu:0" = PlaceHolder[target=primals_84]
#   %primals_85 : Tensor "f32[88][1]npu:0" = PlaceHolder[target=primals_85]
#   %avg_pool2d_1 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.avg_pool2d.default](args = (%convolution_15, [2, 2], [2, 2]), kwargs = {})
#   %add_32 : Tensor "f32[88][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_83, 1e-05), kwargs = {})
#   %sqrt_16 : Tensor "f32[88][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_32,), kwargs = {})
#   %reciprocal_16 : Tensor "f32[88][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt_16,), kwargs = {})
#   %unsqueeze_128 : Tensor "f32[88, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_82, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[88, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[88, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal_16, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[88, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %sub_16 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%avg_pool2d_1, %unsqueeze_129), kwargs = {})
#   %mul_49 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[88, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_84, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[88, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_50 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_49, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[88, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_85, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[88, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_33 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_50, %unsqueeze_135), kwargs = {})
#   %relu_16 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_33,), kwargs = {})
#   %cat_7 : Tensor "f32[128, 104, 4, 4][1664, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_17, %avg_pool2d_1], 1), kwargs = {})
#   return %avg_pool2d_1,%relu_16,%buf78
# SchedulerNodes: [SchedulerNode(name='op70'), SchedulerNode(name='op71'), SchedulerNode(name='op78')]

triton_poi_fused__native_batch_norm_legit_no_t_18 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_t_18', '''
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
    size_hints={'t0': 128, 'z1': 88, 'y2': 4, 'x3': 4}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 't0_numel': 'i32', 'z1_numel': 'i32', 'y2_numel': 'i32', 'x3_numel': 'i32', 'T0BLOCK': 'i32', 'Y2BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_t_18', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 2], 'tiling_axis': [0, 1, 2, 3], 'no_loop_axis': [1, 3], 'axis_names': ['t0', 'z1', 'y2', 'x3'], 'axis_static_values': (('t0', 128), ('z1', 88), ('y2', 4), ('x3', 4)), 'low_dims': {1, 3}, 'num_load': 8, 'num_store': 3, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('T0BLOCK', 'Y2BLOCK'), 'runtime_grid_axes': (('T0BLOCK', 0), ('Y2BLOCK', 2)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_t_18(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, t0_numel, z1_numel, y2_numel, x3_numel, T0BLOCK, Y2BLOCK, T0BLOCK_SUB : tl.constexpr, Y2BLOCK_SUB : tl.constexpr):
    tnumel = t0_numel
    znumel = z1_numel
    Z1BLOCK_SUB: tl.constexpr = 88
    ynumel = y2_numel
    xnumel = x3_numel
    X3BLOCK_SUB: tl.constexpr = 4
    t0_offset = tl.program_id(0) * T0BLOCK
    base_t0= tl.arange(0, T0BLOCK_SUB)
    loops_t0 = (T0BLOCK + T0BLOCK_SUB - 1) // T0BLOCK_SUB
    base_z1= tl.arange(0, Z1BLOCK_SUB)
    y2_offset = tl.program_id(1) * Y2BLOCK
    base_y2= tl.arange(0, Y2BLOCK_SUB)
    loops_y2 = (Y2BLOCK + Y2BLOCK_SUB - 1) // Y2BLOCK_SUB
    base_x3= tl.arange(0, X3BLOCK_SUB)
    for loop_t0 in range(loops_t0):
        toffset = t0_offset + loop_t0 * T0BLOCK_SUB
        t0_index_1d = toffset + base_t0
        t0 = t0_index_1d[:, None, None, None]
        tindex = t0
        t0_mask_1d = t0_index_1d < min(T0BLOCK+t0_offset, t0_numel)
        t0_mask = t0_mask_1d[:, None, None, None]
        for loop_y2 in range(loops_y2):
            yoffset = y2_offset + loop_y2 * Y2BLOCK_SUB
            y2_index_1d = yoffset + base_y2
            y2 = y2_index_1d[None, None, :, None]
            yindex = y2
            y2_mask_1d = y2_index_1d < min(Y2BLOCK+y2_offset, y2_numel)
            y2_mask = y2_mask_1d[None, None, :, None]
            zoffset = 0
            z1_index_1d = zoffset + base_z1
            z1 = z1_index_1d[None, :, None, None]
            zindex = z1
            xoffset = 0
            x3_index_1d = xoffset + base_x3
            x3 = x3_index_1d[None, None, None, :]
            xindex = x3
            tmp0 = tl.load(in_ptr0 + (2*x3 + 16*y2 + 64*z1 + 5632*t0), t0_mask & y2_mask, eviction_policy='evict_last')
            tmp1 = tl.load(in_ptr0 + (1 + 2*x3 + 16*y2 + 64*z1 + 5632*t0), t0_mask & y2_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr0 + (8 + 2*x3 + 16*y2 + 64*z1 + 5632*t0), t0_mask & y2_mask, eviction_policy='evict_last')
            tmp5 = tl.load(in_ptr0 + (9 + 2*x3 + 16*y2 + 64*z1 + 5632*t0), t0_mask & y2_mask, eviction_policy='evict_last')
            tmp9 = tl.load(in_ptr1 + (z1), None, eviction_policy='evict_last')
            tmp11 = tl.load(in_ptr2 + (z1), None, eviction_policy='evict_last')
            tmp18 = tl.load(in_ptr3 + (z1), None, eviction_policy='evict_last')
            tmp20 = tl.load(in_ptr4 + (z1), None, eviction_policy='evict_last')
            tmp2 = tmp0 + tmp1
            tmp4 = tmp2 + tmp3
            tmp6 = tmp4 + tmp5
            tmp7 = tl.full([1, 1, 1, 1], 4.0, tl.float32)
            tmp8 = (tmp6 / tmp7)
            tmp10 = tmp8 - tmp9
            tmp12 = tl.full([1, 1, 1, 1], 1e-05, tl.float32)
            tmp13 = tmp11 + tmp12
            tmp14 = tl.sqrt_rn(tmp13)
            tmp15 = tl.full([1, 1, 1, 1], 1.0, tl.float32)
            tmp16 = (tmp15 / tmp14)
            tmp17 = tmp10 * tmp16
            tmp19 = tmp17 * tmp18
            tmp21 = tmp19 + tmp20
            tmp22 = tl.full([1, 1, 1, 1], 0, tl.int32)
            tmp23 = triton_helpers.maximum(tmp22, tmp21)
            tl.store(out_ptr0 + (x3 + 4*y2 + 16*z1 + 1408*t0), tmp8, t0_mask & y2_mask)
            tl.store(out_ptr1 + (x3 + 4*y2 + 16*z1 + 1408*t0), tmp23, t0_mask & y2_mask)
            tl.store(out_ptr2 + (x3 + 4*y2 + 16*z1 + 1664*t0), tmp8, t0_mask & y2_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/pv/cpv3cxef674jsv7ttrmjgagjjrnxa2lqxu7z64qndgklrk3dqc2x.py
# Topologically Sorted Source Nodes: [input_61, input_62], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_61 => add_34, add_35, mul_52, mul_53, reciprocal_17, sqrt_17, sub_17, unsqueeze_136, unsqueeze_137, unsqueeze_138, unsqueeze_139, unsqueeze_140, unsqueeze_141, unsqueeze_142, unsqueeze_143
#   input_62 => relu_17
# Graph fragment:
#   %convolution_16 : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0" = PlaceHolder[target=convolution_16]
#   %primals_87 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_87]
#   %primals_88 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_88]
#   %primals_89 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_89]
#   %primals_90 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_90]
#   %add_34 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_88, 1e-05), kwargs = {})
#   %sqrt_17 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add_34,), kwargs = {})
#   %reciprocal_17 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%sqrt_17,), kwargs = {})
#   %unsqueeze_136 : Tensor "f32[32, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_87, -1), kwargs = {})
#   %unsqueeze_137 : Tensor "f32[32, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_136, -1), kwargs = {})
#   %unsqueeze_138 : Tensor "f32[32, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%reciprocal_17, -1), kwargs = {})
#   %unsqueeze_139 : Tensor "f32[32, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_138, -1), kwargs = {})
#   %sub_17 : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_137), kwargs = {})
#   %mul_52 : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %unsqueeze_139), kwargs = {})
#   %unsqueeze_140 : Tensor "f32[32, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_89, -1), kwargs = {})
#   %unsqueeze_141 : Tensor "f32[32, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_140, -1), kwargs = {})
#   %mul_53 : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_52, %unsqueeze_141), kwargs = {})
#   %unsqueeze_142 : Tensor "f32[32, 1][1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_90, -1), kwargs = {})
#   %unsqueeze_143 : Tensor "f32[32, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_142, -1), kwargs = {})
#   %add_35 : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_53, %unsqueeze_143), kwargs = {})
#   %relu_17 : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_35,), kwargs = {})
#   return %relu_17
# SchedulerNodes: [SchedulerNode(name='op74')]

triton_poi_fused__native_batch_norm_legit_no_t_19 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_t_19', '''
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
    size_hints={'z0': 128, 'y1': 32, 'x2': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_t_19', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 32), ('x2', 16)), 'low_dims': {2}, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_t_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
    znumel = z0_numel
    ynumel = y1_numel
    xnumel = x2_numel
    X2BLOCK_SUB: tl.constexpr = 16
    z0_offset = tl.program_id(0) * Z0BLOCK
    base_z0= tl.arange(0, Z0BLOCK_SUB)
    loops_z0 = (Z0BLOCK + Z0BLOCK_SUB - 1) // Z0BLOCK_SUB
    y1_offset = tl.program_id(1) * Y1BLOCK
    base_y1= tl.arange(0, Y1BLOCK_SUB)
    loops_y1 = (Y1BLOCK + Y1BLOCK_SUB - 1) // Y1BLOCK_SUB
    base_x2= tl.arange(0, X2BLOCK_SUB)
    for loop_z0 in range(loops_z0):
        zoffset = z0_offset + loop_z0 * Z0BLOCK_SUB
        z0_index_1d = zoffset + base_z0
        z0 = z0_index_1d[:, None, None]
        zindex = z0
        z0_mask_1d = z0_index_1d < min(Z0BLOCK+z0_offset, z0_numel)
        z0_mask = z0_mask_1d[:, None, None]
        for loop_y1 in range(loops_y1):
            yoffset = y1_offset + loop_y1 * Y1BLOCK_SUB
            y1_index_1d = yoffset + base_y1
            y1 = y1_index_1d[None, :, None]
            yindex = y1
            y1_mask_1d = y1_index_1d < min(Y1BLOCK+y1_offset, y1_numel)
            y1_mask = y1_mask_1d[None, :, None]
            xoffset = 0
            x2_index_1d = xoffset + base_x2
            x2 = x2_index_1d[None, None, :]
            xindex = x2
            tmp0 = tl.load(in_ptr0 + (x2 + 16*y1 + 512*z0), y1_mask & z0_mask)
            tmp1 = tl.load(in_ptr1 + (y1), y1_mask, eviction_policy='evict_last')
            tmp3 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp10 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp12 = tl.load(in_ptr4 + (y1), y1_mask, eviction_policy='evict_last')
            tmp2 = tmp0 - tmp1
            tmp4 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp5 = tmp3 + tmp4
            tmp6 = tl.sqrt_rn(tmp5)
            tmp7 = tl.full([1, 1, 1], 1.0, tl.float32)
            tmp8 = (tmp7 / tmp6)
            tmp9 = tmp2 * tmp8
            tmp11 = tmp9 * tmp10
            tmp13 = tmp11 + tmp12
            tmp14 = tl.full([1, 1, 1], 0, tl.int32)
            tmp15 = triton_helpers.maximum(tmp14, tmp13)
            tl.store(out_ptr0 + (x2 + 16*y1 + 512*z0), tmp15, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmpjyjf687_/sd/csdbi3xhg76ukkppfqoa2ai4e4wg3nvv7tlx4reij4tccayuunzk.py
# Topologically Sorted Source Nodes: [input_64], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   input_64 => cat_7
# Graph fragment:
#   %convolution_17 : Tensor "f32[128, 16, 4, 4][256, 16, 4, 1]npu:0" = PlaceHolder[target=convolution_17]
#   %cat_7 : Tensor "f32[128, 104, 4, 4][1664, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_17, %avg_pool2d_1], 1), kwargs = {})
#   return %buf77
# SchedulerNodes: [SchedulerNode(name='op77')]

triton_poi_fused_cat_20 = async_compile.triton('triton_poi_fused_cat_20', '''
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
    size_hints={'y0': 128, 'x1': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'y0_numel': 'i32', 'x1_numel': 'i32', 'Y0BLOCK': 'i32', 'X1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_20', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['y0', 'x1'], 'axis_static_values': (('y0', 128), ('x1', 256)), 'low_dims': {1}, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Y0BLOCK', 'X1BLOCK'), 'runtime_grid_axes': (('Y0BLOCK', 0), ('X1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_20(in_ptr0, out_ptr0, y0_numel, x1_numel, Y0BLOCK, X1BLOCK, Y0BLOCK_SUB : tl.constexpr, X1BLOCK_SUB : tl.constexpr):
    ynumel = y0_numel
    xnumel = x1_numel
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    x1_offset = tl.program_id(1) * X1BLOCK
    base_x1= tl.arange(0, X1BLOCK_SUB)
    loops_x1 = (X1BLOCK + X1BLOCK_SUB - 1) // X1BLOCK_SUB
    for loop_y0 in range(loops_y0):
        yoffset = y0_offset + loop_y0 * Y0BLOCK_SUB
        y0_index_1d = yoffset + base_y0
        y0 = y0_index_1d[:, None]
        yindex = y0
        y0_mask_1d = y0_index_1d < min(Y0BLOCK+y0_offset, y0_numel)
        y0_mask = y0_mask_1d[:, None]
        for loop_x1 in range(loops_x1):
            xoffset = x1_offset + loop_x1 * X1BLOCK_SUB
            x1_index_1d = xoffset + base_x1
            x1 = x1_index_1d[None, :]
            xindex = x1
            x1_mask_1d = x1_index_1d < min(X1BLOCK+x1_offset, x1_numel)
            x1_mask = x1_mask_1d[None, :]
            tmp0 = tl.load(in_ptr0 + (x1 + 256*y0), x1_mask & y0_mask)
            tl.store(out_ptr0 + (x1 + 1664*y0), tmp0, x1_mask & y0_mask)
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
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21, primals_22, primals_23, primals_24, primals_25, primals_26, primals_27, primals_28, primals_29, primals_30, primals_31, primals_32, primals_33, primals_34, primals_35, primals_36, primals_37, primals_38, primals_39, primals_40, primals_41, primals_42, primals_43, primals_44, primals_45, primals_46, primals_47, primals_48, primals_49, primals_50, primals_51, primals_52, primals_53, primals_54, primals_55, primals_56, primals_57, primals_58, primals_59, primals_60, primals_61, primals_62, primals_63, primals_64, primals_65, primals_66, primals_67, primals_68, primals_69, primals_70, primals_71, primals_72, primals_73, primals_74, primals_75, primals_76, primals_77, primals_78, primals_79, primals_80, primals_81, primals_82, primals_83, primals_84, primals_85, primals_86, primals_87, primals_88, primals_89, primals_90, primals_91 = args
        args.clear()
        with torch.npu.utils.device(0):
            torch.npu.set_device(0)
            primals_1 = copy_if_misaligned(primals_1)
            buf0 = empty_strided_npu((128, 144, 16, 16), (36864, 256, 16, 1), torch.float32)
            buf8 = empty_strided_npu((128, 160, 16, 16), (40960, 256, 16, 1), torch.float32)
            buf7 = reinterpret_tensor(buf8, (128, 144, 16, 16), (40960, 256, 16, 1), 4096)  # alias
            # Topologically Sorted Source Nodes: [input_1, input_2, input_7], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_0:1
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_0.run(primals_1, primals_2, primals_3, primals_4, primals_5, buf0, buf7, 128, 144, 256, stream=raw_stream0)
            del primals_5
            # Topologically Sorted Source Nodes: [input_3], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:2
            buf1 = torch.ops.aten.convolution.default(buf0, primals_6, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
            buf2 = buf1
            assert_size_stride(buf2, (128, 32, 16, 16), (8192, 256, 16, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf2, 16, 'torch.ops.aten.convolution.default')
            del buf1
            buf3 = empty_strided_npu((128, 32, 16, 16), (8192, 256, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_4, input_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_1:3
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_1.run(buf2, primals_7, primals_8, primals_9, primals_10, buf3, 128, 32, 256, stream=raw_stream0)
            del primals_10
            # Topologically Sorted Source Nodes: [input_6], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:4
            buf4 = torch.ops.aten.convolution.default(buf3, primals_11, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
            buf5 = buf4
            assert_size_stride(buf5, (128, 16, 16, 16), (4096, 256, 16, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf5, 16, 'torch.ops.aten.convolution.default')
            del buf4
            buf6 = reinterpret_tensor(buf8, (128, 16, 16, 16), (40960, 256, 16, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [input_7], Original ATen: [aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_2:5
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_2.run(buf5, buf6, 128, 4096, stream=raw_stream0)
            del buf5
            buf9 = empty_strided_npu((128, 160, 16, 16), (40960, 256, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_8, input_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_3:6
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_3.run(buf8, primals_12, primals_13, primals_14, primals_15, buf9, 128, 160, 256, stream=raw_stream0)
            del primals_15
            # Topologically Sorted Source Nodes: [input_10], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:7
            buf10 = torch.ops.aten.convolution.default(buf9, primals_16, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
            buf11 = buf10
            assert_size_stride(buf11, (128, 80, 16, 16), (20480, 256, 16, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf11, 16, 'torch.ops.aten.convolution.default')
            del buf10
            buf12 = empty_strided_npu((128, 80, 8, 8), (5120, 64, 8, 1), torch.float32)
            buf13 = empty_strided_npu((128, 80, 8, 8), (5120, 64, 8, 1), torch.float32)
            buf21 = empty_strided_npu((128, 96, 8, 8), (6144, 64, 8, 1), torch.float32)
            buf20 = reinterpret_tensor(buf21, (128, 80, 8, 8), (6144, 64, 8, 1), 1024)  # alias
            # Topologically Sorted Source Nodes: [input_11, input_12, input_13, input_18], Original ATen: [aten.avg_pool2d, aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_4:8
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_4.run(buf11, primals_17, primals_18, primals_19, primals_20, buf12, buf13, buf20, 128, 80, 8, 8, stream=raw_stream0)
            del primals_20
            # Topologically Sorted Source Nodes: [input_14], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:9
            buf14 = torch.ops.aten.convolution.default(buf13, primals_21, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
            buf15 = buf14
            assert_size_stride(buf15, (128, 32, 8, 8), (2048, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf15, 16, 'torch.ops.aten.convolution.default')
            del buf14
            buf16 = empty_strided_npu((128, 32, 8, 8), (2048, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_15, input_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_5:10
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_5.run(buf15, primals_22, primals_23, primals_24, primals_25, buf16, 128, 32, 64, stream=raw_stream0)
            del primals_25
            # Topologically Sorted Source Nodes: [input_17], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:11
            buf17 = torch.ops.aten.convolution.default(buf16, primals_26, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
            buf18 = buf17
            assert_size_stride(buf18, (128, 16, 8, 8), (1024, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf18, 16, 'torch.ops.aten.convolution.default')
            del buf17
            buf19 = reinterpret_tensor(buf21, (128, 16, 8, 8), (6144, 64, 8, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [input_18], Original ATen: [aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_6:12
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_6.run(buf18, buf19, 128, 1024, stream=raw_stream0)
            del buf18
            buf22 = empty_strided_npu((128, 96, 8, 8), (6144, 64, 8, 1), torch.float32)
            buf30 = empty_strided_npu((128, 112, 8, 8), (7168, 64, 8, 1), torch.float32)
            buf29 = reinterpret_tensor(buf30, (128, 96, 8, 8), (7168, 64, 8, 1), 1024)  # alias
            # Topologically Sorted Source Nodes: [input_19, input_20, input_25], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_7:13
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_7.run(buf21, primals_27, primals_28, primals_29, primals_30, buf22, buf29, 128, 96, 64, stream=raw_stream0)
            del primals_30
            # Topologically Sorted Source Nodes: [input_21], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:14
            buf23 = torch.ops.aten.convolution.default(buf22, primals_31, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
            buf24 = buf23
            assert_size_stride(buf24, (128, 32, 8, 8), (2048, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf24, 16, 'torch.ops.aten.convolution.default')
            del buf23
            buf25 = empty_strided_npu((128, 32, 8, 8), (2048, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_22, input_23], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_5:15
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_5.run(buf24, primals_32, primals_33, primals_34, primals_35, buf25, 128, 32, 64, stream=raw_stream0)
            del primals_35
            # Topologically Sorted Source Nodes: [input_24], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:16
            buf26 = torch.ops.aten.convolution.default(buf25, primals_36, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
            buf27 = buf26
            assert_size_stride(buf27, (128, 16, 8, 8), (1024, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf27, 16, 'torch.ops.aten.convolution.default')
            del buf26
            buf28 = reinterpret_tensor(buf30, (128, 16, 8, 8), (7168, 64, 8, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [input_25], Original ATen: [aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_8:17
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_8.run(buf27, buf28, 128, 1024, stream=raw_stream0)
            del buf27
            buf31 = empty_strided_npu((128, 112, 8, 8), (7168, 64, 8, 1), torch.float32)
            buf39 = empty_strided_npu((128, 128, 8, 8), (8192, 64, 8, 1), torch.float32)
            buf38 = reinterpret_tensor(buf39, (128, 112, 8, 8), (8192, 64, 8, 1), 1024)  # alias
            # Topologically Sorted Source Nodes: [input_26, input_27, input_32], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_9:18
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_9.run(buf30, primals_37, primals_38, primals_39, primals_40, buf31, buf38, 128, 112, 64, stream=raw_stream0)
            del primals_40
            # Topologically Sorted Source Nodes: [input_28], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:19
            buf32 = torch.ops.aten.convolution.default(buf31, primals_41, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
            buf33 = buf32
            assert_size_stride(buf33, (128, 32, 8, 8), (2048, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf33, 16, 'torch.ops.aten.convolution.default')
            del buf32
            buf34 = empty_strided_npu((128, 32, 8, 8), (2048, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_29, input_30], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_5:20
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_5.run(buf33, primals_42, primals_43, primals_44, primals_45, buf34, 128, 32, 64, stream=raw_stream0)
            del primals_45
            # Topologically Sorted Source Nodes: [input_31], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:21
            buf35 = torch.ops.aten.convolution.default(buf34, primals_46, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
            buf36 = buf35
            assert_size_stride(buf36, (128, 16, 8, 8), (1024, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf36, 16, 'torch.ops.aten.convolution.default')
            del buf35
            buf37 = reinterpret_tensor(buf39, (128, 16, 8, 8), (8192, 64, 8, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [input_32], Original ATen: [aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_10:22
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_10.run(buf36, buf37, 128, 1024, stream=raw_stream0)
            del buf36
            buf40 = empty_strided_npu((128, 128, 8, 8), (8192, 64, 8, 1), torch.float32)
            buf48 = empty_strided_npu((128, 144, 8, 8), (9216, 64, 8, 1), torch.float32)
            buf47 = reinterpret_tensor(buf48, (128, 128, 8, 8), (9216, 64, 8, 1), 1024)  # alias
            # Topologically Sorted Source Nodes: [input_33, input_34, input_39], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_t_11:23
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_t_11.run(buf39, primals_47, primals_48, primals_49, primals_50, buf40, buf47, 128, 128, 64, stream=raw_stream0)
            del primals_50
            # Topologically Sorted Source Nodes: [input_35], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:24
            buf41 = torch.ops.aten.convolution.default(buf40, primals_51, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
            buf42 = buf41
            assert_size_stride(buf42, (128, 32, 8, 8), (2048, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf42, 16, 'torch.ops.aten.convolution.default')
            del buf41
            buf43 = empty_strided_npu((128, 32, 8, 8), (2048, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_36, input_37], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_5:25
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_5.run(buf42, primals_52, primals_53, primals_54, primals_55, buf43, 128, 32, 64, stream=raw_stream0)
            del primals_55
            # Topologically Sorted Source Nodes: [input_38], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:26
            buf44 = torch.ops.aten.convolution.default(buf43, primals_56, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
            buf45 = buf44
            assert_size_stride(buf45, (128, 16, 8, 8), (1024, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf45, 16, 'torch.ops.aten.convolution.default')
            del buf44
            buf46 = reinterpret_tensor(buf48, (128, 16, 8, 8), (9216, 64, 8, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [input_39], Original ATen: [aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_12:27
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_12.run(buf45, buf46, 128, 1024, stream=raw_stream0)
            del buf45
            buf49 = empty_strided_npu((128, 144, 8, 8), (9216, 64, 8, 1), torch.float32)
            buf57 = empty_strided_npu((128, 160, 8, 8), (10240, 64, 8, 1), torch.float32)
            buf56 = reinterpret_tensor(buf57, (128, 144, 8, 8), (10240, 64, 8, 1), 1024)  # alias
            # Topologically Sorted Source Nodes: [input_40, input_41, input_46], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_t_13:28
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_t_13.run(buf48, primals_57, primals_58, primals_59, primals_60, buf49, buf56, 128, 144, 64, stream=raw_stream0)
            del primals_60
            # Topologically Sorted Source Nodes: [input_42], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:29
            buf50 = torch.ops.aten.convolution.default(buf49, primals_61, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
            buf51 = buf50
            assert_size_stride(buf51, (128, 32, 8, 8), (2048, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf51, 16, 'torch.ops.aten.convolution.default')
            del buf50
            buf52 = empty_strided_npu((128, 32, 8, 8), (2048, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_43, input_44], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_5:30
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_5.run(buf51, primals_62, primals_63, primals_64, primals_65, buf52, 128, 32, 64, stream=raw_stream0)
            del primals_65
            # Topologically Sorted Source Nodes: [input_45], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:31
            buf53 = torch.ops.aten.convolution.default(buf52, primals_66, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
            buf54 = buf53
            assert_size_stride(buf54, (128, 16, 8, 8), (1024, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf54, 16, 'torch.ops.aten.convolution.default')
            del buf53
            buf55 = reinterpret_tensor(buf57, (128, 16, 8, 8), (10240, 64, 8, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [input_46], Original ATen: [aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_14:32
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_14.run(buf54, buf55, 128, 1024, stream=raw_stream0)
            del buf54
            buf58 = empty_strided_npu((128, 160, 8, 8), (10240, 64, 8, 1), torch.float32)
            buf66 = empty_strided_npu((128, 176, 8, 8), (11264, 64, 8, 1), torch.float32)
            buf65 = reinterpret_tensor(buf66, (128, 160, 8, 8), (11264, 64, 8, 1), 1024)  # alias
            # Topologically Sorted Source Nodes: [input_47, input_48, input_53], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_t_15:33
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_t_15.run(buf57, primals_67, primals_68, primals_69, primals_70, buf58, buf65, 128, 160, 64, stream=raw_stream0)
            del primals_70
            # Topologically Sorted Source Nodes: [input_49], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:34
            buf59 = torch.ops.aten.convolution.default(buf58, primals_71, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
            buf60 = buf59
            assert_size_stride(buf60, (128, 32, 8, 8), (2048, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf60, 16, 'torch.ops.aten.convolution.default')
            del buf59
            buf61 = empty_strided_npu((128, 32, 8, 8), (2048, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_50, input_51], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_5:35
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_5.run(buf60, primals_72, primals_73, primals_74, primals_75, buf61, 128, 32, 64, stream=raw_stream0)
            del primals_75
            # Topologically Sorted Source Nodes: [input_52], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:36
            buf62 = torch.ops.aten.convolution.default(buf61, primals_76, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
            buf63 = buf62
            assert_size_stride(buf63, (128, 16, 8, 8), (1024, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf63, 16, 'torch.ops.aten.convolution.default')
            del buf62
            buf64 = reinterpret_tensor(buf66, (128, 16, 8, 8), (11264, 64, 8, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [input_53], Original ATen: [aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_16:37
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_16.run(buf63, buf64, 128, 1024, stream=raw_stream0)
            del buf63
            buf67 = empty_strided_npu((128, 176, 8, 8), (11264, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_54, input_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_t_17:38
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_t_17.run(buf66, primals_77, primals_78, primals_79, primals_80, buf67, 128, 176, 64, stream=raw_stream0)
            del primals_80
            # Topologically Sorted Source Nodes: [input_56], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:39
            buf68 = torch.ops.aten.convolution.default(buf67, primals_81, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
            buf69 = buf68
            assert_size_stride(buf69, (128, 88, 8, 8), (5632, 64, 8, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf69, 16, 'torch.ops.aten.convolution.default')
            del buf68
            buf70 = empty_strided_npu((128, 88, 4, 4), (1408, 16, 4, 1), torch.float32)
            buf71 = empty_strided_npu((128, 88, 4, 4), (1408, 16, 4, 1), torch.float32)
            buf79 = empty_strided_npu((128, 104, 4, 4), (1664, 16, 4, 1), torch.float32)
            buf78 = reinterpret_tensor(buf79, (128, 88, 4, 4), (1664, 16, 4, 1), 256)  # alias
            # Topologically Sorted Source Nodes: [input_57, input_58, input_59, input_64], Original ATen: [aten.avg_pool2d, aten._native_batch_norm_legit_no_training, aten.relu, aten.cat]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_t_18:40
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_t_18.run(buf69, primals_82, primals_83, primals_84, primals_85, buf70, buf71, buf78, 128, 88, 4, 4, stream=raw_stream0)
            del primals_85
            # Topologically Sorted Source Nodes: [input_60], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:41
            buf72 = torch.ops.aten.convolution.default(buf71, primals_86, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
            buf73 = buf72
            assert_size_stride(buf73, (128, 32, 4, 4), (512, 16, 4, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf73, 16, 'torch.ops.aten.convolution.default')
            del buf72
            buf74 = empty_strided_npu((128, 32, 4, 4), (512, 16, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_61, input_62], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_t_19:42
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_t_19.run(buf73, primals_87, primals_88, primals_89, primals_90, buf74, 128, 32, 16, stream=raw_stream0)
            del primals_90
            # Topologically Sorted Source Nodes: [input_63], Original ATen: [aten.convolution]
            # [Provenance debug handles] torch.ops.aten.convolution.default:43
            buf75 = torch.ops.aten.convolution.default(buf74, primals_91, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)
            buf76 = buf75
            assert_size_stride(buf76, (128, 16, 4, 4), (256, 16, 4, 1), 'torch.ops.aten.convolution.default')
            assert_alignment(buf76, 16, 'torch.ops.aten.convolution.default')
            del buf75
            buf77 = reinterpret_tensor(buf79, (128, 16, 4, 4), (1664, 16, 4, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [input_64], Original ATen: [aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_20:44
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_20.run(buf76, buf77, 128, 256, stream=raw_stream0)
            del buf76
        return (buf79, primals_1, primals_2, primals_3, primals_4, primals_6, primals_7, primals_8, primals_9, primals_11, primals_12, primals_13, primals_14, primals_16, primals_17, primals_18, primals_19, primals_21, primals_22, primals_23, primals_24, primals_26, primals_27, primals_28, primals_29, primals_31, primals_32, primals_33, primals_34, primals_36, primals_37, primals_38, primals_39, primals_41, primals_42, primals_43, primals_44, primals_46, primals_47, primals_48, primals_49, primals_51, primals_52, primals_53, primals_54, primals_56, primals_57, primals_58, primals_59, primals_61, primals_62, primals_63, primals_64, primals_66, primals_67, primals_68, primals_69, primals_71, primals_72, primals_73, primals_74, primals_76, primals_77, primals_78, primals_79, primals_81, primals_82, primals_83, primals_84, primals_86, primals_87, primals_88, primals_89, primals_91, buf0, buf2, buf3, buf8, buf9, buf11, buf12, buf13, buf15, buf16, buf21, buf22, buf24, buf25, buf30, buf31, buf33, buf34, buf39, buf40, buf42, buf43, buf48, buf49, buf51, buf52, buf57, buf58, buf60, buf61, buf66, buf67, buf69, buf70, buf71, buf73, buf74, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_1 = rand_strided((128, 144, 16, 16), (36864, 256, 16, 1), device='npu:0', dtype=torch.float32)
    primals_2 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_3 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_4 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_5 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_6 = rand_strided((32, 144, 1, 1), (144, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_7 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_8 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_9 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_10 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_11 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_12 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_13 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_14 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_15 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_16 = rand_strided((80, 160, 1, 1), (160, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_17 = rand_strided((80, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_18 = rand_strided((80, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_19 = rand_strided((80, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_20 = rand_strided((80, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_21 = rand_strided((32, 80, 1, 1), (80, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_22 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_23 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_24 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_25 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_26 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_27 = rand_strided((96, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_28 = rand_strided((96, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_29 = rand_strided((96, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_30 = rand_strided((96, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_31 = rand_strided((32, 96, 1, 1), (96, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_32 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_33 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_34 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_35 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_36 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_37 = rand_strided((112, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_38 = rand_strided((112, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_39 = rand_strided((112, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_40 = rand_strided((112, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_41 = rand_strided((32, 112, 1, 1), (112, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_42 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_43 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_44 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_45 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_46 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_47 = rand_strided((128, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_48 = rand_strided((128, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_49 = rand_strided((128, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_50 = rand_strided((128, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_51 = rand_strided((32, 128, 1, 1), (128, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_52 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_53 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_54 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_55 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_56 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_57 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_58 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_59 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_60 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_61 = rand_strided((32, 144, 1, 1), (144, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_62 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_63 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_64 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_65 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_66 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_67 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_68 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_69 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_70 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_71 = rand_strided((32, 160, 1, 1), (160, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_72 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_73 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_74 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_75 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_76 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_77 = rand_strided((176, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_78 = rand_strided((176, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_79 = rand_strided((176, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_80 = rand_strided((176, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_81 = rand_strided((88, 176, 1, 1), (176, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_82 = rand_strided((88, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_83 = rand_strided((88, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_84 = rand_strided((88, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_85 = rand_strided((88, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_86 = rand_strided((32, 88, 1, 1), (88, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_87 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_88 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_89 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_90 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_91 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    return [primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21, primals_22, primals_23, primals_24, primals_25, primals_26, primals_27, primals_28, primals_29, primals_30, primals_31, primals_32, primals_33, primals_34, primals_35, primals_36, primals_37, primals_38, primals_39, primals_40, primals_41, primals_42, primals_43, primals_44, primals_45, primals_46, primals_47, primals_48, primals_49, primals_50, primals_51, primals_52, primals_53, primals_54, primals_55, primals_56, primals_57, primals_58, primals_59, primals_60, primals_61, primals_62, primals_63, primals_64, primals_65, primals_66, primals_67, primals_68, primals_69, primals_70, primals_71, primals_72, primals_73, primals_74, primals_75, primals_76, primals_77, primals_78, primals_79, primals_80, primals_81, primals_82, primals_83, primals_84, primals_85, primals_86, primals_87, primals_88, primals_89, primals_90, primals_91]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='npu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
