# AOT ID: ['0_backward']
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


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/og/cogzlw6hnvx46ogbhwahws37oc2rpzlx25feppax3gl6rosare4b.py
# Topologically Sorted Source Nodes: [le, scalar_tensor, where, input_61, rsqrt, unsqueeze_144, unsqueeze_145, unsqueeze_146, sum_1, sub_18, mul_54, sum_2, mul_59, unsqueeze_153, unsqueeze_154, unsqueeze_155, mul_60, mul_61, convolution_backward_1], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
# Source node to ATen node mapping:
#   convolution_backward_1 => convolution_backward_1
#   input_61 => add_34
#   le => le
#   mul_54 => mul_54
#   mul_59 => mul_59
#   mul_60 => mul_60
#   mul_61 => mul_61
#   rsqrt => rsqrt
#   scalar_tensor => full_default
#   sub_18 => sub_18
#   sum_1 => sum_1
#   sum_2 => sum_2
#   unsqueeze_144 => unsqueeze_144
#   unsqueeze_145 => unsqueeze_145
#   unsqueeze_146 => unsqueeze_146
#   unsqueeze_153 => unsqueeze_153
#   unsqueeze_154 => unsqueeze_154
#   unsqueeze_155 => unsqueeze_155
#   where => where
# Graph fragment:
#   %relu_17 : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0" = PlaceHolder[target=relu_17]
#   %getitem : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0" = PlaceHolder[target=getitem]
#   %convolution_16 : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0" = PlaceHolder[target=convolution_16]
#   %primals_87 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_87]
#   %sum_2 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=sum_2]
#   %primals_88 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_88]
#   %primals_89 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_89]
#   %le : Tensor "b8[128, 32, 4, 4][512, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_17, 0), kwargs = {})
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %where : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le, %full_default, %getitem), kwargs = {})
#   %add_34 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_88, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[32][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_34,), kwargs = {})
#   %unsqueeze_144 : Tensor "f32[1, 32][32, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_87, 0), kwargs = {})
#   %unsqueeze_145 : Tensor "f32[1, 32, 1][32, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_144, 2), kwargs = {})
#   %unsqueeze_146 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_145, 3), kwargs = {})
#   %sum_1 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where, [0, 2, 3]), kwargs = {})
#   %sub_18 : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_146), kwargs = {})
#   %mul_54 : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where, %sub_18), kwargs = {})
#   %sum_2 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_54, [0, 2, 3]), kwargs = {})
#   %mul_59 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt, %primals_89), kwargs = {})
#   %unsqueeze_153 : Tensor "f32[1, 32][32, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_59, 0), kwargs = {})
#   %unsqueeze_154 : Tensor "f32[1, 32, 1][32, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_153, 2), kwargs = {})
#   %unsqueeze_155 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_154, 3), kwargs = {})
#   %mul_60 : Tensor "f32[128, 32, 4, 4][512, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where, %unsqueeze_155), kwargs = {})
#   %mul_61 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_2, %rsqrt), kwargs = {})
#   %convolution_backward_1 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_60, %relu_16, %primals_86, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
#   return %sum_1,%sum_2,%mul_61,%buf6
# SchedulerNodes: [SchedulerNode(name='op3'), SchedulerNode(name='op4'), SchedulerNode(name='op5'), SchedulerNode(name='op6')]

triton_per_fused__native_batch_norm_legit_no_tr_0 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_tr_0', '''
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

@triton_heuristics.persistent_reduction(
    size_hints={'x0': 32, 'r0_1': 128, 'r1_2': 16},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_tr_0', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 32), ('r0_1', 128), ('r1_2', 16)), 'low_dims': {2}, 'num_load': 7, 'num_store': 3, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_tr_0(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    R0_1BLOCK_SUB: tl.constexpr = 128
    r1_numel = r1_2_numel
    R1_2BLOCK_SUB: tl.constexpr = 16
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        r0_offset = 0
        r0_1_index_1d = r0_offset + base_r0_1
        r0_1 = r0_1_index_1d[:, None]
        r0_index = r0_1
        r1_offset = 0
        r1_2_index_1d = r1_offset + base_r1_2
        r1_2 = r1_2_index_1d[None, :]
        r1_index = r1_2
        roffset = r1_offset + r0_offset*r1_numel
        rindex = r1_index + r0_index*r1_numel
        tmp0 = tl.load(in_ptr0 + (r1_2 + 16*x0 + 512*r0_1), None, eviction_policy='evict_first')
        tmp3 = tl.load(in_ptr1 + (r1_2 + 16*x0 + 512*r0_1), None, eviction_policy='evict_first')
        tmp9 = tl.load(in_ptr2 + (r1_2 + 16*x0 + 512*r0_1), None, eviction_policy='evict_first')
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        tmp1 = tl.full([1, 1], 0.0, tl.float32)
        tmp2 = tmp0 <= tmp1
        tmp4 = tl.where(tmp2, tmp1, tmp3)
        tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
        tmp7 = tl.reshape(tmp5, [RBLOCK])
        tmp8 = tl.sum(tmp7, 0)[None, None].to(tl.float32)
        tmp11 = tmp9 - tmp10
        tmp12 = tmp4 * tmp11
        tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
        tmp15 = tl.reshape(tmp13, [RBLOCK])
        tmp16 = tl.sum(tmp15, 0)[None, None].to(tl.float32)
        tl.store(out_ptr0 + (x0), tmp8, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp16 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
        r0_offset = 0
        r0_1_index_1d = r0_offset + base_r0_1
        r0_1 = r0_1_index_1d[:, None]
        r0_index = r0_1
        r1_offset = 0
        r1_2_index_1d = r1_offset + base_r1_2
        r1_2 = r1_2_index_1d[None, :]
        r1_index = r1_2
        roffset = r1_offset + r0_offset*r1_numel
        rindex = r1_index + r0_index*r1_numel
        tmp22 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
        tmp25 = tl.load(in_ptr5 + (x0), None, eviction_policy='evict_last')
        tmp23 = tmp22 + tmp18
        tmp24 = libdevice.rsqrt(tmp23)
        tmp26 = tmp24 * tmp25
        tmp27 = tmp4 * tmp26
        tl.store(out_ptr1 + (r1_2 + 16*x0 + 512*r0_1), tmp27, None)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/hf/chfejqnvkatxfld5liiuazyyjy6fgrzy7ehocx5n45mf4aukraz4.py
# Topologically Sorted Source Nodes: [slice_2, scalar_tensor, le_1, where_1, input_58, rsqrt_1, unsqueeze_156, unsqueeze_157, unsqueeze_158, sum_3, sub_19, mul_62, sum_4, mul_67, unsqueeze_165, unsqueeze_166, unsqueeze_167, mul_68, mul_69, add_38], Original ATen: [aten.slice, aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add]
# Source node to ATen node mapping:
#   add_38 => add_38
#   input_58 => add_32
#   le_1 => le_1
#   mul_62 => mul_62
#   mul_67 => mul_67
#   mul_68 => mul_68
#   mul_69 => mul_69
#   rsqrt_1 => rsqrt_1
#   scalar_tensor => full_default
#   slice_2 => slice_2
#   sub_19 => sub_19
#   sum_3 => sum_3
#   sum_4 => sum_4
#   unsqueeze_156 => unsqueeze_156
#   unsqueeze_157 => unsqueeze_157
#   unsqueeze_158 => unsqueeze_158
#   unsqueeze_165 => unsqueeze_165
#   unsqueeze_166 => unsqueeze_166
#   unsqueeze_167 => unsqueeze_167
#   where_1 => where_1
# Graph fragment:
#   %relu_16 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0" = PlaceHolder[target=relu_16]
#   %getitem_3 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0" = PlaceHolder[target=getitem_3]
#   %avg_pool2d_1 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0" = PlaceHolder[target=avg_pool2d_1]
#   %primals_82 : Tensor "f32[88][1]npu:0" = PlaceHolder[target=primals_82]
#   %sum_4 : Tensor "f32[88][1]npu:0" = PlaceHolder[target=sum_4]
#   %primals_83 : Tensor "f32[88][1]npu:0" = PlaceHolder[target=primals_83]
#   %tangents_1 : Tensor "f32[128, 104, 4, 4][1664, 16, 4, 1]npu:0" = PlaceHolder[target=tangents_1]
#   %primals_84 : Tensor "f32[88][1]npu:0" = PlaceHolder[target=primals_84]
#   %slice_2 : Tensor "f32[128, 88, 4, 4][1664, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tangents_1, 1, 16, 104), kwargs = {})
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %le_1 : Tensor "b8[128, 88, 4, 4][1408, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_16, 0), kwargs = {})
#   %where_1 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_1, %full_default, %getitem_3), kwargs = {})
#   %add_32 : Tensor "f32[88][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_83, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[88][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_32,), kwargs = {})
#   %unsqueeze_156 : Tensor "f32[1, 88][88, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_82, 0), kwargs = {})
#   %unsqueeze_157 : Tensor "f32[1, 88, 1][88, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_156, 2), kwargs = {})
#   %unsqueeze_158 : Tensor "f32[1, 88, 1, 1][88, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_157, 3), kwargs = {})
#   %sum_3 : Tensor "f32[88][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_1, [0, 2, 3]), kwargs = {})
#   %sub_19 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%avg_pool2d_1, %unsqueeze_158), kwargs = {})
#   %mul_62 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_1, %sub_19), kwargs = {})
#   %sum_4 : Tensor "f32[88][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_62, [0, 2, 3]), kwargs = {})
#   %mul_67 : Tensor "f32[88][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_1, %primals_84), kwargs = {})
#   %unsqueeze_165 : Tensor "f32[1, 88][88, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_67, 0), kwargs = {})
#   %unsqueeze_166 : Tensor "f32[1, 88, 1][88, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_165, 2), kwargs = {})
#   %unsqueeze_167 : Tensor "f32[1, 88, 1, 1][88, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_166, 3), kwargs = {})
#   %mul_68 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_1, %unsqueeze_167), kwargs = {})
#   %mul_69 : Tensor "f32[88][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_4, %rsqrt_1), kwargs = {})
#   %add_38 : Tensor "f32[128, 88, 4, 4][1408, 16, 4, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_2, %mul_68), kwargs = {})
#   return %sum_3,%sum_4,%mul_69,%add_38
# SchedulerNodes: [SchedulerNode(name='op10'), SchedulerNode(name='op11'), SchedulerNode(name='op12'), SchedulerNode(name='op13')]

triton_per_fused__native_batch_norm_legit_no_tr_1 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_tr_1', '''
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

@triton_heuristics.persistent_reduction(
    size_hints={'x0': 88, 'r0_1': 128, 'r1_2': 16},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_tr_1', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 88), ('r0_1', 128), ('r1_2', 16)), 'low_dims': {2}, 'num_load': 8, 'num_store': 3, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_tr_1(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    R0_1BLOCK_SUB: tl.constexpr = 128
    r1_numel = r1_2_numel
    R1_2BLOCK_SUB: tl.constexpr = 16
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        r0_offset = 0
        r0_1_index_1d = r0_offset + base_r0_1
        r0_1 = r0_1_index_1d[:, None]
        r0_index = r0_1
        r1_offset = 0
        r1_2_index_1d = r1_offset + base_r1_2
        r1_2 = r1_2_index_1d[None, :]
        r1_index = r1_2
        roffset = r1_offset + r0_offset*r1_numel
        rindex = r1_index + r0_index*r1_numel
        tmp0 = tl.load(in_ptr0 + (r1_2 + 16*x0 + 1408*r0_1), None, eviction_policy='evict_first')
        tmp3 = tl.load(in_ptr1 + (r1_2 + 16*x0 + 1408*r0_1), None, eviction_policy='evict_first')
        tmp9 = tl.load(in_ptr2 + (r1_2 + 16*x0 + 1408*r0_1), None, eviction_policy='evict_first')
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        tmp1 = tl.full([1, 1], 0.0, tl.float32)
        tmp2 = tmp0 <= tmp1
        tmp4 = tl.where(tmp2, tmp1, tmp3)
        tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
        tmp7 = tl.reshape(tmp5, [RBLOCK])
        tmp8 = tl.sum(tmp7, 0)[None, None].to(tl.float32)
        tmp11 = tmp9 - tmp10
        tmp12 = tmp4 * tmp11
        tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
        tmp15 = tl.reshape(tmp13, [RBLOCK])
        tmp16 = tl.sum(tmp15, 0)[None, None].to(tl.float32)
        tl.store(out_ptr0 + (x0), tmp8, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp16 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
        r0_offset = 0
        r0_1_index_1d = r0_offset + base_r0_1
        r0_1 = r0_1_index_1d[:, None]
        r0_index = r0_1
        r1_offset = 0
        r1_2_index_1d = r1_offset + base_r1_2
        r1_2 = r1_2_index_1d[None, :]
        r1_index = r1_2
        roffset = r1_offset + r0_offset*r1_numel
        rindex = r1_index + r0_index*r1_numel
        tmp22 = tl.load(in_ptr5 + (256 + r1_2 + 16*x0 + 1664*r0_1), None, eviction_policy='evict_first')
        tmp23 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
        tmp26 = tl.load(in_ptr6 + (x0), None, eviction_policy='evict_last')
        tmp24 = tmp23 + tmp18
        tmp25 = libdevice.rsqrt(tmp24)
        tmp27 = tmp25 * tmp26
        tmp28 = tmp4 * tmp27
        tmp29 = tmp22 + tmp28
        tl.store(out_ptr1 + (r1_2 + 16*x0 + 1408*r0_1), tmp29, None)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/3g/c3gyfs3jtnzqokk34ualhlepwyfgpriroqtlrzdzvq3qnn4zrpog.py
# Topologically Sorted Source Nodes: [scalar_tensor, le_2, where_2, input_54, rsqrt_2, unsqueeze_168, unsqueeze_169, unsqueeze_170, sum_5, sub_20, mul_70, sum_6, mul_77], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward]
# Source node to ATen node mapping:
#   input_54 => add_30
#   le_2 => le_2
#   mul_70 => mul_70
#   mul_77 => mul_77
#   rsqrt_2 => rsqrt_2
#   scalar_tensor => full_default
#   sub_20 => sub_20
#   sum_5 => sum_5
#   sum_6 => sum_6
#   unsqueeze_168 => unsqueeze_168
#   unsqueeze_169 => unsqueeze_169
#   unsqueeze_170 => unsqueeze_170
#   where_2 => where_2
# Graph fragment:
#   %relu_15 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0" = PlaceHolder[target=relu_15]
#   %getitem_6 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0" = PlaceHolder[target=getitem_6]
#   %cat_6 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0" = PlaceHolder[target=cat_6]
#   %primals_77 : Tensor "f32[176][1]npu:0" = PlaceHolder[target=primals_77]
#   %sum_6 : Tensor "f32[176][1]npu:0" = PlaceHolder[target=sum_6]
#   %primals_78 : Tensor "f32[176][1]npu:0" = PlaceHolder[target=primals_78]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %le_2 : Tensor "b8[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_15, 0), kwargs = {})
#   %where_2 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_2, %full_default, %getitem_6), kwargs = {})
#   %add_30 : Tensor "f32[176][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_78, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[176][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_30,), kwargs = {})
#   %unsqueeze_168 : Tensor "f32[1, 176][176, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_77, 0), kwargs = {})
#   %unsqueeze_169 : Tensor "f32[1, 176, 1][176, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_168, 2), kwargs = {})
#   %unsqueeze_170 : Tensor "f32[1, 176, 1, 1][176, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_169, 3), kwargs = {})
#   %sum_5 : Tensor "f32[176][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_2, [0, 2, 3]), kwargs = {})
#   %sub_20 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_6, %unsqueeze_170), kwargs = {})
#   %mul_70 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_2, %sub_20), kwargs = {})
#   %sum_6 : Tensor "f32[176][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_70, [0, 2, 3]), kwargs = {})
#   %mul_77 : Tensor "f32[176][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_6, %rsqrt_2), kwargs = {})
#   return %sum_5,%sum_6,%mul_77
# SchedulerNodes: [SchedulerNode(name='op19'), SchedulerNode(name='op20'), SchedulerNode(name='op21')]

triton_red_fused__native_batch_norm_legit_no_tr_2 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_tr_2', '''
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

@triton_heuristics.reduction(
    size_hints={'x0': 176, 'r0_1': 128, 'r1_2': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_tr_2', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 176), ('r0_1', 128), ('r1_2', 64)), 'low_dims': {2}, 'num_load': 5, 'num_store': 2, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_tr_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK, R0_1BLOCK_SUB : tl.constexpr, R1_2BLOCK_SUB : tl.constexpr):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    r1_numel = r1_2_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    loops_r0_1 = (r0_1_numel + R0_1BLOCK_SUB - 1) // R0_1BLOCK_SUB
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    loops_r1_2 = (r1_2_numel + R1_2BLOCK_SUB - 1) // R1_2BLOCK_SUB
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        _tmp6 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        _tmp14 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp0 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 11264*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp3 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 11264*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp9 = tl.load(in_ptr2 + (r1_2 + 64*x0 + 11264*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp1 = tl.full([1, 1], 0.0, tl.float32)
                tmp2 = tmp0 <= tmp1
                tmp4 = tl.where(tmp2, tmp1, tmp3)
                tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp7 = _tmp6 + tmp5
                _tmp6 = tl.where(r0_1_mask & r1_2_mask, tmp7, _tmp6)
                tmp11 = tmp9 - tmp10
                tmp12 = tmp4 * tmp11
                tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp15 = _tmp14 + tmp13
                _tmp14 = tl.where(r0_1_mask & r1_2_mask, tmp15, _tmp14)
        tmp8 = tl.reshape(_tmp6, [RBLOCK])
        tmp6 = tl.sum(tmp8, 0)[None, None]
        tmp16 = tl.reshape(_tmp14, [RBLOCK])
        tmp14 = tl.sum(tmp16, 0)[None, None]
        tl.store(out_ptr0 + (x0), tmp6, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp14 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/4r/c4rw7p62tv3h3fdabs54pz7ppcuowmec7gpt3rf35q2mm3gycrrx.py
# Topologically Sorted Source Nodes: [scalar_tensor, le_2, where_2, input_54, rsqrt_2, mul_75, unsqueeze_177, unsqueeze_178, unsqueeze_179, mul_76, slice_3, convolution_backward_3], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.slice, aten.convolution_backward]
# Source node to ATen node mapping:
#   convolution_backward_3 => convolution_backward_3
#   input_54 => add_30
#   le_2 => le_2
#   mul_75 => mul_75
#   mul_76 => mul_76
#   rsqrt_2 => rsqrt_2
#   scalar_tensor => full_default
#   slice_3 => slice_3
#   unsqueeze_177 => unsqueeze_177
#   unsqueeze_178 => unsqueeze_178
#   unsqueeze_179 => unsqueeze_179
#   where_2 => where_2
# Graph fragment:
#   %relu_15 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0" = PlaceHolder[target=relu_15]
#   %getitem_6 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0" = PlaceHolder[target=getitem_6]
#   %primals_78 : Tensor "f32[176][1]npu:0" = PlaceHolder[target=primals_78]
#   %primals_79 : Tensor "f32[176][1]npu:0" = PlaceHolder[target=primals_79]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %le_2 : Tensor "b8[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_15, 0), kwargs = {})
#   %where_2 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_2, %full_default, %getitem_6), kwargs = {})
#   %add_30 : Tensor "f32[176][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_78, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[176][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_30,), kwargs = {})
#   %mul_75 : Tensor "f32[176][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_2, %primals_79), kwargs = {})
#   %unsqueeze_177 : Tensor "f32[1, 176][176, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_75, 0), kwargs = {})
#   %unsqueeze_178 : Tensor "f32[1, 176, 1][176, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_177, 2), kwargs = {})
#   %unsqueeze_179 : Tensor "f32[1, 176, 1, 1][176, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_178, 3), kwargs = {})
#   %mul_76 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_2, %unsqueeze_179), kwargs = {})
#   %slice_3 : Tensor "f32[128, 16, 8, 8][11264, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_76, 1, 0, 16), kwargs = {})
#   %convolution_backward_3 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%slice_3, %relu_14, %primals_76, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
#   return %buf22
# SchedulerNodes: [SchedulerNode(name='op22')]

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
    size_hints={'z0': 128, 'y1': 16, 'x2': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_tr_3', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 16), ('x2', 64)), 'low_dims': {2}, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_tr_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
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
            tmp3 = tl.load(in_ptr1 + (x2 + 64*y1 + 11264*z0), y1_mask & z0_mask)
            tmp5 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp9 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp1 = tl.full([1, 1, 1], 0.0, tl.float32)
            tmp2 = tmp0 <= tmp1
            tmp4 = tl.where(tmp2, tmp1, tmp3)
            tmp6 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp7 = tmp5 + tmp6
            tmp8 = libdevice.rsqrt(tmp7)
            tmp10 = tmp8 * tmp9
            tmp11 = tmp4 * tmp10
            tl.store(out_ptr0 + (x2 + 64*y1 + 1024*z0), tmp11, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/sv/csvnznmvkxykspvkd7sx2pr4epdwddlv6hxucma3obdm44azgxme.py
# Topologically Sorted Source Nodes: [scalar_tensor, le_3, where_3, input_50, rsqrt_3, unsqueeze_180, unsqueeze_181, unsqueeze_182, sum_7, sub_21, mul_78, sum_8, mul_83, unsqueeze_189, unsqueeze_190, unsqueeze_191, mul_84, mul_85, convolution_backward_4], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
# Source node to ATen node mapping:
#   convolution_backward_4 => convolution_backward_4
#   input_50 => add_28
#   le_3 => le_3
#   mul_78 => mul_78
#   mul_83 => mul_83
#   mul_84 => mul_84
#   mul_85 => mul_85
#   rsqrt_3 => rsqrt_3
#   scalar_tensor => full_default
#   sub_21 => sub_21
#   sum_7 => sum_7
#   sum_8 => sum_8
#   unsqueeze_180 => unsqueeze_180
#   unsqueeze_181 => unsqueeze_181
#   unsqueeze_182 => unsqueeze_182
#   unsqueeze_189 => unsqueeze_189
#   unsqueeze_190 => unsqueeze_190
#   unsqueeze_191 => unsqueeze_191
#   where_3 => where_3
# Graph fragment:
#   %relu_14 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0" = PlaceHolder[target=relu_14]
#   %getitem_9 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0" = PlaceHolder[target=getitem_9]
#   %convolution_13 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0" = PlaceHolder[target=convolution_13]
#   %primals_72 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_72]
#   %sum_8 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=sum_8]
#   %primals_73 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_73]
#   %primals_74 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_74]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %le_3 : Tensor "b8[128, 32, 8, 8][2048, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_14, 0), kwargs = {})
#   %where_3 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_3, %full_default, %getitem_9), kwargs = {})
#   %add_28 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_73, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[32][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
#   %unsqueeze_180 : Tensor "f32[1, 32][32, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_72, 0), kwargs = {})
#   %unsqueeze_181 : Tensor "f32[1, 32, 1][32, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_180, 2), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_181, 3), kwargs = {})
#   %sum_7 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_3, [0, 2, 3]), kwargs = {})
#   %sub_21 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_13, %unsqueeze_182), kwargs = {})
#   %mul_78 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_3, %sub_21), kwargs = {})
#   %sum_8 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_78, [0, 2, 3]), kwargs = {})
#   %mul_83 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_3, %primals_74), kwargs = {})
#   %unsqueeze_189 : Tensor "f32[1, 32][32, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_83, 0), kwargs = {})
#   %unsqueeze_190 : Tensor "f32[1, 32, 1][32, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_189, 2), kwargs = {})
#   %unsqueeze_191 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_190, 3), kwargs = {})
#   %mul_84 : Tensor "f32[128, 32, 8, 8][2048, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_3, %unsqueeze_191), kwargs = {})
#   %mul_85 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_8, %rsqrt_3), kwargs = {})
#   %convolution_backward_4 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_84, %relu_13, %primals_71, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
#   return %sum_7,%sum_8,%mul_85,%buf29
# SchedulerNodes: [SchedulerNode(name='op26'), SchedulerNode(name='op27'), SchedulerNode(name='op28'), SchedulerNode(name='op29')]

triton_red_fused__native_batch_norm_legit_no_tr_4 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_tr_4', '''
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

@triton_heuristics.reduction(
    size_hints={'x0': 32, 'r0_1': 128, 'r1_2': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_tr_4', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 32), ('r0_1', 128), ('r1_2', 64)), 'low_dims': {2}, 'num_load': 9, 'num_store': 3, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_tr_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK, R0_1BLOCK_SUB : tl.constexpr, R1_2BLOCK_SUB : tl.constexpr):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    r1_numel = r1_2_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    loops_r0_1 = (r0_1_numel + R0_1BLOCK_SUB - 1) // R0_1BLOCK_SUB
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    loops_r1_2 = (r1_2_numel + R1_2BLOCK_SUB - 1) // R1_2BLOCK_SUB
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        _tmp6 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        _tmp14 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp0 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 2048*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp3 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 2048*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp9 = tl.load(in_ptr2 + (r1_2 + 64*x0 + 2048*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp1 = tl.full([1, 1], 0.0, tl.float32)
                tmp2 = tmp0 <= tmp1
                tmp4 = tl.where(tmp2, tmp1, tmp3)
                tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp7 = _tmp6 + tmp5
                _tmp6 = tl.where(r0_1_mask & r1_2_mask, tmp7, _tmp6)
                tmp11 = tmp9 - tmp10
                tmp12 = tmp4 * tmp11
                tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp15 = _tmp14 + tmp13
                _tmp14 = tl.where(r0_1_mask & r1_2_mask, tmp15, _tmp14)
        tmp8 = tl.reshape(_tmp6, [RBLOCK])
        tmp6 = tl.sum(tmp8, 0)[None, None]
        tmp16 = tl.reshape(_tmp14, [RBLOCK])
        tmp14 = tl.sum(tmp16, 0)[None, None]
        tl.store(out_ptr0 + (x0), tmp6, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp14 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
        tmp27 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
        tmp30 = tl.load(in_ptr5 + (x0), None, eviction_policy='evict_last')
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp22 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 2048*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp25 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 2048*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp23 = tl.full([1, 1], 0.0, tl.float32)
                tmp24 = tmp22 <= tmp23
                tmp26 = tl.where(tmp24, tmp23, tmp25)
                tmp28 = tmp27 + tmp18
                tmp29 = libdevice.rsqrt(tmp28)
                tmp31 = tmp29 * tmp30
                tmp32 = tmp26 * tmp31
                tl.store(out_ptr1 + (r1_2 + 64*x0 + 2048*r0_1), tmp32, r0_1_mask & r1_2_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/gd/cgdtnqbnrkpkflcg3hot3frqnpwosw7taijmy67ijbcl6endocb4.py
# Topologically Sorted Source Nodes: [scalar_tensor, le_2, where_2, input_54, rsqrt_2, mul_75, unsqueeze_177, unsqueeze_178, unsqueeze_179, mul_76, slice_4, le_4, where_4, input_47, rsqrt_4, unsqueeze_192, unsqueeze_193, unsqueeze_194, sum_9, sub_22, mul_86, sum_10, mul_91, unsqueeze_201, unsqueeze_202, unsqueeze_203, mul_92, mul_93, add_42], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.slice, aten.add]
# Source node to ATen node mapping:
#   add_42 => add_42
#   input_47 => add_26
#   input_54 => add_30
#   le_2 => le_2
#   le_4 => le_4
#   mul_75 => mul_75
#   mul_76 => mul_76
#   mul_86 => mul_86
#   mul_91 => mul_91
#   mul_92 => mul_92
#   mul_93 => mul_93
#   rsqrt_2 => rsqrt_2
#   rsqrt_4 => rsqrt_4
#   scalar_tensor => full_default
#   slice_4 => slice_4
#   sub_22 => sub_22
#   sum_10 => sum_10
#   sum_9 => sum_9
#   unsqueeze_177 => unsqueeze_177
#   unsqueeze_178 => unsqueeze_178
#   unsqueeze_179 => unsqueeze_179
#   unsqueeze_192 => unsqueeze_192
#   unsqueeze_193 => unsqueeze_193
#   unsqueeze_194 => unsqueeze_194
#   unsqueeze_201 => unsqueeze_201
#   unsqueeze_202 => unsqueeze_202
#   unsqueeze_203 => unsqueeze_203
#   where_2 => where_2
#   where_4 => where_4
# Graph fragment:
#   %relu_13 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0" = PlaceHolder[target=relu_13]
#   %getitem_12 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0" = PlaceHolder[target=getitem_12]
#   %cat_5 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0" = PlaceHolder[target=cat_5]
#   %primals_67 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_67]
#   %sum_10 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=sum_10]
#   %primals_68 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_68]
#   %relu_15 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0" = PlaceHolder[target=relu_15]
#   %getitem_6 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0" = PlaceHolder[target=getitem_6]
#   %primals_78 : Tensor "f32[176][1]npu:0" = PlaceHolder[target=primals_78]
#   %primals_79 : Tensor "f32[176][1]npu:0" = PlaceHolder[target=primals_79]
#   %primals_69 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_69]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %le_2 : Tensor "b8[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_15, 0), kwargs = {})
#   %where_2 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_2, %full_default, %getitem_6), kwargs = {})
#   %add_30 : Tensor "f32[176][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_78, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[176][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_30,), kwargs = {})
#   %mul_75 : Tensor "f32[176][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_2, %primals_79), kwargs = {})
#   %unsqueeze_177 : Tensor "f32[1, 176][176, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_75, 0), kwargs = {})
#   %unsqueeze_178 : Tensor "f32[1, 176, 1][176, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_177, 2), kwargs = {})
#   %unsqueeze_179 : Tensor "f32[1, 176, 1, 1][176, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_178, 3), kwargs = {})
#   %mul_76 : Tensor "f32[128, 176, 8, 8][11264, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_2, %unsqueeze_179), kwargs = {})
#   %slice_4 : Tensor "f32[128, 160, 8, 8][11264, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_76, 1, 16, 176), kwargs = {})
#   %le_4 : Tensor "b8[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_13, 0), kwargs = {})
#   %where_4 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_4, %full_default, %getitem_12), kwargs = {})
#   %add_26 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_68, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[160][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_26,), kwargs = {})
#   %unsqueeze_192 : Tensor "f32[1, 160][160, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_67, 0), kwargs = {})
#   %unsqueeze_193 : Tensor "f32[1, 160, 1][160, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_192, 2), kwargs = {})
#   %unsqueeze_194 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_193, 3), kwargs = {})
#   %sum_9 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_4, [0, 2, 3]), kwargs = {})
#   %sub_22 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_5, %unsqueeze_194), kwargs = {})
#   %mul_86 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_4, %sub_22), kwargs = {})
#   %sum_10 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_86, [0, 2, 3]), kwargs = {})
#   %mul_91 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_4, %primals_69), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[1, 160][160, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_91, 0), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[1, 160, 1][160, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_201, 2), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, 3), kwargs = {})
#   %mul_92 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_4, %unsqueeze_203), kwargs = {})
#   %mul_93 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_10, %rsqrt_4), kwargs = {})
#   %add_42 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_4, %mul_92), kwargs = {})
#   return %sum_9,%sum_10,%mul_93,%add_42
# SchedulerNodes: [SchedulerNode(name='op33'), SchedulerNode(name='op34'), SchedulerNode(name='op35'), SchedulerNode(name='op36')]

triton_red_fused__native_batch_norm_legit_no_tr_5 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_tr_5', '''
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

@triton_heuristics.reduction(
    size_hints={'x0': 160, 'r0_1': 128, 'r1_2': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_tr_5', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 160), ('r0_1', 128), ('r1_2', 64)), 'low_dims': {2}, 'num_load': 13, 'num_store': 3, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_tr_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, out_ptr1, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK, R0_1BLOCK_SUB : tl.constexpr, R1_2BLOCK_SUB : tl.constexpr):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    r1_numel = r1_2_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    loops_r0_1 = (r0_1_numel + R0_1BLOCK_SUB - 1) // R0_1BLOCK_SUB
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    loops_r1_2 = (r1_2_numel + R1_2BLOCK_SUB - 1) // R1_2BLOCK_SUB
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        _tmp6 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        _tmp14 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp0 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 10240*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp3 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 10240*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp9 = tl.load(in_ptr2 + (r1_2 + 64*x0 + 10240*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp1 = tl.full([1, 1], 0.0, tl.float32)
                tmp2 = tmp0 <= tmp1
                tmp4 = tl.where(tmp2, tmp1, tmp3)
                tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp7 = _tmp6 + tmp5
                _tmp6 = tl.where(r0_1_mask & r1_2_mask, tmp7, _tmp6)
                tmp11 = tmp9 - tmp10
                tmp12 = tmp4 * tmp11
                tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp15 = _tmp14 + tmp13
                _tmp14 = tl.where(r0_1_mask & r1_2_mask, tmp15, _tmp14)
        tmp8 = tl.reshape(_tmp6, [RBLOCK])
        tmp6 = tl.sum(tmp8, 0)[None, None]
        tmp16 = tl.reshape(_tmp14, [RBLOCK])
        tmp14 = tl.sum(tmp16, 0)[None, None]
        tl.store(out_ptr0 + (x0), tmp6, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp14 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
        tmp27 = tl.load(in_ptr7 + (16 + x0), None, eviction_policy='evict_last')
        tmp30 = tl.load(in_ptr8 + (16 + x0), None, eviction_policy='evict_last')
        tmp37 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
        tmp40 = tl.load(in_ptr9 + (x0), None, eviction_policy='evict_last')
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp22 = tl.load(in_ptr5 + (1024 + r1_2 + 64*x0 + 11264*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp25 = tl.load(in_ptr6 + (1024 + r1_2 + 64*x0 + 11264*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp33 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 10240*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp35 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 10240*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp23 = tl.full([1, 1], 0.0, tl.float32)
                tmp24 = tmp22 <= tmp23
                tmp26 = tl.where(tmp24, tmp23, tmp25)
                tmp28 = tmp27 + tmp18
                tmp29 = libdevice.rsqrt(tmp28)
                tmp31 = tmp29 * tmp30
                tmp32 = tmp26 * tmp31
                tmp34 = tmp33 <= tmp23
                tmp36 = tl.where(tmp34, tmp23, tmp35)
                tmp38 = tmp37 + tmp18
                tmp39 = libdevice.rsqrt(tmp38)
                tmp41 = tmp39 * tmp40
                tmp42 = tmp36 * tmp41
                tmp43 = tmp32 + tmp42
                tl.store(out_ptr1 + (r1_2 + 64*x0 + 10240*r0_1), tmp43, r0_1_mask & r1_2_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/23/c23fp3t6kc7ktailmnsc65an62ve6kpvjxqqwhbn7bx7mdp2qjjp.py
# Topologically Sorted Source Nodes: [scalar_tensor, slice_6, le_6, where_6, input_40, rsqrt_6, unsqueeze_216, unsqueeze_217, unsqueeze_218, sum_13, sub_24, mul_102, sum_14, mul_107, unsqueeze_225, unsqueeze_226, unsqueeze_227, mul_108, mul_109, add_45], Original ATen: [aten.threshold_backward, aten.slice, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add]
# Source node to ATen node mapping:
#   add_45 => add_45
#   input_40 => add_22
#   le_6 => le_6
#   mul_102 => mul_102
#   mul_107 => mul_107
#   mul_108 => mul_108
#   mul_109 => mul_109
#   rsqrt_6 => rsqrt_6
#   scalar_tensor => full_default
#   slice_6 => slice_6
#   sub_24 => sub_24
#   sum_13 => sum_13
#   sum_14 => sum_14
#   unsqueeze_216 => unsqueeze_216
#   unsqueeze_217 => unsqueeze_217
#   unsqueeze_218 => unsqueeze_218
#   unsqueeze_225 => unsqueeze_225
#   unsqueeze_226 => unsqueeze_226
#   unsqueeze_227 => unsqueeze_227
#   where_6 => where_6
# Graph fragment:
#   %relu_11 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0" = PlaceHolder[target=relu_11]
#   %getitem_18 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0" = PlaceHolder[target=getitem_18]
#   %cat_4 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0" = PlaceHolder[target=cat_4]
#   %primals_57 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_57]
#   %sum_14 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=sum_14]
#   %primals_58 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_58]
#   %add_42 : Tensor "f32[128, 160, 8, 8][10240, 64, 8, 1]npu:0" = PlaceHolder[target=add_42]
#   %primals_59 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_59]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %slice_6 : Tensor "f32[128, 144, 8, 8][10240, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_42, 1, 16, 160), kwargs = {})
#   %le_6 : Tensor "b8[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_11, 0), kwargs = {})
#   %where_6 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_6, %full_default, %getitem_18), kwargs = {})
#   %add_22 : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_58, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[144][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_22,), kwargs = {})
#   %unsqueeze_216 : Tensor "f32[1, 144][144, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_57, 0), kwargs = {})
#   %unsqueeze_217 : Tensor "f32[1, 144, 1][144, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_216, 2), kwargs = {})
#   %unsqueeze_218 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_217, 3), kwargs = {})
#   %sum_13 : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_6, [0, 2, 3]), kwargs = {})
#   %sub_24 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_4, %unsqueeze_218), kwargs = {})
#   %mul_102 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_6, %sub_24), kwargs = {})
#   %sum_14 : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_102, [0, 2, 3]), kwargs = {})
#   %mul_107 : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_6, %primals_59), kwargs = {})
#   %unsqueeze_225 : Tensor "f32[1, 144][144, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_107, 0), kwargs = {})
#   %unsqueeze_226 : Tensor "f32[1, 144, 1][144, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_225, 2), kwargs = {})
#   %unsqueeze_227 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_226, 3), kwargs = {})
#   %mul_108 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_6, %unsqueeze_227), kwargs = {})
#   %mul_109 : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_14, %rsqrt_6), kwargs = {})
#   %add_45 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_6, %mul_108), kwargs = {})
#   return %sum_13,%sum_14,%mul_109,%add_45
# SchedulerNodes: [SchedulerNode(name='op47'), SchedulerNode(name='op48'), SchedulerNode(name='op49'), SchedulerNode(name='op50')]

triton_red_fused__native_batch_norm_legit_no_tr_6 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_tr_6', '''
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

@triton_heuristics.reduction(
    size_hints={'x0': 144, 'r0_1': 128, 'r1_2': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_tr_6', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 144), ('r0_1', 128), ('r1_2', 64)), 'low_dims': {2}, 'num_load': 10, 'num_store': 3, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_tr_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK, R0_1BLOCK_SUB : tl.constexpr, R1_2BLOCK_SUB : tl.constexpr):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    r1_numel = r1_2_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    loops_r0_1 = (r0_1_numel + R0_1BLOCK_SUB - 1) // R0_1BLOCK_SUB
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    loops_r1_2 = (r1_2_numel + R1_2BLOCK_SUB - 1) // R1_2BLOCK_SUB
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        _tmp6 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        _tmp14 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp0 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 9216*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp3 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 9216*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp9 = tl.load(in_ptr2 + (r1_2 + 64*x0 + 9216*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp1 = tl.full([1, 1], 0.0, tl.float32)
                tmp2 = tmp0 <= tmp1
                tmp4 = tl.where(tmp2, tmp1, tmp3)
                tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp7 = _tmp6 + tmp5
                _tmp6 = tl.where(r0_1_mask & r1_2_mask, tmp7, _tmp6)
                tmp11 = tmp9 - tmp10
                tmp12 = tmp4 * tmp11
                tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp15 = _tmp14 + tmp13
                _tmp14 = tl.where(r0_1_mask & r1_2_mask, tmp15, _tmp14)
        tmp8 = tl.reshape(_tmp6, [RBLOCK])
        tmp6 = tl.sum(tmp8, 0)[None, None]
        tmp16 = tl.reshape(_tmp14, [RBLOCK])
        tmp14 = tl.sum(tmp16, 0)[None, None]
        tl.store(out_ptr0 + (x0), tmp6, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp14 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
        tmp28 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
        tmp31 = tl.load(in_ptr6 + (x0), None, eviction_policy='evict_last')
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp22 = tl.load(in_ptr5 + (1024 + r1_2 + 64*x0 + 10240*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp23 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 9216*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp26 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 9216*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp24 = tl.full([1, 1], 0.0, tl.float32)
                tmp25 = tmp23 <= tmp24
                tmp27 = tl.where(tmp25, tmp24, tmp26)
                tmp29 = tmp28 + tmp18
                tmp30 = libdevice.rsqrt(tmp29)
                tmp32 = tmp30 * tmp31
                tmp33 = tmp27 * tmp32
                tmp34 = tmp22 + tmp33
                tl.store(out_ptr1 + (r1_2 + 64*x0 + 9216*r0_1), tmp34, r0_1_mask & r1_2_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/bd/cbdtomihvbdmv444vt3bqkzqtlkgncfwnjph7x7gwv5zlfummdaf.py
# Topologically Sorted Source Nodes: [scalar_tensor, slice_8, le_8, where_8, input_33, rsqrt_8, unsqueeze_240, unsqueeze_241, unsqueeze_242, sum_17, sub_26, mul_118, sum_18, mul_123, unsqueeze_249, unsqueeze_250, unsqueeze_251, mul_124, mul_125, add_48], Original ATen: [aten.threshold_backward, aten.slice, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add]
# Source node to ATen node mapping:
#   add_48 => add_48
#   input_33 => add_18
#   le_8 => le_8
#   mul_118 => mul_118
#   mul_123 => mul_123
#   mul_124 => mul_124
#   mul_125 => mul_125
#   rsqrt_8 => rsqrt_8
#   scalar_tensor => full_default
#   slice_8 => slice_8
#   sub_26 => sub_26
#   sum_17 => sum_17
#   sum_18 => sum_18
#   unsqueeze_240 => unsqueeze_240
#   unsqueeze_241 => unsqueeze_241
#   unsqueeze_242 => unsqueeze_242
#   unsqueeze_249 => unsqueeze_249
#   unsqueeze_250 => unsqueeze_250
#   unsqueeze_251 => unsqueeze_251
#   where_8 => where_8
# Graph fragment:
#   %relu_9 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0" = PlaceHolder[target=relu_9]
#   %getitem_24 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0" = PlaceHolder[target=getitem_24]
#   %cat_3 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0" = PlaceHolder[target=cat_3]
#   %primals_47 : Tensor "f32[128][1]npu:0" = PlaceHolder[target=primals_47]
#   %sum_18 : Tensor "f32[128][1]npu:0" = PlaceHolder[target=sum_18]
#   %primals_48 : Tensor "f32[128][1]npu:0" = PlaceHolder[target=primals_48]
#   %add_45 : Tensor "f32[128, 144, 8, 8][9216, 64, 8, 1]npu:0" = PlaceHolder[target=add_45]
#   %primals_49 : Tensor "f32[128][1]npu:0" = PlaceHolder[target=primals_49]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %slice_8 : Tensor "f32[128, 128, 8, 8][9216, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_45, 1, 16, 144), kwargs = {})
#   %le_8 : Tensor "b8[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_9, 0), kwargs = {})
#   %where_8 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_8, %full_default, %getitem_24), kwargs = {})
#   %add_18 : Tensor "f32[128][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_48, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[128][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_18,), kwargs = {})
#   %unsqueeze_240 : Tensor "f32[1, 128][128, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_47, 0), kwargs = {})
#   %unsqueeze_241 : Tensor "f32[1, 128, 1][128, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_240, 2), kwargs = {})
#   %unsqueeze_242 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_241, 3), kwargs = {})
#   %sum_17 : Tensor "f32[128][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_8, [0, 2, 3]), kwargs = {})
#   %sub_26 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_3, %unsqueeze_242), kwargs = {})
#   %mul_118 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_8, %sub_26), kwargs = {})
#   %sum_18 : Tensor "f32[128][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_118, [0, 2, 3]), kwargs = {})
#   %mul_123 : Tensor "f32[128][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_8, %primals_49), kwargs = {})
#   %unsqueeze_249 : Tensor "f32[1, 128][128, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_123, 0), kwargs = {})
#   %unsqueeze_250 : Tensor "f32[1, 128, 1][128, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_249, 2), kwargs = {})
#   %unsqueeze_251 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_250, 3), kwargs = {})
#   %mul_124 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_8, %unsqueeze_251), kwargs = {})
#   %mul_125 : Tensor "f32[128][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_18, %rsqrt_8), kwargs = {})
#   %add_48 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_8, %mul_124), kwargs = {})
#   return %sum_17,%sum_18,%mul_125,%add_48
# SchedulerNodes: [SchedulerNode(name='op61'), SchedulerNode(name='op62'), SchedulerNode(name='op63'), SchedulerNode(name='op64')]

triton_red_fused__native_batch_norm_legit_no_tr_7 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_tr_7', '''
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

@triton_heuristics.reduction(
    size_hints={'x0': 128, 'r0_1': 128, 'r1_2': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_tr_7', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 128), ('r0_1', 128), ('r1_2', 64)), 'low_dims': {2}, 'num_load': 10, 'num_store': 3, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_tr_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK, R0_1BLOCK_SUB : tl.constexpr, R1_2BLOCK_SUB : tl.constexpr):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    r1_numel = r1_2_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    loops_r0_1 = (r0_1_numel + R0_1BLOCK_SUB - 1) // R0_1BLOCK_SUB
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    loops_r1_2 = (r1_2_numel + R1_2BLOCK_SUB - 1) // R1_2BLOCK_SUB
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        _tmp6 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        _tmp14 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp0 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 8192*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp3 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 8192*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp9 = tl.load(in_ptr2 + (r1_2 + 64*x0 + 8192*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp1 = tl.full([1, 1], 0.0, tl.float32)
                tmp2 = tmp0 <= tmp1
                tmp4 = tl.where(tmp2, tmp1, tmp3)
                tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp7 = _tmp6 + tmp5
                _tmp6 = tl.where(r0_1_mask & r1_2_mask, tmp7, _tmp6)
                tmp11 = tmp9 - tmp10
                tmp12 = tmp4 * tmp11
                tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp15 = _tmp14 + tmp13
                _tmp14 = tl.where(r0_1_mask & r1_2_mask, tmp15, _tmp14)
        tmp8 = tl.reshape(_tmp6, [RBLOCK])
        tmp6 = tl.sum(tmp8, 0)[None, None]
        tmp16 = tl.reshape(_tmp14, [RBLOCK])
        tmp14 = tl.sum(tmp16, 0)[None, None]
        tl.store(out_ptr0 + (x0), tmp6, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp14 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
        tmp28 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
        tmp31 = tl.load(in_ptr6 + (x0), None, eviction_policy='evict_last')
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp22 = tl.load(in_ptr5 + (1024 + r1_2 + 64*x0 + 9216*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp23 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 8192*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp26 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 8192*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp24 = tl.full([1, 1], 0.0, tl.float32)
                tmp25 = tmp23 <= tmp24
                tmp27 = tl.where(tmp25, tmp24, tmp26)
                tmp29 = tmp28 + tmp18
                tmp30 = libdevice.rsqrt(tmp29)
                tmp32 = tmp30 * tmp31
                tmp33 = tmp27 * tmp32
                tmp34 = tmp22 + tmp33
                tl.store(out_ptr1 + (r1_2 + 64*x0 + 8192*r0_1), tmp34, r0_1_mask & r1_2_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/tn/ctnxjzqawvtmhdje3mbmt7apkg2z46t4isiob54bfffqhr2dpdgh.py
# Topologically Sorted Source Nodes: [scalar_tensor, slice_10, le_10, where_10, input_26, rsqrt_10, unsqueeze_264, unsqueeze_265, unsqueeze_266, sum_21, sub_28, mul_134, sum_22, mul_139, unsqueeze_273, unsqueeze_274, unsqueeze_275, mul_140, mul_141, add_51], Original ATen: [aten.threshold_backward, aten.slice, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add]
# Source node to ATen node mapping:
#   add_51 => add_51
#   input_26 => add_14
#   le_10 => le_10
#   mul_134 => mul_134
#   mul_139 => mul_139
#   mul_140 => mul_140
#   mul_141 => mul_141
#   rsqrt_10 => rsqrt_10
#   scalar_tensor => full_default
#   slice_10 => slice_10
#   sub_28 => sub_28
#   sum_21 => sum_21
#   sum_22 => sum_22
#   unsqueeze_264 => unsqueeze_264
#   unsqueeze_265 => unsqueeze_265
#   unsqueeze_266 => unsqueeze_266
#   unsqueeze_273 => unsqueeze_273
#   unsqueeze_274 => unsqueeze_274
#   unsqueeze_275 => unsqueeze_275
#   where_10 => where_10
# Graph fragment:
#   %relu_7 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0" = PlaceHolder[target=relu_7]
#   %getitem_30 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0" = PlaceHolder[target=getitem_30]
#   %cat_2 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0" = PlaceHolder[target=cat_2]
#   %primals_37 : Tensor "f32[112][1]npu:0" = PlaceHolder[target=primals_37]
#   %sum_22 : Tensor "f32[112][1]npu:0" = PlaceHolder[target=sum_22]
#   %primals_38 : Tensor "f32[112][1]npu:0" = PlaceHolder[target=primals_38]
#   %add_48 : Tensor "f32[128, 128, 8, 8][8192, 64, 8, 1]npu:0" = PlaceHolder[target=add_48]
#   %primals_39 : Tensor "f32[112][1]npu:0" = PlaceHolder[target=primals_39]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %slice_10 : Tensor "f32[128, 112, 8, 8][8192, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_48, 1, 16, 128), kwargs = {})
#   %le_10 : Tensor "b8[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_7, 0), kwargs = {})
#   %where_10 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_10, %full_default, %getitem_30), kwargs = {})
#   %add_14 : Tensor "f32[112][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_38, 1e-05), kwargs = {})
#   %rsqrt_10 : Tensor "f32[112][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_14,), kwargs = {})
#   %unsqueeze_264 : Tensor "f32[1, 112][112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_37, 0), kwargs = {})
#   %unsqueeze_265 : Tensor "f32[1, 112, 1][112, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_264, 2), kwargs = {})
#   %unsqueeze_266 : Tensor "f32[1, 112, 1, 1][112, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_265, 3), kwargs = {})
#   %sum_21 : Tensor "f32[112][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_10, [0, 2, 3]), kwargs = {})
#   %sub_28 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_2, %unsqueeze_266), kwargs = {})
#   %mul_134 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_10, %sub_28), kwargs = {})
#   %sum_22 : Tensor "f32[112][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_134, [0, 2, 3]), kwargs = {})
#   %mul_139 : Tensor "f32[112][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_10, %primals_39), kwargs = {})
#   %unsqueeze_273 : Tensor "f32[1, 112][112, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_139, 0), kwargs = {})
#   %unsqueeze_274 : Tensor "f32[1, 112, 1][112, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_273, 2), kwargs = {})
#   %unsqueeze_275 : Tensor "f32[1, 112, 1, 1][112, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_274, 3), kwargs = {})
#   %mul_140 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_10, %unsqueeze_275), kwargs = {})
#   %mul_141 : Tensor "f32[112][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_22, %rsqrt_10), kwargs = {})
#   %add_51 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_10, %mul_140), kwargs = {})
#   return %sum_21,%sum_22,%mul_141,%add_51
# SchedulerNodes: [SchedulerNode(name='op75'), SchedulerNode(name='op76'), SchedulerNode(name='op77'), SchedulerNode(name='op78')]

triton_red_fused__native_batch_norm_legit_no_tr_8 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_tr_8', '''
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

@triton_heuristics.reduction(
    size_hints={'x0': 112, 'r0_1': 128, 'r1_2': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_tr_8', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 112), ('r0_1', 128), ('r1_2', 64)), 'low_dims': {2}, 'num_load': 10, 'num_store': 3, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_tr_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK, R0_1BLOCK_SUB : tl.constexpr, R1_2BLOCK_SUB : tl.constexpr):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    r1_numel = r1_2_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    loops_r0_1 = (r0_1_numel + R0_1BLOCK_SUB - 1) // R0_1BLOCK_SUB
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    loops_r1_2 = (r1_2_numel + R1_2BLOCK_SUB - 1) // R1_2BLOCK_SUB
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        _tmp6 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        _tmp14 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp0 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 7168*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp3 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 7168*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp9 = tl.load(in_ptr2 + (r1_2 + 64*x0 + 7168*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp1 = tl.full([1, 1], 0.0, tl.float32)
                tmp2 = tmp0 <= tmp1
                tmp4 = tl.where(tmp2, tmp1, tmp3)
                tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp7 = _tmp6 + tmp5
                _tmp6 = tl.where(r0_1_mask & r1_2_mask, tmp7, _tmp6)
                tmp11 = tmp9 - tmp10
                tmp12 = tmp4 * tmp11
                tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp15 = _tmp14 + tmp13
                _tmp14 = tl.where(r0_1_mask & r1_2_mask, tmp15, _tmp14)
        tmp8 = tl.reshape(_tmp6, [RBLOCK])
        tmp6 = tl.sum(tmp8, 0)[None, None]
        tmp16 = tl.reshape(_tmp14, [RBLOCK])
        tmp14 = tl.sum(tmp16, 0)[None, None]
        tl.store(out_ptr0 + (x0), tmp6, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp14 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
        tmp28 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
        tmp31 = tl.load(in_ptr6 + (x0), None, eviction_policy='evict_last')
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp22 = tl.load(in_ptr5 + (1024 + r1_2 + 64*x0 + 8192*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp23 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 7168*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp26 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 7168*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp24 = tl.full([1, 1], 0.0, tl.float32)
                tmp25 = tmp23 <= tmp24
                tmp27 = tl.where(tmp25, tmp24, tmp26)
                tmp29 = tmp28 + tmp18
                tmp30 = libdevice.rsqrt(tmp29)
                tmp32 = tmp30 * tmp31
                tmp33 = tmp27 * tmp32
                tmp34 = tmp22 + tmp33
                tl.store(out_ptr1 + (r1_2 + 64*x0 + 7168*r0_1), tmp34, r0_1_mask & r1_2_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/6b/c6bxstrtkzm4tdmfpa6rtwiuj3t3ofdqoktzem2h4tqy3scptqv7.py
# Topologically Sorted Source Nodes: [scalar_tensor, slice_12, le_12, where_12, input_19, rsqrt_12, unsqueeze_288, unsqueeze_289, unsqueeze_290, sum_25, sub_30, mul_150, sum_26, mul_155, unsqueeze_297, unsqueeze_298, unsqueeze_299, mul_156, mul_157, add_54], Original ATen: [aten.threshold_backward, aten.slice, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add]
# Source node to ATen node mapping:
#   add_54 => add_54
#   input_19 => add_10
#   le_12 => le_12
#   mul_150 => mul_150
#   mul_155 => mul_155
#   mul_156 => mul_156
#   mul_157 => mul_157
#   rsqrt_12 => rsqrt_12
#   scalar_tensor => full_default
#   slice_12 => slice_12
#   sub_30 => sub_30
#   sum_25 => sum_25
#   sum_26 => sum_26
#   unsqueeze_288 => unsqueeze_288
#   unsqueeze_289 => unsqueeze_289
#   unsqueeze_290 => unsqueeze_290
#   unsqueeze_297 => unsqueeze_297
#   unsqueeze_298 => unsqueeze_298
#   unsqueeze_299 => unsqueeze_299
#   where_12 => where_12
# Graph fragment:
#   %relu_5 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0" = PlaceHolder[target=relu_5]
#   %getitem_36 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0" = PlaceHolder[target=getitem_36]
#   %cat_1 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0" = PlaceHolder[target=cat_1]
#   %primals_27 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_27]
#   %sum_26 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=sum_26]
#   %primals_28 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_28]
#   %add_51 : Tensor "f32[128, 112, 8, 8][7168, 64, 8, 1]npu:0" = PlaceHolder[target=add_51]
#   %primals_29 : Tensor "f32[96][1]npu:0" = PlaceHolder[target=primals_29]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %slice_12 : Tensor "f32[128, 96, 8, 8][7168, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_51, 1, 16, 112), kwargs = {})
#   %le_12 : Tensor "b8[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_5, 0), kwargs = {})
#   %where_12 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_12, %full_default, %getitem_36), kwargs = {})
#   %add_10 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_28, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[96][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %unsqueeze_288 : Tensor "f32[1, 96][96, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_27, 0), kwargs = {})
#   %unsqueeze_289 : Tensor "f32[1, 96, 1][96, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_288, 2), kwargs = {})
#   %unsqueeze_290 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_289, 3), kwargs = {})
#   %sum_25 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_12, [0, 2, 3]), kwargs = {})
#   %sub_30 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_1, %unsqueeze_290), kwargs = {})
#   %mul_150 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_12, %sub_30), kwargs = {})
#   %sum_26 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_150, [0, 2, 3]), kwargs = {})
#   %mul_155 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_12, %primals_29), kwargs = {})
#   %unsqueeze_297 : Tensor "f32[1, 96][96, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_155, 0), kwargs = {})
#   %unsqueeze_298 : Tensor "f32[1, 96, 1][96, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_297, 2), kwargs = {})
#   %unsqueeze_299 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_298, 3), kwargs = {})
#   %mul_156 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_12, %unsqueeze_299), kwargs = {})
#   %mul_157 : Tensor "f32[96][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_26, %rsqrt_12), kwargs = {})
#   %add_54 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_12, %mul_156), kwargs = {})
#   return %sum_25,%sum_26,%mul_157,%add_54
# SchedulerNodes: [SchedulerNode(name='op89'), SchedulerNode(name='op90'), SchedulerNode(name='op91'), SchedulerNode(name='op92')]

triton_red_fused__native_batch_norm_legit_no_tr_9 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_tr_9', '''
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

@triton_heuristics.reduction(
    size_hints={'x0': 96, 'r0_1': 128, 'r1_2': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_tr_9', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 96), ('r0_1', 128), ('r1_2', 64)), 'low_dims': {2}, 'num_load': 10, 'num_store': 3, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_tr_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK, R0_1BLOCK_SUB : tl.constexpr, R1_2BLOCK_SUB : tl.constexpr):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    r1_numel = r1_2_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    loops_r0_1 = (r0_1_numel + R0_1BLOCK_SUB - 1) // R0_1BLOCK_SUB
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    loops_r1_2 = (r1_2_numel + R1_2BLOCK_SUB - 1) // R1_2BLOCK_SUB
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        _tmp6 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        _tmp14 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp0 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 6144*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp3 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 6144*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp9 = tl.load(in_ptr2 + (r1_2 + 64*x0 + 6144*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp1 = tl.full([1, 1], 0.0, tl.float32)
                tmp2 = tmp0 <= tmp1
                tmp4 = tl.where(tmp2, tmp1, tmp3)
                tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp7 = _tmp6 + tmp5
                _tmp6 = tl.where(r0_1_mask & r1_2_mask, tmp7, _tmp6)
                tmp11 = tmp9 - tmp10
                tmp12 = tmp4 * tmp11
                tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp15 = _tmp14 + tmp13
                _tmp14 = tl.where(r0_1_mask & r1_2_mask, tmp15, _tmp14)
        tmp8 = tl.reshape(_tmp6, [RBLOCK])
        tmp6 = tl.sum(tmp8, 0)[None, None]
        tmp16 = tl.reshape(_tmp14, [RBLOCK])
        tmp14 = tl.sum(tmp16, 0)[None, None]
        tl.store(out_ptr0 + (x0), tmp6, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp14 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
        tmp28 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
        tmp31 = tl.load(in_ptr6 + (x0), None, eviction_policy='evict_last')
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp22 = tl.load(in_ptr5 + (1024 + r1_2 + 64*x0 + 7168*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp23 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 6144*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp26 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 6144*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp24 = tl.full([1, 1], 0.0, tl.float32)
                tmp25 = tmp23 <= tmp24
                tmp27 = tl.where(tmp25, tmp24, tmp26)
                tmp29 = tmp28 + tmp18
                tmp30 = libdevice.rsqrt(tmp29)
                tmp32 = tmp30 * tmp31
                tmp33 = tmp27 * tmp32
                tmp34 = tmp22 + tmp33
                tl.store(out_ptr1 + (r1_2 + 64*x0 + 6144*r0_1), tmp34, r0_1_mask & r1_2_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/s4/cs42nyqr4nkanpb5qqfqp7oqr4dfhpkuqyjmk3yndus223aa65mw.py
# Topologically Sorted Source Nodes: [scalar_tensor, slice_14, le_14, where_14, input_12, rsqrt_14, unsqueeze_312, unsqueeze_313, unsqueeze_314, sum_29, sub_32, mul_166, sum_30, mul_171, unsqueeze_321, unsqueeze_322, unsqueeze_323, mul_172, mul_173, add_57], Original ATen: [aten.threshold_backward, aten.slice, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add]
# Source node to ATen node mapping:
#   add_57 => add_57
#   input_12 => add_6
#   le_14 => le_14
#   mul_166 => mul_166
#   mul_171 => mul_171
#   mul_172 => mul_172
#   mul_173 => mul_173
#   rsqrt_14 => rsqrt_14
#   scalar_tensor => full_default
#   slice_14 => slice_14
#   sub_32 => sub_32
#   sum_29 => sum_29
#   sum_30 => sum_30
#   unsqueeze_312 => unsqueeze_312
#   unsqueeze_313 => unsqueeze_313
#   unsqueeze_314 => unsqueeze_314
#   unsqueeze_321 => unsqueeze_321
#   unsqueeze_322 => unsqueeze_322
#   unsqueeze_323 => unsqueeze_323
#   where_14 => where_14
# Graph fragment:
#   %relu_3 : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0" = PlaceHolder[target=relu_3]
#   %getitem_42 : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0" = PlaceHolder[target=getitem_42]
#   %avg_pool2d : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0" = PlaceHolder[target=avg_pool2d]
#   %primals_17 : Tensor "f32[80][1]npu:0" = PlaceHolder[target=primals_17]
#   %sum_30 : Tensor "f32[80][1]npu:0" = PlaceHolder[target=sum_30]
#   %primals_18 : Tensor "f32[80][1]npu:0" = PlaceHolder[target=primals_18]
#   %add_54 : Tensor "f32[128, 96, 8, 8][6144, 64, 8, 1]npu:0" = PlaceHolder[target=add_54]
#   %primals_19 : Tensor "f32[80][1]npu:0" = PlaceHolder[target=primals_19]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %slice_14 : Tensor "f32[128, 80, 8, 8][6144, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_54, 1, 16, 96), kwargs = {})
#   %le_14 : Tensor "b8[128, 80, 8, 8][5120, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_3, 0), kwargs = {})
#   %where_14 : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_14, %full_default, %getitem_42), kwargs = {})
#   %add_6 : Tensor "f32[80][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_18, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[80][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %unsqueeze_312 : Tensor "f32[1, 80][80, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_17, 0), kwargs = {})
#   %unsqueeze_313 : Tensor "f32[1, 80, 1][80, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_312, 2), kwargs = {})
#   %unsqueeze_314 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_313, 3), kwargs = {})
#   %sum_29 : Tensor "f32[80][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_14, [0, 2, 3]), kwargs = {})
#   %sub_32 : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%avg_pool2d, %unsqueeze_314), kwargs = {})
#   %mul_166 : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_14, %sub_32), kwargs = {})
#   %sum_30 : Tensor "f32[80][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_166, [0, 2, 3]), kwargs = {})
#   %mul_171 : Tensor "f32[80][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_14, %primals_19), kwargs = {})
#   %unsqueeze_321 : Tensor "f32[1, 80][80, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_171, 0), kwargs = {})
#   %unsqueeze_322 : Tensor "f32[1, 80, 1][80, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_321, 2), kwargs = {})
#   %unsqueeze_323 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_322, 3), kwargs = {})
#   %mul_172 : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_14, %unsqueeze_323), kwargs = {})
#   %mul_173 : Tensor "f32[80][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_30, %rsqrt_14), kwargs = {})
#   %add_57 : Tensor "f32[128, 80, 8, 8][5120, 64, 8, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_14, %mul_172), kwargs = {})
#   return %sum_29,%sum_30,%mul_173,%add_57
# SchedulerNodes: [SchedulerNode(name='op103'), SchedulerNode(name='op104'), SchedulerNode(name='op105'), SchedulerNode(name='op106')]

triton_red_fused__native_batch_norm_legit_no_t_10 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_t_10', '''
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

@triton_heuristics.reduction(
    size_hints={'x0': 80, 'r0_1': 128, 'r1_2': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_t_10', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 80), ('r0_1', 128), ('r1_2', 64)), 'low_dims': {2}, 'num_load': 10, 'num_store': 3, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_t_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK, R0_1BLOCK_SUB : tl.constexpr, R1_2BLOCK_SUB : tl.constexpr):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    r1_numel = r1_2_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    loops_r0_1 = (r0_1_numel + R0_1BLOCK_SUB - 1) // R0_1BLOCK_SUB
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    loops_r1_2 = (r1_2_numel + R1_2BLOCK_SUB - 1) // R1_2BLOCK_SUB
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        _tmp6 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        _tmp14 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp0 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 5120*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp3 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 5120*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp9 = tl.load(in_ptr2 + (r1_2 + 64*x0 + 5120*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp1 = tl.full([1, 1], 0.0, tl.float32)
                tmp2 = tmp0 <= tmp1
                tmp4 = tl.where(tmp2, tmp1, tmp3)
                tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp7 = _tmp6 + tmp5
                _tmp6 = tl.where(r0_1_mask & r1_2_mask, tmp7, _tmp6)
                tmp11 = tmp9 - tmp10
                tmp12 = tmp4 * tmp11
                tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp15 = _tmp14 + tmp13
                _tmp14 = tl.where(r0_1_mask & r1_2_mask, tmp15, _tmp14)
        tmp8 = tl.reshape(_tmp6, [RBLOCK])
        tmp6 = tl.sum(tmp8, 0)[None, None]
        tmp16 = tl.reshape(_tmp14, [RBLOCK])
        tmp14 = tl.sum(tmp16, 0)[None, None]
        tl.store(out_ptr0 + (x0), tmp6, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp14 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
        tmp28 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
        tmp31 = tl.load(in_ptr6 + (x0), None, eviction_policy='evict_last')
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp22 = tl.load(in_ptr5 + (1024 + r1_2 + 64*x0 + 6144*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp23 = tl.load(in_ptr0 + (r1_2 + 64*x0 + 5120*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp26 = tl.load(in_ptr1 + (r1_2 + 64*x0 + 5120*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp24 = tl.full([1, 1], 0.0, tl.float32)
                tmp25 = tmp23 <= tmp24
                tmp27 = tl.where(tmp25, tmp24, tmp26)
                tmp29 = tmp28 + tmp18
                tmp30 = libdevice.rsqrt(tmp29)
                tmp32 = tmp30 * tmp31
                tmp33 = tmp27 * tmp32
                tmp34 = tmp22 + tmp33
                tl.store(out_ptr1 + (r1_2 + 64*x0 + 5120*r0_1), tmp34, r0_1_mask & r1_2_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/kq/ckq2ciagcqe5ujrwgxodzgoc25h3k6xfu5c3iq7erxfffmi5buwn.py
# Topologically Sorted Source Nodes: [scalar_tensor, le_15, where_15, input_8, rsqrt_15, unsqueeze_324, unsqueeze_325, unsqueeze_326, sum_31, sub_33, mul_174, sum_32, mul_181], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward]
# Source node to ATen node mapping:
#   input_8 => add_4
#   le_15 => le_15
#   mul_174 => mul_174
#   mul_181 => mul_181
#   rsqrt_15 => rsqrt_15
#   scalar_tensor => full_default
#   sub_33 => sub_33
#   sum_31 => sum_31
#   sum_32 => sum_32
#   unsqueeze_324 => unsqueeze_324
#   unsqueeze_325 => unsqueeze_325
#   unsqueeze_326 => unsqueeze_326
#   where_15 => where_15
# Graph fragment:
#   %relu_2 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0" = PlaceHolder[target=relu_2]
#   %getitem_45 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0" = PlaceHolder[target=getitem_45]
#   %cat : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0" = PlaceHolder[target=cat]
#   %primals_12 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_12]
#   %sum_32 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=sum_32]
#   %primals_13 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_13]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %le_15 : Tensor "b8[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_2, 0), kwargs = {})
#   %where_15 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_15, %full_default, %getitem_45), kwargs = {})
#   %add_4 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_13, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[160][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %unsqueeze_324 : Tensor "f32[1, 160][160, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_12, 0), kwargs = {})
#   %unsqueeze_325 : Tensor "f32[1, 160, 1][160, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_324, 2), kwargs = {})
#   %unsqueeze_326 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_325, 3), kwargs = {})
#   %sum_31 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_15, [0, 2, 3]), kwargs = {})
#   %sub_33 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %unsqueeze_326), kwargs = {})
#   %mul_174 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_15, %sub_33), kwargs = {})
#   %sum_32 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_174, [0, 2, 3]), kwargs = {})
#   %mul_181 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_32, %rsqrt_15), kwargs = {})
#   return %sum_31,%sum_32,%mul_181
# SchedulerNodes: [SchedulerNode(name='op112'), SchedulerNode(name='op113'), SchedulerNode(name='op114')]

triton_red_fused__native_batch_norm_legit_no_t_11 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_t_11', '''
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

@triton_heuristics.reduction(
    size_hints={'x0': 160, 'r0_1': 128, 'r1_2': 256},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_t_11', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 160), ('r0_1', 128), ('r1_2', 256)), 'low_dims': {2}, 'num_load': 5, 'num_store': 2, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_t_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK, R0_1BLOCK_SUB : tl.constexpr, R1_2BLOCK_SUB : tl.constexpr):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    r1_numel = r1_2_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    loops_r0_1 = (r0_1_numel + R0_1BLOCK_SUB - 1) // R0_1BLOCK_SUB
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    loops_r1_2 = (r1_2_numel + R1_2BLOCK_SUB - 1) // R1_2BLOCK_SUB
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        _tmp6 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        _tmp14 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp0 = tl.load(in_ptr0 + (r1_2 + 256*x0 + 40960*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp3 = tl.load(in_ptr1 + (r1_2 + 256*x0 + 40960*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp9 = tl.load(in_ptr2 + (r1_2 + 256*x0 + 40960*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp1 = tl.full([1, 1], 0.0, tl.float32)
                tmp2 = tmp0 <= tmp1
                tmp4 = tl.where(tmp2, tmp1, tmp3)
                tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp7 = _tmp6 + tmp5
                _tmp6 = tl.where(r0_1_mask & r1_2_mask, tmp7, _tmp6)
                tmp11 = tmp9 - tmp10
                tmp12 = tmp4 * tmp11
                tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp15 = _tmp14 + tmp13
                _tmp14 = tl.where(r0_1_mask & r1_2_mask, tmp15, _tmp14)
        tmp8 = tl.reshape(_tmp6, [RBLOCK])
        tmp6 = tl.sum(tmp8, 0)[None, None]
        tmp16 = tl.reshape(_tmp14, [RBLOCK])
        tmp14 = tl.sum(tmp16, 0)[None, None]
        tl.store(out_ptr0 + (x0), tmp6, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp14 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/vn/cvn4ozzqwt2tu5q6urprgcuwhr6bbtktnpyvlafko6n3izqggaju.py
# Topologically Sorted Source Nodes: [scalar_tensor, le_15, where_15, input_8, rsqrt_15, mul_179, unsqueeze_333, unsqueeze_334, unsqueeze_335, mul_180, slice_15, convolution_backward_16], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.slice, aten.convolution_backward]
# Source node to ATen node mapping:
#   convolution_backward_16 => convolution_backward_16
#   input_8 => add_4
#   le_15 => le_15
#   mul_179 => mul_179
#   mul_180 => mul_180
#   rsqrt_15 => rsqrt_15
#   scalar_tensor => full_default
#   slice_15 => slice_15
#   unsqueeze_333 => unsqueeze_333
#   unsqueeze_334 => unsqueeze_334
#   unsqueeze_335 => unsqueeze_335
#   where_15 => where_15
# Graph fragment:
#   %relu_2 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0" = PlaceHolder[target=relu_2]
#   %getitem_45 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0" = PlaceHolder[target=getitem_45]
#   %primals_13 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_13]
#   %primals_14 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_14]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %le_15 : Tensor "b8[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_2, 0), kwargs = {})
#   %where_15 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_15, %full_default, %getitem_45), kwargs = {})
#   %add_4 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_13, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[160][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %mul_179 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_15, %primals_14), kwargs = {})
#   %unsqueeze_333 : Tensor "f32[1, 160][160, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_179, 0), kwargs = {})
#   %unsqueeze_334 : Tensor "f32[1, 160, 1][160, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_333, 2), kwargs = {})
#   %unsqueeze_335 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_334, 3), kwargs = {})
#   %mul_180 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_15, %unsqueeze_335), kwargs = {})
#   %slice_15 : Tensor "f32[128, 16, 16, 16][40960, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_180, 1, 0, 16), kwargs = {})
#   %convolution_backward_16 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%slice_15, %relu_1, %primals_11, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
#   return %buf115
# SchedulerNodes: [SchedulerNode(name='op115')]

triton_poi_fused__native_batch_norm_legit_no_t_12 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_t_12', '''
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
    size_hints={'z0': 128, 'y1': 16, 'x2': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'z0_numel': 'i32', 'y1_numel': 'i32', 'x2_numel': 'i32', 'Z0BLOCK': 'i32', 'Y1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_t_12', 'mutated_arg_names': [], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0, 1], 'tiling_axis': [0, 1, 2], 'no_loop_axis': [2], 'axis_names': ['z0', 'y1', 'x2'], 'axis_static_values': (('z0', 128), ('y1', 16), ('x2', 256)), 'low_dims': {2}, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Z0BLOCK', 'Y1BLOCK'), 'runtime_grid_axes': (('Z0BLOCK', 0), ('Y1BLOCK', 1)), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_t_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, z0_numel, y1_numel, x2_numel, Z0BLOCK, Y1BLOCK, Z0BLOCK_SUB : tl.constexpr, Y1BLOCK_SUB : tl.constexpr):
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
            tmp3 = tl.load(in_ptr1 + (x2 + 256*y1 + 40960*z0), y1_mask & z0_mask)
            tmp5 = tl.load(in_ptr2 + (y1), y1_mask, eviction_policy='evict_last')
            tmp9 = tl.load(in_ptr3 + (y1), y1_mask, eviction_policy='evict_last')
            tmp1 = tl.full([1, 1, 1], 0.0, tl.float32)
            tmp2 = tmp0 <= tmp1
            tmp4 = tl.where(tmp2, tmp1, tmp3)
            tmp6 = tl.full([1, 1, 1], 1e-05, tl.float32)
            tmp7 = tmp5 + tmp6
            tmp8 = libdevice.rsqrt(tmp7)
            tmp10 = tmp8 * tmp9
            tmp11 = tmp4 * tmp10
            tl.store(out_ptr0 + (x2 + 256*y1 + 4096*z0), tmp11, y1_mask & z0_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/qp/cqpxyzsoyzsktwtbbqkzli77nvbdel7ub3da7dyinyh4u3x6favd.py
# Topologically Sorted Source Nodes: [scalar_tensor, le_16, where_16, input_4, rsqrt_16, unsqueeze_336, unsqueeze_337, unsqueeze_338, sum_33, sub_34, mul_182, sum_34, mul_187, unsqueeze_345, unsqueeze_346, unsqueeze_347, mul_188, mul_189, convolution_backward_17], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
# Source node to ATen node mapping:
#   convolution_backward_17 => convolution_backward_17
#   input_4 => add_2
#   le_16 => le_16
#   mul_182 => mul_182
#   mul_187 => mul_187
#   mul_188 => mul_188
#   mul_189 => mul_189
#   rsqrt_16 => rsqrt_16
#   scalar_tensor => full_default
#   sub_34 => sub_34
#   sum_33 => sum_33
#   sum_34 => sum_34
#   unsqueeze_336 => unsqueeze_336
#   unsqueeze_337 => unsqueeze_337
#   unsqueeze_338 => unsqueeze_338
#   unsqueeze_345 => unsqueeze_345
#   unsqueeze_346 => unsqueeze_346
#   unsqueeze_347 => unsqueeze_347
#   where_16 => where_16
# Graph fragment:
#   %relu_1 : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0" = PlaceHolder[target=relu_1]
#   %getitem_48 : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0" = PlaceHolder[target=getitem_48]
#   %convolution : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0" = PlaceHolder[target=convolution]
#   %primals_7 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_7]
#   %sum_34 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=sum_34]
#   %primals_8 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_8]
#   %primals_9 : Tensor "f32[32][1]npu:0" = PlaceHolder[target=primals_9]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %le_16 : Tensor "b8[128, 32, 16, 16][8192, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_1, 0), kwargs = {})
#   %where_16 : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_16, %full_default, %getitem_48), kwargs = {})
#   %add_2 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_8, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[32][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %unsqueeze_336 : Tensor "f32[1, 32][32, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_7, 0), kwargs = {})
#   %unsqueeze_337 : Tensor "f32[1, 32, 1][32, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_336, 2), kwargs = {})
#   %unsqueeze_338 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_337, 3), kwargs = {})
#   %sum_33 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_16, [0, 2, 3]), kwargs = {})
#   %sub_34 : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_338), kwargs = {})
#   %mul_182 : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_16, %sub_34), kwargs = {})
#   %sum_34 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_182, [0, 2, 3]), kwargs = {})
#   %mul_187 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_16, %primals_9), kwargs = {})
#   %unsqueeze_345 : Tensor "f32[1, 32][32, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_187, 0), kwargs = {})
#   %unsqueeze_346 : Tensor "f32[1, 32, 1][32, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_345, 2), kwargs = {})
#   %unsqueeze_347 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_346, 3), kwargs = {})
#   %mul_188 : Tensor "f32[128, 32, 16, 16][8192, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_16, %unsqueeze_347), kwargs = {})
#   %mul_189 : Tensor "f32[32][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_34, %rsqrt_16), kwargs = {})
#   %convolution_backward_17 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%mul_188, %relu, %primals_6, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]), kwargs = {})
#   return %sum_33,%sum_34,%mul_189,%buf122
# SchedulerNodes: [SchedulerNode(name='op119'), SchedulerNode(name='op120'), SchedulerNode(name='op121'), SchedulerNode(name='op122')]

triton_red_fused__native_batch_norm_legit_no_t_13 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_t_13', '''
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

@triton_heuristics.reduction(
    size_hints={'x0': 32, 'r0_1': 128, 'r1_2': 256},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_t_13', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 32), ('r0_1', 128), ('r1_2', 256)), 'low_dims': {2}, 'num_load': 9, 'num_store': 3, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_t_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK, R0_1BLOCK_SUB : tl.constexpr, R1_2BLOCK_SUB : tl.constexpr):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    r1_numel = r1_2_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    loops_r0_1 = (r0_1_numel + R0_1BLOCK_SUB - 1) // R0_1BLOCK_SUB
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    loops_r1_2 = (r1_2_numel + R1_2BLOCK_SUB - 1) // R1_2BLOCK_SUB
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        _tmp6 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        _tmp14 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp0 = tl.load(in_ptr0 + (r1_2 + 256*x0 + 8192*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp3 = tl.load(in_ptr1 + (r1_2 + 256*x0 + 8192*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp9 = tl.load(in_ptr2 + (r1_2 + 256*x0 + 8192*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp1 = tl.full([1, 1], 0.0, tl.float32)
                tmp2 = tmp0 <= tmp1
                tmp4 = tl.where(tmp2, tmp1, tmp3)
                tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp7 = _tmp6 + tmp5
                _tmp6 = tl.where(r0_1_mask & r1_2_mask, tmp7, _tmp6)
                tmp11 = tmp9 - tmp10
                tmp12 = tmp4 * tmp11
                tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp15 = _tmp14 + tmp13
                _tmp14 = tl.where(r0_1_mask & r1_2_mask, tmp15, _tmp14)
        tmp8 = tl.reshape(_tmp6, [RBLOCK])
        tmp6 = tl.sum(tmp8, 0)[None, None]
        tmp16 = tl.reshape(_tmp14, [RBLOCK])
        tmp14 = tl.sum(tmp16, 0)[None, None]
        tl.store(out_ptr0 + (x0), tmp6, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp14 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
        tmp27 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
        tmp30 = tl.load(in_ptr5 + (x0), None, eviction_policy='evict_last')
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp22 = tl.load(in_ptr0 + (r1_2 + 256*x0 + 8192*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp25 = tl.load(in_ptr1 + (r1_2 + 256*x0 + 8192*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp23 = tl.full([1, 1], 0.0, tl.float32)
                tmp24 = tmp22 <= tmp23
                tmp26 = tl.where(tmp24, tmp23, tmp25)
                tmp28 = tmp27 + tmp18
                tmp29 = libdevice.rsqrt(tmp28)
                tmp31 = tmp29 * tmp30
                tmp32 = tmp26 * tmp31
                tl.store(out_ptr1 + (r1_2 + 256*x0 + 8192*r0_1), tmp32, r0_1_mask & r1_2_mask)
''', device_str='npu')


# kernel path: /home/l30023782/PTA_210/index-codegen-v5-scheduler-a5-20261207.xNGgr6Ng/results/densenet/inductor-cache/tmp7ay5ftqy/26/c26mvy323f5ua6tvyf6hmse5rt6cdue2nlmrxakc54gytkwowhmg.py
# Topologically Sorted Source Nodes: [scalar_tensor, le_15, where_15, input_8, rsqrt_15, mul_179, unsqueeze_333, unsqueeze_334, unsqueeze_335, mul_180, slice_16, le_17, where_17, input_1, rsqrt_17, unsqueeze_348, unsqueeze_349, unsqueeze_350, sum_35, sub_35, mul_190, sum_36, mul_195, unsqueeze_357, unsqueeze_358, unsqueeze_359, mul_196, mul_197, add_61], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.slice, aten.add]
# Source node to ATen node mapping:
#   add_61 => add_61
#   input_1 => add
#   input_8 => add_4
#   le_15 => le_15
#   le_17 => le_17
#   mul_179 => mul_179
#   mul_180 => mul_180
#   mul_190 => mul_190
#   mul_195 => mul_195
#   mul_196 => mul_196
#   mul_197 => mul_197
#   rsqrt_15 => rsqrt_15
#   rsqrt_17 => rsqrt_17
#   scalar_tensor => full_default
#   slice_16 => slice_16
#   sub_35 => sub_35
#   sum_35 => sum_35
#   sum_36 => sum_36
#   unsqueeze_333 => unsqueeze_333
#   unsqueeze_334 => unsqueeze_334
#   unsqueeze_335 => unsqueeze_335
#   unsqueeze_348 => unsqueeze_348
#   unsqueeze_349 => unsqueeze_349
#   unsqueeze_350 => unsqueeze_350
#   unsqueeze_357 => unsqueeze_357
#   unsqueeze_358 => unsqueeze_358
#   unsqueeze_359 => unsqueeze_359
#   where_15 => where_15
#   where_17 => where_17
# Graph fragment:
#   %relu : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0" = PlaceHolder[target=relu]
#   %getitem_51 : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0" = PlaceHolder[target=getitem_51]
#   %primals_1 : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0" = PlaceHolder[target=primals_1]
#   %primals_2 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_2]
#   %sum_36 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=sum_36]
#   %primals_3 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_3]
#   %relu_2 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0" = PlaceHolder[target=relu_2]
#   %getitem_45 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0" = PlaceHolder[target=getitem_45]
#   %primals_13 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_13]
#   %primals_14 : Tensor "f32[160][1]npu:0" = PlaceHolder[target=primals_14]
#   %primals_4 : Tensor "f32[144][1]npu:0" = PlaceHolder[target=primals_4]
#   %full_default : Tensor "f32[][]npu:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %le_15 : Tensor "b8[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_2, 0), kwargs = {})
#   %where_15 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_15, %full_default, %getitem_45), kwargs = {})
#   %add_4 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_13, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[160][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %mul_179 : Tensor "f32[160][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_15, %primals_14), kwargs = {})
#   %unsqueeze_333 : Tensor "f32[1, 160][160, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_179, 0), kwargs = {})
#   %unsqueeze_334 : Tensor "f32[1, 160, 1][160, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_333, 2), kwargs = {})
#   %unsqueeze_335 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_334, 3), kwargs = {})
#   %mul_180 : Tensor "f32[128, 160, 16, 16][40960, 256, 16, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_15, %unsqueeze_335), kwargs = {})
#   %slice_16 : Tensor "f32[128, 144, 16, 16][40960, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_180, 1, 16, 160), kwargs = {})
#   %le_17 : Tensor "b8[128, 144, 16, 16][36864, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {})
#   %where_17 : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%le_17, %full_default, %getitem_51), kwargs = {})
#   %add : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_3, 1e-05), kwargs = {})
#   %rsqrt_17 : Tensor "f32[144][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %unsqueeze_348 : Tensor "f32[1, 144][144, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_2, 0), kwargs = {})
#   %unsqueeze_349 : Tensor "f32[1, 144, 1][144, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_348, 2), kwargs = {})
#   %unsqueeze_350 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_349, 3), kwargs = {})
#   %sum_35 : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_17, [0, 2, 3]), kwargs = {})
#   %sub_35 : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %unsqueeze_350), kwargs = {})
#   %mul_190 : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_17, %sub_35), kwargs = {})
#   %sum_36 : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_190, [0, 2, 3]), kwargs = {})
#   %mul_195 : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%rsqrt_17, %primals_4), kwargs = {})
#   %unsqueeze_357 : Tensor "f32[1, 144][144, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_195, 0), kwargs = {})
#   %unsqueeze_358 : Tensor "f32[1, 144, 1][144, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_357, 2), kwargs = {})
#   %unsqueeze_359 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_358, 3), kwargs = {})
#   %mul_196 : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_17, %unsqueeze_359), kwargs = {})
#   %mul_197 : Tensor "f32[144][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_36, %rsqrt_17), kwargs = {})
#   %add_61 : Tensor "f32[128, 144, 16, 16][36864, 256, 16, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_16, %mul_196), kwargs = {})
#   return %sum_35,%sum_36,%mul_197,%add_61
# SchedulerNodes: [SchedulerNode(name='op126'), SchedulerNode(name='op127'), SchedulerNode(name='op128'), SchedulerNode(name='op129')]

triton_red_fused__native_batch_norm_legit_no_t_14 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_t_14', '''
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

@triton_heuristics.reduction(
    size_hints={'x0': 144, 'r0_1': 128, 'r1_2': 256},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r0_1_numel': 'i32', 'r1_2_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_t_14', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': '69853C5E0DD8999FF51057D941D8090F7AC32121E4868203D0157F507B3CB3CE', 'split_axis': [0], 'tiling_axis': [1, 2], 'no_loop_axis': [], 'axis_names': ['x0', 'r0_1', 'r1_2'], 'axis_static_values': (('x0', 144), ('r0_1', 128), ('r1_2', 256)), 'low_dims': {2}, 'num_load': 13, 'num_store': 3, 'num_reduction': 2, 'atomic_add_found': False, 'numof_reduction_axis': 2, 'split_axis_dtype': torch.float32, 'dual_reduction': True, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'runtime_grid_axes': (('X0BLOCK', 0),), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_t_14(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, out_ptr1, x0_numel, r0_1_numel, r1_2_numel, X0BLOCK, R0_1BLOCK_SUB : tl.constexpr, R1_2BLOCK_SUB : tl.constexpr):
    xnumel = x0_numel
    r0_numel = r0_1_numel
    r1_numel = r1_2_numel
    rnumel = r0_numel * r1_numel
    RBLOCK: tl.constexpr = R0_1BLOCK_SUB*R1_2BLOCK_SUB
    x0_offset = tl.program_id(0) * X0BLOCK
    base_r0_1= tl.arange(0, R0_1BLOCK_SUB)
    loops_r0_1 = (r0_1_numel + R0_1BLOCK_SUB - 1) // R0_1BLOCK_SUB
    base_r1_2= tl.arange(0, R1_2BLOCK_SUB)
    loops_r1_2 = (r1_2_numel + R1_2BLOCK_SUB - 1) // R1_2BLOCK_SUB
    for scalar_x0 in range(x0_offset, min(x0_offset + X0BLOCK, x0_numel)):
        x0 = tl.full([1, 1], scalar_x0, tl.int32)
        xindex = x0
        xoffset = scalar_x0
        _tmp6 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
        _tmp14 = tl.full([R0_1BLOCK_SUB, R1_2BLOCK_SUB], 0, tl.float32)
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp0 = tl.load(in_ptr0 + (r1_2 + 256*x0 + 36864*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp3 = tl.load(in_ptr1 + (r1_2 + 256*x0 + 36864*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_last', other=0.0)
                tmp9 = tl.load(in_ptr2 + (r1_2 + 256*x0 + 36864*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp1 = tl.full([1, 1], 0.0, tl.float32)
                tmp2 = tmp0 <= tmp1
                tmp4 = tl.where(tmp2, tmp1, tmp3)
                tmp5 = tl.broadcast_to(tmp4, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp7 = _tmp6 + tmp5
                _tmp6 = tl.where(r0_1_mask & r1_2_mask, tmp7, _tmp6)
                tmp11 = tmp9 - tmp10
                tmp12 = tmp4 * tmp11
                tmp13 = tl.broadcast_to(tmp12, [R0_1BLOCK_SUB, R1_2BLOCK_SUB])
                tmp15 = _tmp14 + tmp13
                _tmp14 = tl.where(r0_1_mask & r1_2_mask, tmp15, _tmp14)
        tmp8 = tl.reshape(_tmp6, [RBLOCK])
        tmp6 = tl.sum(tmp8, 0)[None, None]
        tmp16 = tl.reshape(_tmp14, [RBLOCK])
        tmp14 = tl.sum(tmp16, 0)[None, None]
        tl.store(out_ptr0 + (x0), tmp6, None)
        tmp17 = tl.load(in_ptr4 + (x0), None)
        tmp18 = tl.full([1, 1], 1e-05, tl.float32)
        tmp19 = tmp17 + tmp18
        tmp20 = libdevice.rsqrt(tmp19)
        tmp21 = tmp14 * tmp20
        tl.store(in_out_ptr0 + (x0), tmp21, None)
        tmp27 = tl.load(in_ptr7 + (16 + x0), None, eviction_policy='evict_last')
        tmp30 = tl.load(in_ptr8 + (16 + x0), None, eviction_policy='evict_last')
        tmp37 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
        tmp40 = tl.load(in_ptr9 + (x0), None, eviction_policy='evict_last')
        for loop_r0_1 in range(loops_r0_1):
            r0_offset = loop_r0_1 * R0_1BLOCK_SUB
            r0_1_index_1d = r0_offset + base_r0_1
            r0_1 = r0_1_index_1d[:, None]
            r0_index = r0_1
            r0_1_mask_1d = r0_1_index_1d < r0_1_numel
            r0_1_mask = r0_1_mask_1d[:, None]
            for loop_r1_2 in range(loops_r1_2):
                r1_offset = loop_r1_2 * R1_2BLOCK_SUB
                r1_2_index_1d = r1_offset + base_r1_2
                r1_2 = r1_2_index_1d[None, :]
                r1_index = r1_2
                r1_2_mask_1d = r1_2_index_1d < r1_2_numel
                r1_2_mask = r1_2_mask_1d[None, :]
                roffset = r1_offset + r0_offset*r1_numel
                rindex = r1_index + r0_index*r1_numel
                tmp22 = tl.load(in_ptr5 + (4096 + r1_2 + 256*x0 + 40960*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp25 = tl.load(in_ptr6 + (4096 + r1_2 + 256*x0 + 40960*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp33 = tl.load(in_ptr0 + (r1_2 + 256*x0 + 36864*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp35 = tl.load(in_ptr1 + (r1_2 + 256*x0 + 36864*r0_1), r0_1_mask & r1_2_mask, eviction_policy='evict_first', other=0.0)
                tmp23 = tl.full([1, 1], 0.0, tl.float32)
                tmp24 = tmp22 <= tmp23
                tmp26 = tl.where(tmp24, tmp23, tmp25)
                tmp28 = tmp27 + tmp18
                tmp29 = libdevice.rsqrt(tmp28)
                tmp31 = tmp29 * tmp30
                tmp32 = tmp26 * tmp31
                tmp34 = tmp33 <= tmp23
                tmp36 = tl.where(tmp34, tmp23, tmp35)
                tmp38 = tmp37 + tmp18
                tmp39 = libdevice.rsqrt(tmp38)
                tmp41 = tmp39 * tmp40
                tmp42 = tmp36 * tmp41
                tmp43 = tmp32 + tmp42
                tl.store(out_ptr1 + (r1_2 + 256*x0 + 36864*r0_1), tmp43, r0_1_mask & r1_2_mask)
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
        primals_1, primals_2, primals_3, primals_4, primals_6, primals_7, primals_8, primals_9, primals_11, primals_12, primals_13, primals_14, primals_16, primals_17, primals_18, primals_19, primals_21, primals_22, primals_23, primals_24, primals_26, primals_27, primals_28, primals_29, primals_31, primals_32, primals_33, primals_34, primals_36, primals_37, primals_38, primals_39, primals_41, primals_42, primals_43, primals_44, primals_46, primals_47, primals_48, primals_49, primals_51, primals_52, primals_53, primals_54, primals_56, primals_57, primals_58, primals_59, primals_61, primals_62, primals_63, primals_64, primals_66, primals_67, primals_68, primals_69, primals_71, primals_72, primals_73, primals_74, primals_76, primals_77, primals_78, primals_79, primals_81, primals_82, primals_83, primals_84, primals_86, primals_87, primals_88, primals_89, primals_91, relu, convolution, relu_1, cat, relu_2, convolution_2, avg_pool2d, relu_3, convolution_3, relu_4, cat_1, relu_5, convolution_5, relu_6, cat_2, relu_7, convolution_7, relu_8, cat_3, relu_9, convolution_9, relu_10, cat_4, relu_11, convolution_11, relu_12, cat_5, relu_13, convolution_13, relu_14, cat_6, relu_15, convolution_15, avg_pool2d_1, relu_16, convolution_16, relu_17, tangents_1 = args
        args.clear()
        with torch.npu.utils.device(0):
            torch.npu.set_device(0)
            tangents_1 = copy_if_misaligned(tangents_1)
            # Topologically Sorted Source Nodes: [slice_1, convolution_backward], Original ATen: [aten.slice, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:1
            buf0 = torch.ops.aten.convolution_backward.default(reinterpret_tensor(tangents_1, (128, 16, 4, 4), (1664, 16, 4, 1), 0), relu_17, primals_91, [0], (1, 1), (1, 1), (1, 1), False, (0, 0), 1, [True, True, False])
            del primals_91
            buf1 = buf0[0]
            assert_size_stride(buf1, (128, 32, 4, 4), (512, 16, 4, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf1, 16, 'torch.ops.aten.convolution_backward.default')
            buf2 = buf0[1]
            assert_size_stride(buf2, (16, 32, 3, 3), (288, 9, 3, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf2, 16, 'torch.ops.aten.convolution_backward.default')
            del buf0
            buf3 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf4 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf5 = buf4; del buf4  # reuse
            buf6 = empty_strided_npu((128, 32, 4, 4), (512, 16, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [le, scalar_tensor, where, input_61, rsqrt, unsqueeze_144, unsqueeze_145, unsqueeze_146, sum_1, sub_18, mul_54, sum_2, mul_59, unsqueeze_153, unsqueeze_154, unsqueeze_155, mul_60, mul_61, convolution_backward_1], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] triton_per_fused__native_batch_norm_legit_no_tr_0:2
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_tr_0.run(buf5, relu_17, buf1, convolution_16, primals_87, primals_88, primals_89, buf3, buf6, 32, 128, 16, stream=raw_stream0)
            del buf1
            del convolution_16
            del primals_87
            del primals_88
            del primals_89
            del relu_17
            # Topologically Sorted Source Nodes: [le, scalar_tensor, where, input_61, rsqrt, mul_59, unsqueeze_153, unsqueeze_154, unsqueeze_155, mul_60, convolution_backward_1], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:3
            buf7 = torch.ops.aten.convolution_backward.default(buf6, relu_16, primals_86, [0], (1, 1), (0, 0), (1, 1), False, (0, 0), 1, [True, True, False])
            del buf6
            del primals_86
            buf8 = buf7[0]
            assert_size_stride(buf8, (128, 88, 4, 4), (1408, 16, 4, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf8, 16, 'torch.ops.aten.convolution_backward.default')
            buf9 = buf7[1]
            assert_size_stride(buf9, (32, 88, 1, 1), (88, 1, 1, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf9, 16, 'torch.ops.aten.convolution_backward.default')
            del buf7
            buf10 = empty_strided_npu((88, ), (1, ), torch.float32)
            buf11 = empty_strided_npu((88, ), (1, ), torch.float32)
            buf12 = buf11; del buf11  # reuse
            buf13 = empty_strided_npu((128, 88, 4, 4), (1408, 16, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [slice_2, scalar_tensor, le_1, where_1, input_58, rsqrt_1, unsqueeze_156, unsqueeze_157, unsqueeze_158, sum_3, sub_19, mul_62, sum_4, mul_67, unsqueeze_165, unsqueeze_166, unsqueeze_167, mul_68, mul_69, add_38], Original ATen: [aten.slice, aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add]
            # [Provenance debug handles] triton_per_fused__native_batch_norm_legit_no_tr_1:4
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_tr_1.run(buf12, relu_16, buf8, avg_pool2d_1, primals_82, primals_83, tangents_1, primals_84, buf10, buf13, 88, 128, 16, stream=raw_stream0)
            del avg_pool2d_1
            del buf8
            del primals_82
            del primals_83
            del primals_84
            del relu_16
            del tangents_1
            # Topologically Sorted Source Nodes: [slice_2, scalar_tensor, le_1, where_1, input_58, rsqrt_1, mul_67, unsqueeze_165, unsqueeze_166, unsqueeze_167, mul_68, add_38, avg_pool2d_backward], Original ATen: [aten.slice, aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add, aten.avg_pool2d_backward]
            # [Provenance debug handles] torch.ops.aten.avg_pool2d_backward.default:5
            buf14 = torch.ops.aten.avg_pool2d_backward.default(buf13, convolution_15, [2, 2], [2, 2], [0, 0], False, True, None)
            del buf13
            del convolution_15
            buf15 = buf14
            assert_size_stride(buf15, (128, 88, 8, 8), (5632, 64, 8, 1), 'torch.ops.aten.avg_pool2d_backward.default')
            assert_alignment(buf15, 16, 'torch.ops.aten.avg_pool2d_backward.default')
            del buf14
            # Topologically Sorted Source Nodes: [convolution_backward_2], Original ATen: [aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:6
            buf16 = torch.ops.aten.convolution_backward.default(buf15, relu_15, primals_81, [0], (1, 1), (0, 0), (1, 1), False, (0, 0), 1, [True, True, False])
            del buf15
            del primals_81
            buf17 = buf16[0]
            assert_size_stride(buf17, (128, 176, 8, 8), (11264, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf17, 16, 'torch.ops.aten.convolution_backward.default')
            buf18 = buf16[1]
            assert_size_stride(buf18, (88, 176, 1, 1), (176, 1, 1, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf18, 16, 'torch.ops.aten.convolution_backward.default')
            del buf16
            buf19 = empty_strided_npu((176, ), (1, ), torch.float32)
            buf20 = empty_strided_npu((176, ), (1, ), torch.float32)
            buf21 = buf20; del buf20  # reuse
            # Topologically Sorted Source Nodes: [scalar_tensor, le_2, where_2, input_54, rsqrt_2, unsqueeze_168, unsqueeze_169, unsqueeze_170, sum_5, sub_20, mul_70, sum_6, mul_77], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_tr_2:7
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_tr_2.run(buf21, relu_15, buf17, cat_6, primals_77, primals_78, buf19, 176, 128, 64, stream=raw_stream0)
            del cat_6
            del primals_77
            buf22 = empty_strided_npu((128, 16, 8, 8), (1024, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, le_2, where_2, input_54, rsqrt_2, mul_75, unsqueeze_177, unsqueeze_178, unsqueeze_179, mul_76, slice_3, convolution_backward_3], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.slice, aten.convolution_backward]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_tr_3:8
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_tr_3.run(relu_15, buf17, primals_78, primals_79, buf22, 128, 16, 64, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [scalar_tensor, le_2, where_2, input_54, rsqrt_2, mul_75, unsqueeze_177, unsqueeze_178, unsqueeze_179, mul_76, slice_3, convolution_backward_3], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.slice, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:9
            buf23 = torch.ops.aten.convolution_backward.default(buf22, relu_14, primals_76, [0], (1, 1), (1, 1), (1, 1), False, (0, 0), 1, [True, True, False])
            del buf22
            del primals_76
            buf24 = buf23[0]
            assert_size_stride(buf24, (128, 32, 8, 8), (2048, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf24, 16, 'torch.ops.aten.convolution_backward.default')
            buf25 = buf23[1]
            assert_size_stride(buf25, (16, 32, 3, 3), (288, 9, 3, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf25, 16, 'torch.ops.aten.convolution_backward.default')
            del buf23
            buf26 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf27 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf28 = buf27; del buf27  # reuse
            buf29 = empty_strided_npu((128, 32, 8, 8), (2048, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, le_3, where_3, input_50, rsqrt_3, unsqueeze_180, unsqueeze_181, unsqueeze_182, sum_7, sub_21, mul_78, sum_8, mul_83, unsqueeze_189, unsqueeze_190, unsqueeze_191, mul_84, mul_85, convolution_backward_4], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_tr_4:10
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_tr_4.run(buf28, relu_14, buf24, convolution_13, primals_72, primals_73, primals_74, buf26, buf29, 32, 128, 64, stream=raw_stream0)
            del buf24
            del convolution_13
            del primals_72
            del primals_73
            del primals_74
            del relu_14
            # Topologically Sorted Source Nodes: [scalar_tensor, le_3, where_3, input_50, rsqrt_3, mul_83, unsqueeze_189, unsqueeze_190, unsqueeze_191, mul_84, convolution_backward_4], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:11
            buf30 = torch.ops.aten.convolution_backward.default(buf29, relu_13, primals_71, [0], (1, 1), (0, 0), (1, 1), False, (0, 0), 1, [True, True, False])
            del buf29
            del primals_71
            buf31 = buf30[0]
            assert_size_stride(buf31, (128, 160, 8, 8), (10240, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf31, 16, 'torch.ops.aten.convolution_backward.default')
            buf32 = buf30[1]
            assert_size_stride(buf32, (32, 160, 1, 1), (160, 1, 1, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf32, 16, 'torch.ops.aten.convolution_backward.default')
            del buf30
            buf33 = empty_strided_npu((160, ), (1, ), torch.float32)
            buf34 = empty_strided_npu((160, ), (1, ), torch.float32)
            buf35 = buf34; del buf34  # reuse
            buf36 = empty_strided_npu((128, 160, 8, 8), (10240, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, le_2, where_2, input_54, rsqrt_2, mul_75, unsqueeze_177, unsqueeze_178, unsqueeze_179, mul_76, slice_4, le_4, where_4, input_47, rsqrt_4, unsqueeze_192, unsqueeze_193, unsqueeze_194, sum_9, sub_22, mul_86, sum_10, mul_91, unsqueeze_201, unsqueeze_202, unsqueeze_203, mul_92, mul_93, add_42], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.slice, aten.add]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_tr_5:12
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_tr_5.run(buf35, relu_13, buf31, cat_5, primals_67, primals_68, relu_15, buf17, primals_78, primals_79, primals_69, buf33, buf36, 160, 128, 64, stream=raw_stream0)
            del buf17
            del buf31
            del cat_5
            del primals_67
            del primals_68
            del primals_69
            del primals_78
            del primals_79
            del relu_13
            del relu_15
            # Topologically Sorted Source Nodes: [slice_5, convolution_backward_5], Original ATen: [aten.slice, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:13
            buf37 = torch.ops.aten.convolution_backward.default(reinterpret_tensor(buf36, (128, 16, 8, 8), (10240, 64, 8, 1), 0), relu_12, primals_66, [0], (1, 1), (1, 1), (1, 1), False, (0, 0), 1, [True, True, False])
            del primals_66
            buf38 = buf37[0]
            assert_size_stride(buf38, (128, 32, 8, 8), (2048, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf38, 16, 'torch.ops.aten.convolution_backward.default')
            buf39 = buf37[1]
            assert_size_stride(buf39, (16, 32, 3, 3), (288, 9, 3, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf39, 16, 'torch.ops.aten.convolution_backward.default')
            del buf37
            buf40 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf41 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf42 = buf41; del buf41  # reuse
            buf43 = empty_strided_npu((128, 32, 8, 8), (2048, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, le_5, where_5, input_43, rsqrt_5, unsqueeze_204, unsqueeze_205, unsqueeze_206, sum_11, sub_23, mul_94, sum_12, mul_99, unsqueeze_213, unsqueeze_214, unsqueeze_215, mul_100, mul_101, convolution_backward_6], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_tr_4:14
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_tr_4.run(buf42, relu_12, buf38, convolution_11, primals_62, primals_63, primals_64, buf40, buf43, 32, 128, 64, stream=raw_stream0)
            del buf38
            del convolution_11
            del primals_62
            del primals_63
            del primals_64
            del relu_12
            # Topologically Sorted Source Nodes: [scalar_tensor, le_5, where_5, input_43, rsqrt_5, mul_99, unsqueeze_213, unsqueeze_214, unsqueeze_215, mul_100, convolution_backward_6], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:15
            buf44 = torch.ops.aten.convolution_backward.default(buf43, relu_11, primals_61, [0], (1, 1), (0, 0), (1, 1), False, (0, 0), 1, [True, True, False])
            del primals_61
            buf45 = buf44[0]
            assert_size_stride(buf45, (128, 144, 8, 8), (9216, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf45, 16, 'torch.ops.aten.convolution_backward.default')
            buf46 = buf44[1]
            assert_size_stride(buf46, (32, 144, 1, 1), (144, 1, 1, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf46, 16, 'torch.ops.aten.convolution_backward.default')
            del buf44
            buf47 = empty_strided_npu((144, ), (1, ), torch.float32)
            buf48 = empty_strided_npu((144, ), (1, ), torch.float32)
            buf49 = buf48; del buf48  # reuse
            buf50 = empty_strided_npu((128, 144, 8, 8), (9216, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, slice_6, le_6, where_6, input_40, rsqrt_6, unsqueeze_216, unsqueeze_217, unsqueeze_218, sum_13, sub_24, mul_102, sum_14, mul_107, unsqueeze_225, unsqueeze_226, unsqueeze_227, mul_108, mul_109, add_45], Original ATen: [aten.threshold_backward, aten.slice, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_tr_6:16
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_tr_6.run(buf49, relu_11, buf45, cat_4, primals_57, primals_58, buf36, primals_59, buf47, buf50, 144, 128, 64, stream=raw_stream0)
            del buf36
            del buf45
            del cat_4
            del primals_57
            del primals_58
            del primals_59
            del relu_11
            # Topologically Sorted Source Nodes: [slice_7, convolution_backward_7], Original ATen: [aten.slice, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:17
            buf51 = torch.ops.aten.convolution_backward.default(reinterpret_tensor(buf50, (128, 16, 8, 8), (9216, 64, 8, 1), 0), relu_10, primals_56, [0], (1, 1), (1, 1), (1, 1), False, (0, 0), 1, [True, True, False])
            del primals_56
            buf52 = buf51[0]
            assert_size_stride(buf52, (128, 32, 8, 8), (2048, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf52, 16, 'torch.ops.aten.convolution_backward.default')
            buf53 = buf51[1]
            assert_size_stride(buf53, (16, 32, 3, 3), (288, 9, 3, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf53, 16, 'torch.ops.aten.convolution_backward.default')
            del buf51
            buf54 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf55 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf56 = buf55; del buf55  # reuse
            buf57 = buf43; del buf43  # reuse
            # Topologically Sorted Source Nodes: [scalar_tensor, le_7, where_7, input_36, rsqrt_7, unsqueeze_228, unsqueeze_229, unsqueeze_230, sum_15, sub_25, mul_110, sum_16, mul_115, unsqueeze_237, unsqueeze_238, unsqueeze_239, mul_116, mul_117, convolution_backward_8], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_tr_4:18
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_tr_4.run(buf56, relu_10, buf52, convolution_9, primals_52, primals_53, primals_54, buf54, buf57, 32, 128, 64, stream=raw_stream0)
            del buf52
            del convolution_9
            del primals_52
            del primals_53
            del primals_54
            del relu_10
            # Topologically Sorted Source Nodes: [scalar_tensor, le_7, where_7, input_36, rsqrt_7, mul_115, unsqueeze_237, unsqueeze_238, unsqueeze_239, mul_116, convolution_backward_8], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:19
            buf58 = torch.ops.aten.convolution_backward.default(buf57, relu_9, primals_51, [0], (1, 1), (0, 0), (1, 1), False, (0, 0), 1, [True, True, False])
            del primals_51
            buf59 = buf58[0]
            assert_size_stride(buf59, (128, 128, 8, 8), (8192, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf59, 16, 'torch.ops.aten.convolution_backward.default')
            buf60 = buf58[1]
            assert_size_stride(buf60, (32, 128, 1, 1), (128, 1, 1, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf60, 16, 'torch.ops.aten.convolution_backward.default')
            del buf58
            buf61 = empty_strided_npu((128, ), (1, ), torch.float32)
            buf62 = empty_strided_npu((128, ), (1, ), torch.float32)
            buf63 = buf62; del buf62  # reuse
            buf64 = empty_strided_npu((128, 128, 8, 8), (8192, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, slice_8, le_8, where_8, input_33, rsqrt_8, unsqueeze_240, unsqueeze_241, unsqueeze_242, sum_17, sub_26, mul_118, sum_18, mul_123, unsqueeze_249, unsqueeze_250, unsqueeze_251, mul_124, mul_125, add_48], Original ATen: [aten.threshold_backward, aten.slice, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_tr_7:20
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_tr_7.run(buf63, relu_9, buf59, cat_3, primals_47, primals_48, buf50, primals_49, buf61, buf64, 128, 128, 64, stream=raw_stream0)
            del buf50
            del buf59
            del cat_3
            del primals_47
            del primals_48
            del primals_49
            del relu_9
            # Topologically Sorted Source Nodes: [slice_9, convolution_backward_9], Original ATen: [aten.slice, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:21
            buf65 = torch.ops.aten.convolution_backward.default(reinterpret_tensor(buf64, (128, 16, 8, 8), (8192, 64, 8, 1), 0), relu_8, primals_46, [0], (1, 1), (1, 1), (1, 1), False, (0, 0), 1, [True, True, False])
            del primals_46
            buf66 = buf65[0]
            assert_size_stride(buf66, (128, 32, 8, 8), (2048, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf66, 16, 'torch.ops.aten.convolution_backward.default')
            buf67 = buf65[1]
            assert_size_stride(buf67, (16, 32, 3, 3), (288, 9, 3, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf67, 16, 'torch.ops.aten.convolution_backward.default')
            del buf65
            buf68 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf69 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf70 = buf69; del buf69  # reuse
            buf71 = buf57; del buf57  # reuse
            # Topologically Sorted Source Nodes: [scalar_tensor, le_9, where_9, input_29, rsqrt_9, unsqueeze_252, unsqueeze_253, unsqueeze_254, sum_19, sub_27, mul_126, sum_20, mul_131, unsqueeze_261, unsqueeze_262, unsqueeze_263, mul_132, mul_133, convolution_backward_10], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_tr_4:22
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_tr_4.run(buf70, relu_8, buf66, convolution_7, primals_42, primals_43, primals_44, buf68, buf71, 32, 128, 64, stream=raw_stream0)
            del buf66
            del convolution_7
            del primals_42
            del primals_43
            del primals_44
            del relu_8
            # Topologically Sorted Source Nodes: [scalar_tensor, le_9, where_9, input_29, rsqrt_9, mul_131, unsqueeze_261, unsqueeze_262, unsqueeze_263, mul_132, convolution_backward_10], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:23
            buf72 = torch.ops.aten.convolution_backward.default(buf71, relu_7, primals_41, [0], (1, 1), (0, 0), (1, 1), False, (0, 0), 1, [True, True, False])
            del primals_41
            buf73 = buf72[0]
            assert_size_stride(buf73, (128, 112, 8, 8), (7168, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf73, 16, 'torch.ops.aten.convolution_backward.default')
            buf74 = buf72[1]
            assert_size_stride(buf74, (32, 112, 1, 1), (112, 1, 1, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf74, 16, 'torch.ops.aten.convolution_backward.default')
            del buf72
            buf75 = empty_strided_npu((112, ), (1, ), torch.float32)
            buf76 = empty_strided_npu((112, ), (1, ), torch.float32)
            buf77 = buf76; del buf76  # reuse
            buf78 = empty_strided_npu((128, 112, 8, 8), (7168, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, slice_10, le_10, where_10, input_26, rsqrt_10, unsqueeze_264, unsqueeze_265, unsqueeze_266, sum_21, sub_28, mul_134, sum_22, mul_139, unsqueeze_273, unsqueeze_274, unsqueeze_275, mul_140, mul_141, add_51], Original ATen: [aten.threshold_backward, aten.slice, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_tr_8:24
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_tr_8.run(buf77, relu_7, buf73, cat_2, primals_37, primals_38, buf64, primals_39, buf75, buf78, 112, 128, 64, stream=raw_stream0)
            del buf73
            del cat_2
            del primals_37
            del primals_38
            del primals_39
            del relu_7
            # Topologically Sorted Source Nodes: [slice_11, convolution_backward_11], Original ATen: [aten.slice, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:25
            buf79 = torch.ops.aten.convolution_backward.default(reinterpret_tensor(buf78, (128, 16, 8, 8), (7168, 64, 8, 1), 0), relu_6, primals_36, [0], (1, 1), (1, 1), (1, 1), False, (0, 0), 1, [True, True, False])
            del primals_36
            buf80 = buf79[0]
            assert_size_stride(buf80, (128, 32, 8, 8), (2048, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf80, 16, 'torch.ops.aten.convolution_backward.default')
            buf81 = buf79[1]
            assert_size_stride(buf81, (16, 32, 3, 3), (288, 9, 3, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf81, 16, 'torch.ops.aten.convolution_backward.default')
            del buf79
            buf82 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf83 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf84 = buf83; del buf83  # reuse
            buf85 = buf71; del buf71  # reuse
            # Topologically Sorted Source Nodes: [scalar_tensor, le_11, where_11, input_22, rsqrt_11, unsqueeze_276, unsqueeze_277, unsqueeze_278, sum_23, sub_29, mul_142, sum_24, mul_147, unsqueeze_285, unsqueeze_286, unsqueeze_287, mul_148, mul_149, convolution_backward_12], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_tr_4:26
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_tr_4.run(buf84, relu_6, buf80, convolution_5, primals_32, primals_33, primals_34, buf82, buf85, 32, 128, 64, stream=raw_stream0)
            del buf80
            del convolution_5
            del primals_32
            del primals_33
            del primals_34
            del relu_6
            # Topologically Sorted Source Nodes: [scalar_tensor, le_11, where_11, input_22, rsqrt_11, mul_147, unsqueeze_285, unsqueeze_286, unsqueeze_287, mul_148, convolution_backward_12], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:27
            buf86 = torch.ops.aten.convolution_backward.default(buf85, relu_5, primals_31, [0], (1, 1), (0, 0), (1, 1), False, (0, 0), 1, [True, True, False])
            del primals_31
            buf87 = buf86[0]
            assert_size_stride(buf87, (128, 96, 8, 8), (6144, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf87, 16, 'torch.ops.aten.convolution_backward.default')
            buf88 = buf86[1]
            assert_size_stride(buf88, (32, 96, 1, 1), (96, 1, 1, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf88, 16, 'torch.ops.aten.convolution_backward.default')
            del buf86
            buf89 = empty_strided_npu((96, ), (1, ), torch.float32)
            buf90 = empty_strided_npu((96, ), (1, ), torch.float32)
            buf91 = buf90; del buf90  # reuse
            buf92 = empty_strided_npu((128, 96, 8, 8), (6144, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, slice_12, le_12, where_12, input_19, rsqrt_12, unsqueeze_288, unsqueeze_289, unsqueeze_290, sum_25, sub_30, mul_150, sum_26, mul_155, unsqueeze_297, unsqueeze_298, unsqueeze_299, mul_156, mul_157, add_54], Original ATen: [aten.threshold_backward, aten.slice, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_tr_9:28
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_tr_9.run(buf91, relu_5, buf87, cat_1, primals_27, primals_28, buf78, primals_29, buf89, buf92, 96, 128, 64, stream=raw_stream0)
            del buf78
            del buf87
            del cat_1
            del primals_27
            del primals_28
            del primals_29
            del relu_5
            # Topologically Sorted Source Nodes: [slice_13, convolution_backward_13], Original ATen: [aten.slice, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:29
            buf93 = torch.ops.aten.convolution_backward.default(reinterpret_tensor(buf92, (128, 16, 8, 8), (6144, 64, 8, 1), 0), relu_4, primals_26, [0], (1, 1), (1, 1), (1, 1), False, (0, 0), 1, [True, True, False])
            del primals_26
            buf94 = buf93[0]
            assert_size_stride(buf94, (128, 32, 8, 8), (2048, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf94, 16, 'torch.ops.aten.convolution_backward.default')
            buf95 = buf93[1]
            assert_size_stride(buf95, (16, 32, 3, 3), (288, 9, 3, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf95, 16, 'torch.ops.aten.convolution_backward.default')
            del buf93
            buf96 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf97 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf98 = buf97; del buf97  # reuse
            buf99 = buf85; del buf85  # reuse
            # Topologically Sorted Source Nodes: [scalar_tensor, le_13, where_13, input_15, rsqrt_13, unsqueeze_300, unsqueeze_301, unsqueeze_302, sum_27, sub_31, mul_158, sum_28, mul_163, unsqueeze_309, unsqueeze_310, unsqueeze_311, mul_164, mul_165, convolution_backward_14], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_tr_4:30
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_tr_4.run(buf98, relu_4, buf94, convolution_3, primals_22, primals_23, primals_24, buf96, buf99, 32, 128, 64, stream=raw_stream0)
            del buf94
            del convolution_3
            del primals_22
            del primals_23
            del primals_24
            del relu_4
            # Topologically Sorted Source Nodes: [scalar_tensor, le_13, where_13, input_15, rsqrt_13, mul_163, unsqueeze_309, unsqueeze_310, unsqueeze_311, mul_164, convolution_backward_14], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:31
            buf100 = torch.ops.aten.convolution_backward.default(buf99, relu_3, primals_21, [0], (1, 1), (0, 0), (1, 1), False, (0, 0), 1, [True, True, False])
            del buf99
            del primals_21
            buf101 = buf100[0]
            assert_size_stride(buf101, (128, 80, 8, 8), (5120, 64, 8, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf101, 16, 'torch.ops.aten.convolution_backward.default')
            buf102 = buf100[1]
            assert_size_stride(buf102, (32, 80, 1, 1), (80, 1, 1, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf102, 16, 'torch.ops.aten.convolution_backward.default')
            del buf100
            buf103 = empty_strided_npu((80, ), (1, ), torch.float32)
            buf104 = empty_strided_npu((80, ), (1, ), torch.float32)
            buf105 = buf104; del buf104  # reuse
            buf106 = empty_strided_npu((128, 80, 8, 8), (5120, 64, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, slice_14, le_14, where_14, input_12, rsqrt_14, unsqueeze_312, unsqueeze_313, unsqueeze_314, sum_29, sub_32, mul_166, sum_30, mul_171, unsqueeze_321, unsqueeze_322, unsqueeze_323, mul_172, mul_173, add_57], Original ATen: [aten.threshold_backward, aten.slice, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_t_10:32
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_t_10.run(buf105, relu_3, buf101, avg_pool2d, primals_17, primals_18, buf92, primals_19, buf103, buf106, 80, 128, 64, stream=raw_stream0)
            del avg_pool2d
            del buf101
            del buf92
            del primals_17
            del primals_18
            del primals_19
            del relu_3
            # Topologically Sorted Source Nodes: [scalar_tensor, slice_14, le_14, where_14, input_12, rsqrt_14, mul_171, unsqueeze_321, unsqueeze_322, unsqueeze_323, mul_172, add_57, avg_pool2d_backward_1], Original ATen: [aten.threshold_backward, aten.slice, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.add, aten.avg_pool2d_backward]
            # [Provenance debug handles] torch.ops.aten.avg_pool2d_backward.default:33
            buf107 = torch.ops.aten.avg_pool2d_backward.default(buf106, convolution_2, [2, 2], [2, 2], [0, 0], False, True, None)
            del buf106
            del convolution_2
            buf108 = buf107
            assert_size_stride(buf108, (128, 80, 16, 16), (20480, 256, 16, 1), 'torch.ops.aten.avg_pool2d_backward.default')
            assert_alignment(buf108, 16, 'torch.ops.aten.avg_pool2d_backward.default')
            del buf107
            # Topologically Sorted Source Nodes: [convolution_backward_15], Original ATen: [aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:34
            buf109 = torch.ops.aten.convolution_backward.default(buf108, relu_2, primals_16, [0], (1, 1), (0, 0), (1, 1), False, (0, 0), 1, [True, True, False])
            del buf108
            del primals_16
            buf110 = buf109[0]
            assert_size_stride(buf110, (128, 160, 16, 16), (40960, 256, 16, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf110, 16, 'torch.ops.aten.convolution_backward.default')
            buf111 = buf109[1]
            assert_size_stride(buf111, (80, 160, 1, 1), (160, 1, 1, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf111, 16, 'torch.ops.aten.convolution_backward.default')
            del buf109
            buf112 = empty_strided_npu((160, ), (1, ), torch.float32)
            buf113 = empty_strided_npu((160, ), (1, ), torch.float32)
            buf114 = buf113; del buf113  # reuse
            # Topologically Sorted Source Nodes: [scalar_tensor, le_15, where_15, input_8, rsqrt_15, unsqueeze_324, unsqueeze_325, unsqueeze_326, sum_31, sub_33, mul_174, sum_32, mul_181], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_t_11:35
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_t_11.run(buf114, relu_2, buf110, cat, primals_12, primals_13, buf112, 160, 128, 256, stream=raw_stream0)
            del cat
            del primals_12
            buf115 = empty_strided_npu((128, 16, 16, 16), (4096, 256, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, le_15, where_15, input_8, rsqrt_15, mul_179, unsqueeze_333, unsqueeze_334, unsqueeze_335, mul_180, slice_15, convolution_backward_16], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.slice, aten.convolution_backward]
            # [Provenance debug handles] triton_poi_fused__native_batch_norm_legit_no_t_12:36
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_t_12.run(relu_2, buf110, primals_13, primals_14, buf115, 128, 16, 256, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [scalar_tensor, le_15, where_15, input_8, rsqrt_15, mul_179, unsqueeze_333, unsqueeze_334, unsqueeze_335, mul_180, slice_15, convolution_backward_16], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.slice, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:37
            buf116 = torch.ops.aten.convolution_backward.default(buf115, relu_1, primals_11, [0], (1, 1), (1, 1), (1, 1), False, (0, 0), 1, [True, True, False])
            del buf115
            del primals_11
            buf117 = buf116[0]
            assert_size_stride(buf117, (128, 32, 16, 16), (8192, 256, 16, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf117, 16, 'torch.ops.aten.convolution_backward.default')
            buf118 = buf116[1]
            assert_size_stride(buf118, (16, 32, 3, 3), (288, 9, 3, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf118, 16, 'torch.ops.aten.convolution_backward.default')
            del buf116
            buf119 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf120 = empty_strided_npu((32, ), (1, ), torch.float32)
            buf121 = buf120; del buf120  # reuse
            buf122 = reinterpret_tensor(buf64, (128, 32, 16, 16), (8192, 256, 16, 1), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [scalar_tensor, le_16, where_16, input_4, rsqrt_16, unsqueeze_336, unsqueeze_337, unsqueeze_338, sum_33, sub_34, mul_182, sum_34, mul_187, unsqueeze_345, unsqueeze_346, unsqueeze_347, mul_188, mul_189, convolution_backward_17], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_t_13:38
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_t_13.run(buf121, relu_1, buf117, convolution, primals_7, primals_8, primals_9, buf119, buf122, 32, 128, 256, stream=raw_stream0)
            del buf117
            del convolution
            del primals_7
            del primals_8
            del primals_9
            del relu_1
            # Topologically Sorted Source Nodes: [scalar_tensor, le_16, where_16, input_4, rsqrt_16, mul_187, unsqueeze_345, unsqueeze_346, unsqueeze_347, mul_188, convolution_backward_17], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.convolution_backward]
            # [Provenance debug handles] torch.ops.aten.convolution_backward.default:39
            buf123 = torch.ops.aten.convolution_backward.default(buf122, relu, primals_6, [0], (1, 1), (0, 0), (1, 1), False, (0, 0), 1, [True, True, False])
            del buf122
            del primals_6
            buf124 = buf123[0]
            assert_size_stride(buf124, (128, 144, 16, 16), (36864, 256, 16, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf124, 16, 'torch.ops.aten.convolution_backward.default')
            buf125 = buf123[1]
            assert_size_stride(buf125, (32, 144, 1, 1), (144, 1, 1, 1), 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf125, 16, 'torch.ops.aten.convolution_backward.default')
            del buf123
            buf126 = empty_strided_npu((144, ), (1, ), torch.float32)
            buf127 = empty_strided_npu((144, ), (1, ), torch.float32)
            buf128 = buf127; del buf127  # reuse
            buf129 = empty_strided_npu((128, 144, 16, 16), (36864, 256, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, le_15, where_15, input_8, rsqrt_15, mul_179, unsqueeze_333, unsqueeze_334, unsqueeze_335, mul_180, slice_16, le_17, where_17, input_1, rsqrt_17, unsqueeze_348, unsqueeze_349, unsqueeze_350, sum_35, sub_35, mul_190, sum_36, mul_195, unsqueeze_357, unsqueeze_358, unsqueeze_359, mul_196, mul_197, add_61], Original ATen: [aten.threshold_backward, aten._native_batch_norm_legit_no_training, aten.native_batch_norm_backward, aten.slice, aten.add]
            # [Provenance debug handles] triton_red_fused__native_batch_norm_legit_no_t_14:40
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_t_14.run(buf128, relu, buf124, primals_1, primals_2, primals_3, relu_2, buf110, primals_13, primals_14, primals_4, buf126, buf129, 144, 128, 256, stream=raw_stream0)
            del buf110
            del buf124
            del primals_1
            del primals_13
            del primals_14
            del primals_2
            del primals_3
            del primals_4
            del relu
            del relu_2
        return (buf129, None, None, buf128, buf126, buf125, None, None, buf121, buf119, buf118, None, None, buf114, buf112, buf111, None, None, buf105, buf103, buf102, None, None, buf98, buf96, buf95, None, None, buf91, buf89, buf88, None, None, buf84, buf82, buf81, None, None, buf77, buf75, buf74, None, None, buf70, buf68, buf67, None, None, buf63, buf61, buf60, None, None, buf56, buf54, buf53, None, None, buf49, buf47, buf46, None, None, buf42, buf40, buf39, None, None, buf35, buf33, buf32, None, None, buf28, buf26, buf25, None, None, buf21, buf19, buf18, None, None, buf12, buf10, buf9, None, None, buf5, buf3, buf2, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_1 = rand_strided((128, 144, 16, 16), (36864, 256, 16, 1), device='npu:0', dtype=torch.float32)
    primals_2 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_3 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_4 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_6 = rand_strided((32, 144, 1, 1), (144, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_7 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_8 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_9 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_11 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_12 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_13 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_14 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_16 = rand_strided((80, 160, 1, 1), (160, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_17 = rand_strided((80, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_18 = rand_strided((80, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_19 = rand_strided((80, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_21 = rand_strided((32, 80, 1, 1), (80, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_22 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_23 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_24 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_26 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_27 = rand_strided((96, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_28 = rand_strided((96, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_29 = rand_strided((96, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_31 = rand_strided((32, 96, 1, 1), (96, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_32 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_33 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_34 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_36 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_37 = rand_strided((112, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_38 = rand_strided((112, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_39 = rand_strided((112, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_41 = rand_strided((32, 112, 1, 1), (112, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_42 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_43 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_44 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_46 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_47 = rand_strided((128, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_48 = rand_strided((128, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_49 = rand_strided((128, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_51 = rand_strided((32, 128, 1, 1), (128, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_52 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_53 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_54 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_56 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_57 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_58 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_59 = rand_strided((144, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_61 = rand_strided((32, 144, 1, 1), (144, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_62 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_63 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_64 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_66 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_67 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_68 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_69 = rand_strided((160, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_71 = rand_strided((32, 160, 1, 1), (160, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_72 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_73 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_74 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_76 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    primals_77 = rand_strided((176, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_78 = rand_strided((176, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_79 = rand_strided((176, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_81 = rand_strided((88, 176, 1, 1), (176, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_82 = rand_strided((88, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_83 = rand_strided((88, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_84 = rand_strided((88, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_86 = rand_strided((32, 88, 1, 1), (88, 1, 1, 1), device='npu:0', dtype=torch.float32)
    primals_87 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_88 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_89 = rand_strided((32, ), (1, ), device='npu:0', dtype=torch.float32)
    primals_91 = rand_strided((16, 32, 3, 3), (288, 9, 3, 1), device='npu:0', dtype=torch.float32)
    relu = rand_strided((128, 144, 16, 16), (36864, 256, 16, 1), device='npu:0', dtype=torch.float32)
    convolution = rand_strided((128, 32, 16, 16), (8192, 256, 16, 1), device='npu:0', dtype=torch.float32)
    relu_1 = rand_strided((128, 32, 16, 16), (8192, 256, 16, 1), device='npu:0', dtype=torch.float32)
    cat = rand_strided((128, 160, 16, 16), (40960, 256, 16, 1), device='npu:0', dtype=torch.float32)
    relu_2 = rand_strided((128, 160, 16, 16), (40960, 256, 16, 1), device='npu:0', dtype=torch.float32)
    convolution_2 = rand_strided((128, 80, 16, 16), (20480, 256, 16, 1), device='npu:0', dtype=torch.float32)
    avg_pool2d = rand_strided((128, 80, 8, 8), (5120, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_3 = rand_strided((128, 80, 8, 8), (5120, 64, 8, 1), device='npu:0', dtype=torch.float32)
    convolution_3 = rand_strided((128, 32, 8, 8), (2048, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_4 = rand_strided((128, 32, 8, 8), (2048, 64, 8, 1), device='npu:0', dtype=torch.float32)
    cat_1 = rand_strided((128, 96, 8, 8), (6144, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_5 = rand_strided((128, 96, 8, 8), (6144, 64, 8, 1), device='npu:0', dtype=torch.float32)
    convolution_5 = rand_strided((128, 32, 8, 8), (2048, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_6 = rand_strided((128, 32, 8, 8), (2048, 64, 8, 1), device='npu:0', dtype=torch.float32)
    cat_2 = rand_strided((128, 112, 8, 8), (7168, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_7 = rand_strided((128, 112, 8, 8), (7168, 64, 8, 1), device='npu:0', dtype=torch.float32)
    convolution_7 = rand_strided((128, 32, 8, 8), (2048, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_8 = rand_strided((128, 32, 8, 8), (2048, 64, 8, 1), device='npu:0', dtype=torch.float32)
    cat_3 = rand_strided((128, 128, 8, 8), (8192, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_9 = rand_strided((128, 128, 8, 8), (8192, 64, 8, 1), device='npu:0', dtype=torch.float32)
    convolution_9 = rand_strided((128, 32, 8, 8), (2048, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_10 = rand_strided((128, 32, 8, 8), (2048, 64, 8, 1), device='npu:0', dtype=torch.float32)
    cat_4 = rand_strided((128, 144, 8, 8), (9216, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_11 = rand_strided((128, 144, 8, 8), (9216, 64, 8, 1), device='npu:0', dtype=torch.float32)
    convolution_11 = rand_strided((128, 32, 8, 8), (2048, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_12 = rand_strided((128, 32, 8, 8), (2048, 64, 8, 1), device='npu:0', dtype=torch.float32)
    cat_5 = rand_strided((128, 160, 8, 8), (10240, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_13 = rand_strided((128, 160, 8, 8), (10240, 64, 8, 1), device='npu:0', dtype=torch.float32)
    convolution_13 = rand_strided((128, 32, 8, 8), (2048, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_14 = rand_strided((128, 32, 8, 8), (2048, 64, 8, 1), device='npu:0', dtype=torch.float32)
    cat_6 = rand_strided((128, 176, 8, 8), (11264, 64, 8, 1), device='npu:0', dtype=torch.float32)
    relu_15 = rand_strided((128, 176, 8, 8), (11264, 64, 8, 1), device='npu:0', dtype=torch.float32)
    convolution_15 = rand_strided((128, 88, 8, 8), (5632, 64, 8, 1), device='npu:0', dtype=torch.float32)
    avg_pool2d_1 = rand_strided((128, 88, 4, 4), (1408, 16, 4, 1), device='npu:0', dtype=torch.float32)
    relu_16 = rand_strided((128, 88, 4, 4), (1408, 16, 4, 1), device='npu:0', dtype=torch.float32)
    convolution_16 = rand_strided((128, 32, 4, 4), (512, 16, 4, 1), device='npu:0', dtype=torch.float32)
    relu_17 = rand_strided((128, 32, 4, 4), (512, 16, 4, 1), device='npu:0', dtype=torch.float32)
    tangents_1 = rand_strided((128, 104, 4, 4), (1664, 16, 4, 1), device='npu:0', dtype=torch.float32)
    return [primals_1, primals_2, primals_3, primals_4, primals_6, primals_7, primals_8, primals_9, primals_11, primals_12, primals_13, primals_14, primals_16, primals_17, primals_18, primals_19, primals_21, primals_22, primals_23, primals_24, primals_26, primals_27, primals_28, primals_29, primals_31, primals_32, primals_33, primals_34, primals_36, primals_37, primals_38, primals_39, primals_41, primals_42, primals_43, primals_44, primals_46, primals_47, primals_48, primals_49, primals_51, primals_52, primals_53, primals_54, primals_56, primals_57, primals_58, primals_59, primals_61, primals_62, primals_63, primals_64, primals_66, primals_67, primals_68, primals_69, primals_71, primals_72, primals_73, primals_74, primals_76, primals_77, primals_78, primals_79, primals_81, primals_82, primals_83, primals_84, primals_86, primals_87, primals_88, primals_89, primals_91, relu, convolution, relu_1, cat, relu_2, convolution_2, avg_pool2d, relu_3, convolution_3, relu_4, cat_1, relu_5, convolution_5, relu_6, cat_2, relu_7, convolution_7, relu_8, cat_3, relu_9, convolution_9, relu_10, cat_4, relu_11, convolution_11, relu_12, cat_5, relu_13, convolution_13, relu_14, cat_6, relu_15, convolution_15, avg_pool2d_1, relu_16, convolution_16, relu_17, tangents_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='npu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
