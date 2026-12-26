"""Independent ElectraForCausalLM large-R ordinary outer reduction.

Original performance-run shapes and final stores are preserved. Run CPU eager by
default; --compile regenerates code from the same ATen boundary. ORIGINAL_DSL is
source evidence, not a fixed Triton launch.
"""

import argparse
import json
import os

import torch


ARTIFACT = {'kernel_name': 'triton_red_fused_add_native_layer_norm_backwar_18',
 'model': 'ElectraForCausalLM',
 'scenario': 'training',
 'variant': 'triton',
 'layout_optimization': True,
 'category': 'outer_large_r',
 'capture_category': 'runs',
 'npu_kernel_type': 'simt_template',
 'heuristic': 'reduction',
 'persistent_reductions': False,
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/runs/ElectraForCausalLM_training_triton/debug/torch_compile_debug/run_2026_12_24_03_29_34_838620-pid_706541/torchinductor/ElectraForCausalLM__0_backward_3.1/output_code.py',
 'wrapper_sha256': '38dc722ed937fc41843c475376247d5a78b21fb97a29439f7102115f3bc3236d',
 'dsl_sha256': 'a20bec154ff9f2c91cbff6d27531ec40073692daccb7e32c1792e035ddfbc36f',
 'function_body_sha256': '4a591e95d543bde738e27dd0009b782dbff326a42423f3caeb111ca5706aed89',
 'original_launch': 'triton_red_fused_add_native_layer_norm_backwar_18.run(buf34, buf54, buf58, '
                    'buf62, add_34, getitem_67, getitem_68, buf69, buf70, 256, 16384, '
                    'stream=raw_stream0)',
 'original_launch_line': 2442,
 'original_launch_count': 11,
 'original_loads': ['tl.load(in_ptr0 + (x0 + 256 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr1 + (x0 + 256 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr2 + (x0 + 256 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr3 + (x0 + 256 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr4 + (x0 + 256 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr5 + r1, r1_mask, other=0.0)',
                    'tl.load(in_ptr6 + r1, r1_mask, other=0.0)'],
 'original_stores': ['tl.store(out_ptr0 + x0, tmp14, x0_mask)',
                     'tl.store(out_ptr1 + x0, tmp17, x0_mask)'],
 'boundary_notes': ['Actual DSL returns only LayerNorm weight and bias gradients; the saved '
                    'activation, mean and rstd are inputs. Input gradients and normalized '
                    'intermediates are not added as outputs.',
                    'Preserve the original left-associated residual-gradient additions, centered '
                    'activation multiplication and reduction over batch/sequence axes.',
                    'The positive saved rstd is deterministic synthetic input, not an additional '
                    'LayerNorm calculation or captured model tensor.',
                    'Adjacent dropout, GELU and clone computations are not repeated: the actual '
                    'DSL has no mask load or random operation.',
                    'Each input shape/stride/dtype is resolved from the first actual wrapper '
                    'launch and cross-checked with its original tensor annotation. Source pointers '
                    'with recorded storage_offset=0 preserve that offset.',
                    'These baseline captures come from performance runs at original batch sizes, '
                    'not the accuracy-run selected-SIMT collection. Shapes and large reduction '
                    'axes are not reduced.',
                    'The original npu_kernel_type is preserved. Recompiling eager_forward '
                    're-autotunes Inductor and is not a fixed-configuration replay of '
                    'ORIGINAL_DSL.'],
 'input_source': 'deterministic_synthetic',
 'case_kind': 'layernorm_parameter_gradients',
 'reference_roles': {'gradients': ['mul_110', 'mm_10', 'mm_12', 'mm_14'],
                     'activation': 'add_34',
                     'saved_mean': 'getitem_67',
                     'saved_rstd': 'getitem_68'},
 'axis_names': ['x0', 'r1'],
 'size_hints': {'x0': 256, 'r1': 16384},
 'low_dims': [0],
 'reduction_hint': 'ReductionHint.DEFAULT',
 'r_product': 16384,
 'outer_by_layout': True,
 'inputs': [{'name': 'mul_110',
             'dsl_pointer': 'in_ptr0',
             'dtype': 'torch.float32',
             'shape': (32, 512, 256),
             'stride': (131072, 256, 1),
             'shape_source': 'wrapper reinterpret_tensor at line 2298',
             'storage_offset': 0,
             'wrapper_buffer': 'buf34',
             'fill': 'normal'},
            {'name': 'mm_10',
             'dsl_pointer': 'in_ptr1',
             'dtype': 'torch.float32',
             'shape': (16384, 256),
             'stride': (256, 1),
             'shape_source': 'wrapper reinterpret_tensor at line 2388',
             'storage_offset': 0,
             'wrapper_buffer': 'buf54',
             'fill': 'normal'},
            {'name': 'mm_12',
             'dsl_pointer': 'in_ptr2',
             'dtype': 'torch.float32',
             'shape': (16384, 256),
             'stride': (256, 1),
             'shape_source': 'wrapper reinterpret_tensor at line 2403',
             'storage_offset': 0,
             'wrapper_buffer': 'buf58',
             'fill': 'normal'},
            {'name': 'mm_14',
             'dsl_pointer': 'in_ptr3',
             'dtype': 'torch.float32',
             'shape': (16384, 256),
             'stride': (256, 1),
             'shape_source': 'wrapper reinterpret_tensor at line 2418',
             'storage_offset': 0,
             'wrapper_buffer': 'buf62',
             'fill': 'normal'},
            {'name': 'add_34',
             'dsl_pointer': 'in_ptr4',
             'dtype': 'torch.float32',
             'shape': (32, 512, 256),
             'stride': (131072, 256, 1),
             'shape_source': 'original wrapper Graph fragment tensor annotation for add_34',
             'wrapper_buffer': 'add_34',
             'fill': 'normal'},
            {'name': 'getitem_67',
             'dsl_pointer': 'in_ptr5',
             'dtype': 'torch.float32',
             'shape': (32, 512, 1),
             'stride': (512, 1, 1),
             'shape_source': 'original wrapper Graph fragment tensor annotation for getitem_67',
             'wrapper_buffer': 'getitem_67',
             'fill': 'normal'},
            {'name': 'getitem_68',
             'dsl_pointer': 'in_ptr6',
             'dtype': 'torch.float32',
             'shape': (32, 512, 1),
             'stride': (512, 1, 1),
             'shape_source': 'original wrapper Graph fragment tensor annotation for getitem_68',
             'wrapper_buffer': 'getitem_68',
             'fill': 'positive'}],
 'outputs': [{'name': 'sum_37',
              'dsl_pointer': 'out_ptr0',
              'dtype': 'torch.float32',
              'shape': (256,),
              'stride': (1,),
              'shape_source': 'wrapper empty_strided_npu at line 2437',
              'wrapper_buffer': 'buf69'},
             {'name': 'sum_38',
              'dsl_pointer': 'out_ptr1',
              'dtype': 'torch.float32',
              'shape': (256,),
              'stride': (1,),
              'shape_source': 'wrapper empty_strided_npu at line 2438',
              'wrapper_buffer': 'buf70'}],
 'retained_graph_nodes': ['view_305',
                          'add_44',
                          'view_309',
                          'add_45',
                          'view_312',
                          'add_46',
                          'sub_24',
                          'mul_117',
                          'mul_123',
                          'sum_37',
                          'sum_38'],
 'excluded_graph_nodes': [],
 'compile_semantics': 'Recompile eager_forward with Inductor; do not directly launch ORIGINAL_DSL '
                      'or force a stored autotune winner.'}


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

@triton_heuristics.reduction(
    size_hints={'x0': 256, 'r1': 16384},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_native_layer_norm_backwar_18', 'mutated_arg_names': [], 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['x0', 'r1'], 'axis_static_values': (('x0', 256), ('r1', 16384)), 'low_dims': {0}, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused_add_native_layer_norm_backwar_18(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for loop_x0 in range(loops_x0):
        x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[None,:]
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        _tmp14 = tl.full([R1BLOCK_SUB, X0BLOCK_SUB], 0, tl.float32)
        _tmp17 = tl.full([R1BLOCK_SUB, X0BLOCK_SUB], 0, tl.float32)
        for loop_r1 in range(loops_r1):
            r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[:,None]
            r1_mask = r1 < r1_numel
            tmp0 = tl.load(in_ptr0 + (x0 + 256*r1), r1_mask & x0_mask, other=0.0)
            tmp1 = tl.load(in_ptr1 + (x0 + 256*r1), r1_mask & x0_mask, other=0.0)
            tmp3 = tl.load(in_ptr2 + (x0 + 256*r1), r1_mask & x0_mask, other=0.0)
            tmp5 = tl.load(in_ptr3 + (x0 + 256*r1), r1_mask & x0_mask, other=0.0)
            tmp7 = tl.load(in_ptr4 + (x0 + 256*r1), r1_mask & x0_mask, other=0.0)
            tmp8 = tl.load(in_ptr5 + (r1), r1_mask, other=0.0)
            tmp10 = tl.load(in_ptr6 + (r1), r1_mask, other=0.0)
            tmp2 = tmp0 + tmp1
            tmp4 = tmp2 + tmp3
            tmp6 = tmp4 + tmp5
            tmp9 = tmp7 - tmp8
            tmp11 = tmp9 * tmp10
            tmp12 = tmp6 * tmp11
            tmp13 = tl.reshape(tmp12, [R1BLOCK_SUB, X0BLOCK_SUB])
            tmp15 = _tmp14 + tmp13
            _tmp14 = tl.where(tl.reshape((r1_mask & x0_mask), [R1BLOCK_SUB, X0BLOCK_SUB]), tmp15, _tmp14)
            tmp16 = tl.reshape(tmp6, [R1BLOCK_SUB, X0BLOCK_SUB])
            tmp18 = _tmp17 + tmp16
            _tmp17 = tl.where(tl.reshape((r1_mask & x0_mask), [R1BLOCK_SUB, X0BLOCK_SUB]), tmp18, _tmp17)
        tmp14 = tl.sum(_tmp14, 0).reshape(1, X0BLOCK_SUB)
        tmp17 = tl.sum(_tmp17, 0).reshape(1, X0BLOCK_SUB)
        tl.store(out_ptr0 + (x0 ), tmp14, x0_mask)
        tl.store(out_ptr1 + (x0 ), tmp17, x0_mask)
'''


ORIGINAL_GRAPH_FRAGMENT = r'''# Graph fragment:
#   %mul_110 : Tensor "f32[32, 512, 256][131072, 256, 1]npu:0" = PlaceHolder[target=mul_110]
#   %mm_10 : Tensor "f32[16384, 256][256, 1]npu:0" = PlaceHolder[target=mm_10]
#   %mm_12 : Tensor "f32[16384, 256][256, 1]npu:0" = PlaceHolder[target=mm_12]
#   %mm_14 : Tensor "f32[16384, 256][256, 1]npu:0" = PlaceHolder[target=mm_14]
#   %add_34 : Tensor "f32[32, 512, 256][131072, 256, 1]npu:0" = PlaceHolder[target=add_34]
#   %getitem_67 : Tensor "f32[32, 512, 1][512, 1, 1]npu:0" = PlaceHolder[target=getitem_67]
#   %getitem_68 : Tensor "f32[32, 512, 1][512, 1, 1]npu:0" = PlaceHolder[target=getitem_68]
#   %view_305 : Tensor "f32[32, 512, 256][131072, 256, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_10, [32, 512, 256]), kwargs = {})
#   %add_44 : Tensor "f32[32, 512, 256][131072, 256, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_110, %view_305), kwargs = {})
#   %view_309 : Tensor "f32[32, 512, 256][131072, 256, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_12, [32, 512, 256]), kwargs = {})
#   %add_45 : Tensor "f32[32, 512, 256][131072, 256, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_44, %view_309), kwargs = {})
#   %view_312 : Tensor "f32[32, 512, 256][131072, 256, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_14, [32, 512, 256]), kwargs = {})
#   %add_46 : Tensor "f32[32, 512, 256][131072, 256, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_45, %view_312), kwargs = {})
#   %sub_24 : Tensor "f32[32, 512, 256][131072, 256, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_34, %getitem_67), kwargs = {})
#   %mul_117 : Tensor "f32[32, 512, 256][131072, 256, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_24, %getitem_68), kwargs = {})
#   %mul_123 : Tensor "f32[32, 512, 256][131072, 256, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_46, %mul_117), kwargs = {})
#   %sum_37 : Tensor "f32[256][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_123, [0, 1]), kwargs = {})
#   %sum_38 : Tensor "f32[256][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_46, [0, 1]), kwargs = {})
#   return %sum_37,%sum_38
# SchedulerNodes: [SchedulerNode(name='op69'), SchedulerNode(name='op70')]

'''


def eager_forward(mul_110, mm_10, mm_12, mm_14, add_34, getitem_67, getitem_68):
    view_305 = torch.ops.aten.reshape.default(mm_10, [32, 512, 256])
    add_44 = torch.ops.aten.add.Tensor(mul_110, view_305)
    view_309 = torch.ops.aten.reshape.default(mm_12, [32, 512, 256])
    add_45 = torch.ops.aten.add.Tensor(add_44, view_309)
    view_312 = torch.ops.aten.reshape.default(mm_14, [32, 512, 256])
    add_46 = torch.ops.aten.add.Tensor(add_45, view_312)
    sub_24 = torch.ops.aten.sub.Tensor(add_34, getitem_67)
    mul_117 = torch.ops.aten.mul.Tensor(sub_24, getitem_68)
    mul_123 = torch.ops.aten.mul.Tensor(add_46, mul_117)
    sum_37 = torch.ops.aten.sum.dim_IntList(mul_123, [0, 1])
    sum_38 = torch.ops.aten.sum.dim_IntList(add_46, [0, 1])
    return sum_37, sum_38


def make_inputs(device):
    mul_110 = _tensor((32, 512, 256), (131072, 256, 1), torch.float32, device)
    mm_10 = _tensor((16384, 256), (256, 1), torch.float32, device)
    mm_12 = _tensor((16384, 256), (256, 1), torch.float32, device)
    mm_14 = _tensor((16384, 256), (256, 1), torch.float32, device)
    add_34 = _tensor((32, 512, 256), (131072, 256, 1), torch.float32, device)
    getitem_67 = _tensor((32, 512, 1), (512, 1, 1), torch.float32, device)
    getitem_68 = _tensor((32, 512, 1), (512, 1, 1), torch.float32, device, fill="positive")
    return (mul_110, mm_10, mm_12, mm_14, add_34, getitem_67, getitem_68,)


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
