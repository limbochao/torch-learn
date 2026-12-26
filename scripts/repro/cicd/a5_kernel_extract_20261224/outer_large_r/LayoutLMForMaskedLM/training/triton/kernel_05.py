"""Independent LayoutLMForMaskedLM large-R ordinary outer reduction.

Original performance-run shapes and final stores are preserved. Run CPU eager by
default; --compile regenerates code from the same ATen boundary. ORIGINAL_DSL is
source evidence, not a fixed Triton launch.
"""

import argparse
import json
import os

import torch


ARTIFACT = {'kernel_name': 'triton_red_fused_add_native_layer_norm_backwar_9',
 'model': 'LayoutLMForMaskedLM',
 'scenario': 'training',
 'variant': 'triton',
 'layout_optimization': True,
 'category': 'outer_large_r',
 'capture_category': 'runs',
 'npu_kernel_type': 'simt_template',
 'heuristic': 'reduction',
 'persistent_reductions': False,
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/runs/LayoutLMForMaskedLM_training_triton/debug/torch_compile_debug/run_2026_12_24_03_23_38_543594-pid_406372/torchinductor/LayoutLMForMaskedLM__0_backward_3.1/output_code.py',
 'wrapper_sha256': 'fba791c8b79de469433f611b09de0147d0595be951cd739b6be1be01a3b1e982',
 'dsl_sha256': '8545d56b9a05139eed725d5fc7f4290a0b57c09ccede5ed12340bf30d62bc279',
 'function_body_sha256': '34f50f49a10625f1922267244f8e63524043cce56cb289278cd4eec91b74d13f',
 'original_launch': 'triton_red_fused_add_native_layer_norm_backwar_9.run(buf19, buf27, add_42, '
                    'getitem_70, getitem_71, buf33, buf34, 768, 8192, stream=raw_stream0)',
 'original_launch_line': 2115,
 'original_launch_count': 12,
 'original_loads': ['tl.load(in_ptr0 + (x0 + 768 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr1 + (x0 + 768 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr2 + (x0 + 768 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr3 + r1, r1_mask, other=0.0)',
                    'tl.load(in_ptr4 + r1, r1_mask, other=0.0)'],
 'original_stores': ['tl.store(out_ptr0 + x0, tmp10, x0_mask)',
                     'tl.store(out_ptr1 + x0, tmp13, x0_mask)'],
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
 'reference_roles': {'gradients': ['mul_94', 'mm_6'],
                     'activation': 'add_42',
                     'saved_mean': 'getitem_70',
                     'saved_rstd': 'getitem_71'},
 'axis_names': ['x0', 'r1'],
 'size_hints': {'x0': 768, 'r1': 8192},
 'low_dims': [0],
 'reduction_hint': 'ReductionHint.DEFAULT',
 'r_product': 8192,
 'outer_by_layout': True,
 'inputs': [{'name': 'mul_94',
             'dsl_pointer': 'in_ptr0',
             'dtype': 'torch.float32',
             'shape': (16, 512, 768),
             'stride': (393216, 768, 1),
             'shape_source': 'wrapper alias buf19=buf13 at line 2049; wrapper reinterpret_tensor '
                             'at line 2020',
             'storage_offset': 0,
             'wrapper_buffer': 'buf19',
             'fill': 'normal'},
            {'name': 'mm_6',
             'dsl_pointer': 'in_ptr1',
             'dtype': 'torch.float32',
             'shape': (8192, 768),
             'stride': (768, 1),
             'shape_source': 'wrapper reinterpret_tensor at line 2087',
             'storage_offset': 0,
             'wrapper_buffer': 'buf27',
             'fill': 'normal'},
            {'name': 'add_42',
             'dsl_pointer': 'in_ptr2',
             'dtype': 'torch.float32',
             'shape': (16, 512, 768),
             'stride': (393216, 768, 1),
             'shape_source': 'original wrapper Graph fragment tensor annotation for add_42',
             'wrapper_buffer': 'add_42',
             'fill': 'normal'},
            {'name': 'getitem_70',
             'dsl_pointer': 'in_ptr3',
             'dtype': 'torch.float32',
             'shape': (16, 512, 1),
             'stride': (512, 1, 1),
             'shape_source': 'original wrapper Graph fragment tensor annotation for getitem_70',
             'wrapper_buffer': 'getitem_70',
             'fill': 'normal'},
            {'name': 'getitem_71',
             'dsl_pointer': 'in_ptr4',
             'dtype': 'torch.float32',
             'shape': (16, 512, 1),
             'stride': (512, 1, 1),
             'shape_source': 'original wrapper Graph fragment tensor annotation for getitem_71',
             'wrapper_buffer': 'getitem_71',
             'fill': 'positive'}],
 'outputs': [{'name': 'sum_28',
              'dsl_pointer': 'out_ptr0',
              'dtype': 'torch.float32',
              'shape': (768,),
              'stride': (1,),
              'shape_source': 'wrapper empty_strided_npu at line 2110',
              'wrapper_buffer': 'buf33'},
             {'name': 'sum_29',
              'dsl_pointer': 'out_ptr1',
              'dtype': 'torch.float32',
              'shape': (768,),
              'stride': (1,),
              'shape_source': 'wrapper empty_strided_npu at line 2111',
              'wrapper_buffer': 'buf34'}],
 'retained_graph_nodes': ['view_282', 'add_49', 'sub_23', 'mul_105', 'mul_111', 'sum_28', 'sum_29'],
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
    size_hints={'x0': 768, 'r1': 8192},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_native_layer_norm_backwar_9', 'mutated_arg_names': [], 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['x0', 'r1'], 'axis_static_values': (('x0', 768), ('r1', 8192)), 'low_dims': {0}, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused_add_native_layer_norm_backwar_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for loop_x0 in range(loops_x0):
        x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[None,:]
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        _tmp10 = tl.full([R1BLOCK_SUB, X0BLOCK_SUB], 0, tl.float32)
        _tmp13 = tl.full([R1BLOCK_SUB, X0BLOCK_SUB], 0, tl.float32)
        for loop_r1 in range(loops_r1):
            r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[:,None]
            r1_mask = r1 < r1_numel
            tmp0 = tl.load(in_ptr0 + (x0 + 768*r1), r1_mask & x0_mask, other=0.0)
            tmp1 = tl.load(in_ptr1 + (x0 + 768*r1), r1_mask & x0_mask, other=0.0)
            tmp3 = tl.load(in_ptr2 + (x0 + 768*r1), r1_mask & x0_mask, other=0.0)
            tmp4 = tl.load(in_ptr3 + (r1), r1_mask, other=0.0)
            tmp6 = tl.load(in_ptr4 + (r1), r1_mask, other=0.0)
            tmp2 = tmp0 + tmp1
            tmp5 = tmp3 - tmp4
            tmp7 = tmp5 * tmp6
            tmp8 = tmp2 * tmp7
            tmp9 = tl.reshape(tmp8, [R1BLOCK_SUB, X0BLOCK_SUB])
            tmp11 = _tmp10 + tmp9
            _tmp10 = tl.where(tl.reshape((r1_mask & x0_mask), [R1BLOCK_SUB, X0BLOCK_SUB]), tmp11, _tmp10)
            tmp12 = tl.reshape(tmp2, [R1BLOCK_SUB, X0BLOCK_SUB])
            tmp14 = _tmp13 + tmp12
            _tmp13 = tl.where(tl.reshape((r1_mask & x0_mask), [R1BLOCK_SUB, X0BLOCK_SUB]), tmp14, _tmp13)
        tmp10 = tl.sum(_tmp10, 0).reshape(1, X0BLOCK_SUB)
        tmp13 = tl.sum(_tmp13, 0).reshape(1, X0BLOCK_SUB)
        tl.store(out_ptr0 + (x0 ), tmp10, x0_mask)
        tl.store(out_ptr1 + (x0 ), tmp13, x0_mask)
'''


ORIGINAL_GRAPH_FRAGMENT = r'''# Graph fragment:
#   %mul_94 : Tensor "f32[16, 512, 768][393216, 768, 1]npu:0" = PlaceHolder[target=mul_94]
#   %mm_6 : Tensor "f32[8192, 768][768, 1]npu:0" = PlaceHolder[target=mm_6]
#   %add_42 : Tensor "f32[16, 512, 768][393216, 768, 1]npu:0" = PlaceHolder[target=add_42]
#   %getitem_70 : Tensor "f32[16, 512, 1][512, 1, 1]npu:0" = PlaceHolder[target=getitem_70]
#   %getitem_71 : Tensor "f32[16, 512, 1][512, 1, 1]npu:0" = PlaceHolder[target=getitem_71]
#   %view_282 : Tensor "f32[16, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_6, [16, 512, 768]), kwargs = {})
#   %add_49 : Tensor "f32[16, 512, 768][393216, 768, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_94, %view_282), kwargs = {})
#   %sub_23 : Tensor "f32[16, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_42, %getitem_70), kwargs = {})
#   %mul_105 : Tensor "f32[16, 512, 768][393216, 768, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_23, %getitem_71), kwargs = {})
#   %mul_111 : Tensor "f32[16, 512, 768][393216, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_49, %mul_105), kwargs = {})
#   %sum_28 : Tensor "f32[768][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_111, [0, 1]), kwargs = {})
#   %sum_29 : Tensor "f32[768][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_49, [0, 1]), kwargs = {})
#   return %sum_28,%sum_29
# SchedulerNodes: [SchedulerNode(name='op33'), SchedulerNode(name='op34')]

'''


def eager_forward(mul_94, mm_6, add_42, getitem_70, getitem_71):
    view_282 = torch.ops.aten.reshape.default(mm_6, [16, 512, 768])
    add_49 = torch.ops.aten.add.Tensor(mul_94, view_282)
    sub_23 = torch.ops.aten.sub.Tensor(add_42, getitem_70)
    mul_105 = torch.ops.aten.mul.Tensor(sub_23, getitem_71)
    mul_111 = torch.ops.aten.mul.Tensor(add_49, mul_105)
    sum_28 = torch.ops.aten.sum.dim_IntList(mul_111, [0, 1])
    sum_29 = torch.ops.aten.sum.dim_IntList(add_49, [0, 1])
    return sum_28, sum_29


def make_inputs(device):
    mul_94 = _tensor((16, 512, 768), (393216, 768, 1), torch.float32, device)
    mm_6 = _tensor((8192, 768), (768, 1), torch.float32, device)
    add_42 = _tensor((16, 512, 768), (393216, 768, 1), torch.float32, device)
    getitem_70 = _tensor((16, 512, 1), (512, 1, 1), torch.float32, device)
    getitem_71 = _tensor((16, 512, 1), (512, 1, 1), torch.float32, device, fill="positive")
    return (mul_94, mm_6, add_42, getitem_70, getitem_71,)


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
