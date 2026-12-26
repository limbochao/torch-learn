"""Independent baseline training large-R outer reduction, extracted at real DSL boundaries.

CPU eager is the default; --compile regenerates Inductor code from the ATen subgraph.
ORIGINAL_DSL is preserved provenance and is not executed as a fixed Triton launch.
"""

import argparse
import json
import os

import torch


ARTIFACT = {'kernel_name': 'triton_red_fused_add_mul_pow_sum_tanh_tanh_bac_8',
 'model': 'GoogleFnet',
 'scenario': 'training',
 'variant': 'triton',
 'layout_optimization': True,
 'capture_category': 'runs',
 'npu_kernel_type': 'simt_template',
 'persistent_reductions': False,
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/runs/GoogleFnet_training_triton/debug/torch_compile_debug/run_2026_12_25_01_03_52_126056-pid_1379883/torchinductor/GoogleFnet__0_backward_3.1/output_code.py',
 'wrapper_sha256': 'da858e00673ac8a184c27e8d53d4043ce1eb2f3991fe7749b78b728e9c2df2b2',
 'dsl_sha256': '87de37e5cf53810a2d0b2c0b55f6ee5298d76b6dafb65584bd679266342ff874',
 'original_launch': 'triton_red_fused_add_mul_pow_sum_tanh_tanh_bac_8.run(buf25, buf28, 3072, '
                    '8192, stream=raw_stream0)',
 'original_launch_line': 1888,
 'original_launch_count': 12,
 'boundary_notes': ['The source is the baseline triton performance-run training capture; original '
                    'batch, sequence, shape and stride are not reduced.',
                    'The eager boundary is the actual first-launch load/store dependency closure, '
                    'not every node listed by the original Graph fragment.',
                    'Only actual final stores are returned. Adjacent dropout, GELU backward, '
                    'matmul and loss-backward computations already represented by input buffers '
                    'are not recomputed.',
                    'Ordered pre-reduction arithmetic and destination terms are symbolically '
                    'checked against the original DSL; the reduction tree is not promised '
                    'bit-identical.',
                    'Inputs are deterministic synthetic tensors with original metadata, not '
                    'captured model tensor values. Saved reciprocal standard deviations are '
                    'positive.',
                    'torch.compile regenerates code from the ATen boundary and does not replay the '
                    'original fixed winner or promise the same fusion boundary.',
                    'Despite the generated fused name, the actual DSL has one input load and one '
                    'pure sum output with keepdim=True.'],
 'input_source': 'deterministic_synthetic',
 'case_kind': 'single_input_sum',
 'gradient_input_count': 1,
 'normalized_shape': [16, 512, 3072],
 'axis_names': ['x0', 'r1'],
 'size_hints': {'x0': 3072, 'r1': 8192},
 'low_dims': [0],
 'reduction_hint': 'ReductionHint.DEFAULT',
 'r_product': 8192,
 'outer_by_layout': True,
 'inputs': [{'name': 'buf25',
             'dsl_pointer': 'in_ptr0',
             'dtype': 'torch.float32',
             'shape': (16, 512, 3072),
             'stride': (1572864, 3072, 1),
             'shape_source': 'wrapper reinterpret_tensor at line 1868',
             'storage_offset': 0,
             'fill': 'normal'}],
 'outputs': [{'name': 'buf28',
              'dsl_pointer': 'out_ptr0',
              'dtype': 'torch.float32',
              'shape': (1, 3072),
              'stride': (3072, 1),
              'shape_source': 'wrapper empty_strided_npu at line 1884'}],
 'original_loads': ['tl.load(in_ptr0 + (x0 + 3072 * r1), r1_mask & x0_mask, other=0.0)'],
 'original_stores': ['tl.store(out_ptr0 + x0, tmp2, x0_mask)'],
 'dsl_reduction_terms': [('sum', ('input', 0))],
 'dsl_arithmetic_check': 'pass'}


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
    size_hints={'x0': 3072, 'r1': 8192},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'x0_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mul_pow_sum_tanh_tanh_bac_8', 'mutated_arg_names': [], 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['x0', 'r1'], 'axis_static_values': (('x0', 3072), ('r1', 8192)), 'low_dims': {0}, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused_add_mul_pow_sum_tanh_tanh_bac_8(in_ptr0, out_ptr0, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    base_r1= tl.arange(0, R1BLOCK_SUB)
    loops_r1 = (r1_numel + R1BLOCK_SUB - 1) // R1BLOCK_SUB
    for loop_x0 in range(loops_x0):
        x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0[None,:]
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        _tmp2 = tl.full([R1BLOCK_SUB, X0BLOCK_SUB], 0, tl.float32)
        for loop_r1 in range(loops_r1):
            r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[:,None]
            r1_mask = r1 < r1_numel
            tmp0 = tl.load(in_ptr0 + (x0 + 3072*r1), r1_mask & x0_mask, other=0.0)
            tmp1 = tl.reshape(tmp0, [R1BLOCK_SUB, X0BLOCK_SUB])
            tmp3 = _tmp2 + tmp1
            _tmp2 = tl.where(tl.reshape((r1_mask & x0_mask), [R1BLOCK_SUB, X0BLOCK_SUB]), tmp3, _tmp2)
        tmp2 = tl.sum(_tmp2, 0).reshape(1, X0BLOCK_SUB)
        tl.store(out_ptr0 + (x0 ), tmp2, x0_mask)
'''


ORIGINAL_GRAPH_FRAGMENT = r'''# Graph fragment:
#   %add_56 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0" = PlaceHolder[target=add_56]
#   %view_65 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [16, 512, 3072]), kwargs = {})
#   %view_47 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_23, [16, 512, 3072]), kwargs = {})
#   %mul_68 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_47, 0.5), kwargs = {})
#   %mul_103 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_65, %mul_68), kwargs = {})
#   %pow_12 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%view_47, 3.0), kwargs = {})
#   %mul_69 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_12, 0.044715), kwargs = {})
#   %add_47 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_47, %mul_69), kwargs = {})
#   %mul_70 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_47, 0.7978845608028654), kwargs = {})
#   %tanh_11 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.tanh.default](args = (%mul_70,), kwargs = {})
#   %add_48 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%tanh_11, 1.0), kwargs = {})
#   %mul_104 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_65, %add_48), kwargs = {})
#   %mul_105 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tanh_11, %tanh_11), kwargs = {})
#   %sub_9 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_105), kwargs = {})
#   %mul_106 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_103, %sub_9), kwargs = {})
#   %mul_107 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_106, 0.7978845608028654), kwargs = {})
#   %mul_108 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_107, 0.044715), kwargs = {})
#   %pow_15 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%view_47, 2.0), kwargs = {})
#   %mul_109 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_15, 3.0), kwargs = {})
#   %mul_110 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_108, %mul_109), kwargs = {})
#   %add_55 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_107, %mul_110), kwargs = {})
#   %mul_111 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_104, 0.5), kwargs = {})
#   %add_56 : Tensor "f32[16, 512, 3072][1572864, 3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_55, %mul_111), kwargs = {})
#   %view_66 : Tensor "f32[8192, 3072][3072, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_56, [8192, 3072]), kwargs = {})
#   %sum_13 : Tensor "f32[1, 3072][3072, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_66, [0], True), kwargs = {})
#   return %sum_13
# SchedulerNodes: [SchedulerNode(name='op28')]

'''


def eager_forward(buf25):
    flattened = torch.ops.aten.reshape.default(buf25, [8192, 3072])
    output = torch.ops.aten.sum.dim_IntList(flattened, [0], True)
    return output


def make_inputs(device):
    buf25 = _tensor((16, 512, 3072), (1572864, 3072, 1), torch.float32, device, fill='normal')
    return (buf25,)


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
