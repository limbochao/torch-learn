"""Independent baseline training large-R outer reduction, extracted at real DSL boundaries.

CPU eager is the default; --compile regenerates Inductor code from the ATen subgraph.
ORIGINAL_DSL is preserved provenance and is not executed as a fixed Triton launch.
"""

import argparse
import json
import os

import torch


ARTIFACT = {'kernel_name': 'triton_red_fused_add_native_layer_norm_backwar_17',
 'model': 'DistilBertForMaskedLM',
 'scenario': 'training',
 'variant': 'triton',
 'layout_optimization': True,
 'capture_category': 'runs',
 'npu_kernel_type': 'simt_template',
 'persistent_reductions': False,
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/runs/DistilBertForMaskedLM_training_triton/debug/torch_compile_debug/run_2026_12_24_03_39_05_990372-pid_1144068/torchinductor/DistilBertForMaskedLM__0_backward_3.1/output_code.py',
 'wrapper_sha256': '0d589d02033bdeffce6ed2842d145ad77408bc302238819bb28ac32f43a9be43',
 'dsl_sha256': '6a9ed6ff3b4549a0c3d0c0c84346cb322bf4e76f555ce2edf7b20239cf49d3cd',
 'original_launch': 'triton_red_fused_add_native_layer_norm_backwar_17.run(buf32, buf50, buf54, '
                    'buf58, add_10, getitem_31, getitem_32, buf65, buf66, 768, 16384, '
                    'stream=raw_stream0)',
 'original_launch_line': 2246,
 'original_launch_count': 5,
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
                    'LayerNorm weight and bias parameter gradients are the only two stores; 4 '
                    'incoming gradient buffer(s) are combined in the exact original '
                    'left-associative addition order.'],
 'input_source': 'deterministic_synthetic',
 'case_kind': 'layernorm_parameter_gradients',
 'gradient_input_count': 4,
 'normalized_shape': [128, 128, 768],
 'axis_names': ['x0', 'r1'],
 'size_hints': {'x0': 768, 'r1': 16384},
 'low_dims': [0],
 'reduction_hint': 'ReductionHint.DEFAULT',
 'r_product': 16384,
 'outer_by_layout': True,
 'inputs': [{'name': 'buf32',
             'dsl_pointer': 'in_ptr0',
             'dtype': 'torch.float32',
             'shape': (128, 128, 768),
             'stride': (98304, 768, 1),
             'shape_source': 'wrapper reinterpret_tensor at line 2109',
             'storage_offset': 0,
             'fill': 'normal'},
            {'name': 'buf50',
             'dsl_pointer': 'in_ptr1',
             'dtype': 'torch.float32',
             'shape': (16384, 768),
             'stride': (768, 1),
             'shape_source': 'wrapper reinterpret_tensor at line 2192',
             'storage_offset': 0,
             'fill': 'normal'},
            {'name': 'buf54',
             'dsl_pointer': 'in_ptr2',
             'dtype': 'torch.float32',
             'shape': (16384, 768),
             'stride': (768, 1),
             'shape_source': 'wrapper reinterpret_tensor at line 2207',
             'storage_offset': 0,
             'fill': 'normal'},
            {'name': 'buf58',
             'dsl_pointer': 'in_ptr3',
             'dtype': 'torch.float32',
             'shape': (16384, 768),
             'stride': (768, 1),
             'shape_source': 'wrapper reinterpret_tensor at line 2222',
             'storage_offset': 0,
             'fill': 'normal'},
            {'name': 'add_10',
             'dsl_pointer': 'in_ptr4',
             'dtype': 'torch.float32',
             'shape': (128, 128, 768),
             'stride': (98304, 768, 1),
             'shape_source': 'original wrapper Graph fragment tensor annotation for add_10',
             'fill': 'normal'},
            {'name': 'getitem_31',
             'dsl_pointer': 'in_ptr5',
             'dtype': 'torch.float32',
             'shape': (128, 128, 1),
             'stride': (128, 1, 1),
             'shape_source': 'original wrapper Graph fragment tensor annotation for getitem_31',
             'fill': 'normal'},
            {'name': 'getitem_32',
             'dsl_pointer': 'in_ptr6',
             'dtype': 'torch.float32',
             'shape': (128, 128, 1),
             'stride': (128, 1, 1),
             'shape_source': 'original wrapper Graph fragment tensor annotation for getitem_32',
             'fill': 'positive'}],
 'outputs': [{'name': 'buf65',
              'dsl_pointer': 'out_ptr0',
              'dtype': 'torch.float32',
              'shape': (768,),
              'stride': (1,),
              'shape_source': 'wrapper empty_strided_npu at line 2241'},
             {'name': 'buf66',
              'dsl_pointer': 'out_ptr1',
              'dtype': 'torch.float32',
              'shape': (768,),
              'stride': (1,),
              'shape_source': 'wrapper empty_strided_npu at line 2242'}],
 'original_loads': ['tl.load(in_ptr0 + (x0 + 768 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr1 + (x0 + 768 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr2 + (x0 + 768 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr3 + (x0 + 768 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr4 + (x0 + 768 * r1), r1_mask & x0_mask, other=0.0)',
                    'tl.load(in_ptr5 + r1, r1_mask, other=0.0)',
                    'tl.load(in_ptr6 + r1, r1_mask, other=0.0)'],
 'original_stores': ['tl.store(out_ptr0 + x0, tmp14, x0_mask)',
                     'tl.store(out_ptr1 + x0, tmp17, x0_mask)'],
 'dsl_reduction_terms': [('sum',
                          ('mul',
                           ('add',
                            ('add', ('add', ('input', 0), ('input', 1)), ('input', 2)),
                            ('input', 3)),
                           ('mul', ('sub', ('input', 4), ('input', 5)), ('input', 6)))),
                         ('sum',
                          ('add',
                           ('add', ('add', ('input', 0), ('input', 1)), ('input', 2)),
                           ('input', 3)))],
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
    size_hints={'x0': 768, 'r1': 16384},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'x0_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_native_layer_norm_backwar_17', 'mutated_arg_names': [], 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['x0', 'r1'], 'axis_static_values': (('x0', 768), ('r1', 16384)), 'low_dims': {0}, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused_add_native_layer_norm_backwar_17(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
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
            tmp0 = tl.load(in_ptr0 + (x0 + 768*r1), r1_mask & x0_mask, other=0.0)
            tmp1 = tl.load(in_ptr1 + (x0 + 768*r1), r1_mask & x0_mask, other=0.0)
            tmp3 = tl.load(in_ptr2 + (x0 + 768*r1), r1_mask & x0_mask, other=0.0)
            tmp5 = tl.load(in_ptr3 + (x0 + 768*r1), r1_mask & x0_mask, other=0.0)
            tmp7 = tl.load(in_ptr4 + (x0 + 768*r1), r1_mask & x0_mask, other=0.0)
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
#   %mul_61 : Tensor "f32[128, 128, 768][98304, 768, 1]npu:0" = PlaceHolder[target=mul_61]
#   %mm_10 : Tensor "f32[16384, 768][768, 1]npu:0" = PlaceHolder[target=mm_10]
#   %mm_12 : Tensor "f32[16384, 768][768, 1]npu:0" = PlaceHolder[target=mm_12]
#   %mm_14 : Tensor "f32[16384, 768][768, 1]npu:0" = PlaceHolder[target=mm_14]
#   %add_10 : Tensor "f32[128, 128, 768][98304, 768, 1]npu:0" = PlaceHolder[target=add_10]
#   %getitem_31 : Tensor "f32[128, 128, 1][128, 1, 1]npu:0" = PlaceHolder[target=getitem_31]
#   %getitem_32 : Tensor "f32[128, 128, 1][128, 1, 1]npu:0" = PlaceHolder[target=getitem_32]
#   %view_176 : Tensor "f32[128, 128, 768][98304, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_10, [128, 128, 768]), kwargs = {})
#   %add_19 : Tensor "f32[128, 128, 768][98304, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_61, %view_176), kwargs = {})
#   %view_180 : Tensor "f32[128, 128, 768][98304, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_12, [128, 128, 768]), kwargs = {})
#   %add_20 : Tensor "f32[128, 128, 768][98304, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_19, %view_180), kwargs = {})
#   %view_184 : Tensor "f32[128, 128, 768][98304, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_14, [128, 128, 768]), kwargs = {})
#   %add_21 : Tensor "f32[128, 128, 768][98304, 768, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_20, %view_184), kwargs = {})
#   %sub_17 : Tensor "f32[128, 128, 768][98304, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, %getitem_31), kwargs = {})
#   %mul_66 : Tensor "f32[128, 128, 768][98304, 768, 1]npu:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %getitem_32), kwargs = {})
#   %mul_72 : Tensor "f32[128, 128, 768][98304, 768, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_21, %mul_66), kwargs = {})
#   %sum_31 : Tensor "f32[768][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_72, [0, 1]), kwargs = {})
#   %sum_32 : Tensor "f32[768][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_21, [0, 1]), kwargs = {})
#   return %sum_31,%sum_32
# SchedulerNodes: [SchedulerNode(name='op65'), SchedulerNode(name='op66')]

'''


def eager_forward(buf32, buf50, buf54, buf58, add_10, getitem_31, getitem_32):
    view_1 = torch.ops.aten.reshape.default(buf50, [128, 128, 768])
    view_2 = torch.ops.aten.reshape.default(buf54, [128, 128, 768])
    view_3 = torch.ops.aten.reshape.default(buf58, [128, 128, 768])
    gradient_add_1 = torch.ops.aten.add.Tensor(buf32, view_1)
    gradient_add_2 = torch.ops.aten.add.Tensor(gradient_add_1, view_2)
    gradient_add_3 = torch.ops.aten.add.Tensor(gradient_add_2, view_3)
    centered = torch.ops.aten.sub.Tensor(add_10, getitem_31)
    normalized = torch.ops.aten.mul.Tensor(centered, getitem_32)
    weight_term = torch.ops.aten.mul.Tensor(gradient_add_3, normalized)
    weight_gradient = torch.ops.aten.sum.dim_IntList(weight_term, [0, 1])
    bias_gradient = torch.ops.aten.sum.dim_IntList(gradient_add_3, [0, 1])
    return weight_gradient, bias_gradient


def make_inputs(device):
    buf32 = _tensor((128, 128, 768), (98304, 768, 1), torch.float32, device, fill='normal')
    buf50 = _tensor((16384, 768), (768, 1), torch.float32, device, fill='normal')
    buf54 = _tensor((16384, 768), (768, 1), torch.float32, device, fill='normal')
    buf58 = _tensor((16384, 768), (768, 1), torch.float32, device, fill='normal')
    add_10 = _tensor((128, 128, 768), (98304, 768, 1), torch.float32, device, fill='normal')
    getitem_31 = _tensor((128, 128, 1), (128, 1, 1), torch.float32, device, fill='normal')
    getitem_32 = _tensor((128, 128, 1), (128, 1, 1), torch.float32, device, fill='positive')
    return (buf32, buf50, buf54, buf58, add_10, getitem_31, getitem_32,)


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
