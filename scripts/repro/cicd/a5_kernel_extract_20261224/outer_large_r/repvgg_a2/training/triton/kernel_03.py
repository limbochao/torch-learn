"""Original large-r channels-last repvgg BN outer-reduction subgraph."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused__native_batch_norm_legit_func_17',
 'model': 'repvgg_a2',
 'scenario': 'training',
 'variant': 'triton',
 'layout_optimization': True,
 'capture_category': 'runs',
 'npu_kernel_type': 'simt_template',
 'selected_config': None,
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/runs/repvgg_a2_training_triton/debug/torch_compile_debug/run_2026_12_24_03_40_04_902804-pid_1181110/torchinductor/repvgg_a2__0_forward_1.0/output_code.py',
 'wrapper_sha256': '9af2694943c616f7a892110a4709089a052713fd13248f505f91ef45450f8372',
 'dsl_sha256': '4c09da0a08ce14c7e5277d6bfd1f5ed539513d291c604b22ce7d0fdbee381d33',
 'original_launch': 'triton_red_fused__native_batch_norm_legit_func_17.run(buf79, buf77, primals_45, '
                    'primals_46, primals_45, buf80, buf81, primals_46, 192, 100352, stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf79',
                            'in_ptr0': 'buf77',
                            'in_ptr1': 'primals_45',
                            'in_ptr2': 'primals_46',
                            'out_ptr1': 'primals_45',
                            'out_ptr2': 'buf80',
                            'out_ptr3': 'buf81',
                            'out_ptr5': 'primals_46',
                            'x0_numel': '192',
                            'r1_numel': '100352'},
 'original_stores': [{'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf79',
                      'value': 'tmp5',
                      'layout': 'channel',
                      'shape': (1, 192, 1, 1),
                      'stride': (192, 1, 192, 192)},
                     {'parameter': 'out_ptr1',
                      'launch_arg': 'primals_45',
                      'value': 'tmp11',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr2',
                      'launch_arg': 'buf80',
                      'value': 'tmp16',
                      'layout': 'channel',
                      'shape': (1, 192, 1, 1),
                      'stride': (192, 1, 192, 192)},
                     {'parameter': 'out_ptr3',
                      'launch_arg': 'buf81',
                      'value': 'tmp22',
                      'layout': 'channel',
                      'shape': (1, 192, 1, 1),
                      'stride': (192, 1, 192, 192)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'primals_46',
                      'value': 'tmp30',
                      'layout': 'channel',
                      'shape': (192,),
                      'stride': (1,)}],
 'input_names': ['buf77', 'primals_45', 'primals_46'],
 'output_names': ['buf79', 'primals_45', 'buf80', 'buf81', 'primals_46'],
 'mutated_inputs': ['primals_45', 'primals_46'],
 'shape': (128, 192, 28, 28),
 'input_stride': (150528, 1, 5376, 192),
 'batch_size': 128,
 'xnumel': 192,
 'r0_numel': 100352,
 'is_outer': True,
 'outer_by_layout': True,
 'persistent_reductions': False,
 'reduction_heuristic': 'reduction',
 'r_product': 100352,
 'profile_original_performance_run': [{'calls': 275,
                                       'duration_mean_us': 1754.3014145454545,
                                       'duration_median_us': 1750.537,
                                       'duration_min_us': 1692.365,
                                       'duration_max_us': 1936.823}],
 'input_source': 'deterministic_synthetic',
 'boundary_notes': ['Ordinary large-r outer reduction, not a persistent-reduction intersection sample.',
                    'Original performance-run batch and channels_last allocation strides are preserved; no '
                    'shape reduction.',
                    'Only three actual loaded tensors are inputs; adjacent convolution, weights and computed '
                    'placeholders are omitted.',
                    'Actual stores include unnormalized squared-deviation sum in out_ptr2, not just BN '
                    'variance/invstd.',
                    'Mean and squared-deviation sums, original constants and reduction order are lifted to '
                    'ATen; tile reduction trees need not be bit-identical.',
                    'Running mean/variance output pointers alias input state tensors; copy_ updates and '
                    'returned aliases are preserved.',
                    'Regenerated torch.compile code need not preserve the exact original kernel count or '
                    'backend-selected tiling.']}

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
    size_hints={'x0': 192, 'r1': 100352},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'out_ptr5': '*fp32', 'x0_numel': 'i32', 'r1_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__native_batch_norm_legit_func_17', 'mutated_arg_names': ['in_out_ptr0', 'in_ptr1', 'in_ptr2', 'out_ptr1', 'out_ptr5'], 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'split_axis': [0], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['x0', 'r1'], 'axis_static_values': (('x0', 192), ('r1', 100352)), 'low_dims': {0}, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_func_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, out_ptr1, out_ptr2, out_ptr3, out_ptr5, x0_numel, r1_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr, R1BLOCK_SUB : tl.constexpr):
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
            tmp0 = tl.load(in_ptr0 + (x0 + 192*r1), r1_mask & x0_mask, other=0.0)
            tmp1 = tl.reshape(tmp0, [R1BLOCK_SUB, X0BLOCK_SUB])
            tmp3 = _tmp2 + tmp1
            _tmp2 = tl.where(tl.reshape((r1_mask & x0_mask), [R1BLOCK_SUB, X0BLOCK_SUB]), tmp3, _tmp2)
        tmp2 = tl.sum(_tmp2, 0).reshape(1, X0BLOCK_SUB)
        tmp8 = tl.load(in_ptr1 + (x0), x0_mask)
        tmp4 = tl.full([1, 1], 100352.0, tl.float32)
        tmp5 = (tmp2 / tmp4)
        tmp6 = tl.full([1, 1], 0.1, tl.float32)
        tmp7 = tmp5 * tmp6
        tmp9 = tl.full([1, 1], 0.9, tl.float32)
        tmp10 = tmp8 * tmp9
        tmp11 = tmp7 + tmp10
        tl.store(in_out_ptr0 + (x0), tmp5, x0_mask)
        tl.store(out_ptr1 + (x0), tmp11, x0_mask)
        _tmp16 = tl.full([R1BLOCK_SUB, X0BLOCK_SUB], 0, tl.float32)
        for loop_r1 in range(loops_r1):
            r1 = (loop_r1 * R1BLOCK_SUB) + base_r1[:,None]
            r1_mask = r1 < r1_numel
            tmp12 = tl.load(in_ptr0 + (x0 + 192*r1), r1_mask & x0_mask, other=0.0)
            tmp13 = tmp12 - tmp5
            tmp14 = tmp13 * tmp13
            tmp15 = tl.reshape(tmp14, [R1BLOCK_SUB, X0BLOCK_SUB])
            tmp17 = _tmp16 + tmp15
            _tmp16 = tl.where(tl.reshape((r1_mask & x0_mask), [R1BLOCK_SUB, X0BLOCK_SUB]), tmp17, _tmp16)
        tmp16 = tl.sum(_tmp16, 0).reshape(1, X0BLOCK_SUB)
        tl.store(out_ptr2 + (x0 ), tmp16, x0_mask)
        tmp27 = tl.load(in_ptr2 + (x0), x0_mask)
        tmp18 = tl.full([1, 1], 100352.0, tl.float32)
        tmp19 = (tmp16 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tl.full([1, 1], 1.00000996502277, tl.float32)
        tmp24 = tmp19 * tmp23
        tmp25 = tl.full([1, 1], 0.1, tl.float32)
        tmp26 = tmp24 * tmp25
        tmp28 = tl.full([1, 1], 0.9, tl.float32)
        tmp29 = tmp27 * tmp28
        tmp30 = tmp26 + tmp29
        tl.store(out_ptr3 + (x0), tmp22, x0_mask)
        tl.store(out_ptr5 + (x0), tmp30, x0_mask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%convolution_6 : Tensor "f32[128, 192, 28, 28][150528, 1, 5376, 192]npu:0" = PlaceHolder[target=convolution_6]
%buf78 : Tensor "f32[1, 192, 1, 1][192, 1, 192, 192]npu:0" = PlaceHolder[target=buf78]
%getitem_15 : Tensor "f32[1, 192, 1, 1][192, 1, 192, 192]npu:0" = PlaceHolder[target=getitem_15]
%copy__22 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=copy__22]
%add_41 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=add_41]
%buf80 : Tensor "f32[1, 192, 1, 1][192, 1, 192, 192]npu:0" = PlaceHolder[target=buf80]
%copy__23 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=copy__23]
%add_42 : Tensor "f32[192][1]npu:0" = PlaceHolder[target=add_42]
%var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_6, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%add_40 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_14, 1e-05), kwargs = {})
%rsqrt_7 : Tensor "f32[1, 192, 1, 1][192, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_40,), kwargs = {})
%squeeze_21 : Tensor "f32[192][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_15, [0, 2, 3]), kwargs = {})
%mul_50 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_21, 0.1), kwargs = {})
%mul_51 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_45, 0.9), kwargs = {})
%add_41 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_50, %mul_51), kwargs = {})
%squeeze_23 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_14, [0, 2, 3]), kwargs = {})
%mul_52 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_23, 1.00000996502277), kwargs = {})
%mul_53 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_52, 0.1), kwargs = {})
%mul_54 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_46, 0.9), kwargs = {})
%add_42 : Tensor "f32[192][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_53, %mul_54), kwargs = {})
%copy__22 : Tensor "f32[192][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_45, %add_41), kwargs = {})
%copy__23 : Tensor "f32[192][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_46, %add_42), kwargs = {})
return %buf78,%getitem_15,%add_41,%buf506,%buf80,%rsqrt_7,%add_42,%buf509'''

INPUT_SPECS = [{'name': 'buf77',
  'original_parameter': 'in_ptr0',
  'shape': (128, 192, 28, 28),
  'stride': (150528, 1, 5376, 192),
  'dtype': 'float32',
  'fill': 'normal',
  'shape_source': 'exact wrapper allocation/benchmark metadata'},
 {'name': 'primals_45',
  'original_parameter': 'in_ptr1',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'fill': 'normal',
  'shape_source': 'exact wrapper allocation/benchmark metadata'},
 {'name': 'primals_46',
  'original_parameter': 'in_ptr2',
  'shape': (192,),
  'stride': (1,),
  'dtype': 'float32',
  'fill': 'positive',
  'shape_source': 'exact wrapper allocation/benchmark metadata'}]

def eager_forward(input_tensor, running_mean, running_variance):
    mean_sum = torch.sum(input_tensor, dim=(0, 2, 3), keepdim=True)
    mean = mean_sum / 100352.0
    new_running_mean = mean.reshape(-1) * 0.1 + running_mean * 0.9
    centered = input_tensor - mean
    squared_deviation = centered * centered
    squared_deviation_sum = torch.sum(squared_deviation, dim=(0, 2, 3), keepdim=True)
    variance = squared_deviation_sum / 100352.0
    inverse_std = torch.rsqrt(variance + 1e-5)
    unbiased_variance = variance * 1.00000996502277
    new_running_variance = unbiased_variance.reshape(-1) * 0.1 + running_variance * 0.9
    running_mean.copy_(new_running_mean)
    running_variance.copy_(new_running_variance)
    output_0 = mean.reshape(-1).as_strided((1, 192, 1, 1), (192, 1, 192, 192))
    output_1 = running_mean
    output_2 = squared_deviation_sum.reshape(-1).as_strided((1, 192, 1, 1), (192, 1, 192, 192))
    output_3 = inverse_std.reshape(-1).as_strided((1, 192, 1, 1), (192, 1, 192, 192))
    output_4 = running_variance
    return (output_0, output_1, output_2, output_3, output_4,)

def make_inputs(device):
    input_tensor = _tensor((128, 192, 28, 28), (150528, 1, 5376, 192), torch.float32, device, fill='normal')
    running_mean = _tensor((192,), (1,), torch.float32, device, fill='normal')
    running_variance = _tensor((192,), (1,), torch.float32, device, fill='positive')
    return (input_tensor, running_mean, running_variance)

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
