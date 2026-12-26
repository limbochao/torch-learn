"""Independent repvgg BN kernel subgraph: original DSL, eager ATen and compile/eager comparison."""

import argparse
import json
import math
import operator
import os

import torch

ARTIFACT = {'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_copy__7',
 'model': 'repvgg_a2',
 'scenario': 'training',
 'variant': 'triton_no_layout_opt',
 'layout_optimization': False,
 'capture_category': 'acc_runs',
 'npu_kernel_type': 'simd_simt_mix',
 'selected_config': {'XBLOCK': 64,
                     'compile_mode': 'simt_only',
                     'multibuffer': False,
                     'split_axis': [0],
                     'split_blocks': [64],
                     'R0_BLOCK': 32,
                     'num_warps': 8,
                     'num_stages': 2,
                     'configs_hash': '647af73474d3d4bf2531abd2e86191875e8ddeef75415133fb6e83ab364c2440',
                     'found_by_coordesc': False,
                     'time_taken_ms': 0,
                     'triton_cache_hash': 'QTZ2YZ2I34HZTQWRM4BFDWQGZLGR2E6VRLXUMNTL67JRUPVK3C2A'},
 'source_wrapper': '/home/l30023782/PTA_213/torch_bench/cicd_perf_20261224/acc_runs/repvgg_a2_training_triton_no_layout_opt/inductor/g4/cg4j2uxypkk7klyxgmdxhaiddhte57mwa2qgddcth5b6nw4y7pjv.py',
 'wrapper_sha256': 'a5eab959180ca793a3dc914b54ab802bc79ce95020685e376155828b36b625e7',
 'dsl_sha256': 'd080ebfcb42097512cee6dd6ce9e7cf6786d1af05ab38a43192181d62438af2e',
 'original_launch': 'triton_red_fused__native_batch_norm_legit_functional_copy__7.run(buf365, buf363, '
                    'primals_341, primals_342, primals_341, buf367, primals_342, 1408, 392, '
                    'stream=raw_stream0)',
 'original_parameter_map': {'in_out_ptr0': 'buf365',
                            'in_ptr0': 'buf363',
                            'in_ptr1': 'primals_341',
                            'in_ptr2': 'primals_342',
                            'out_ptr1': 'primals_341',
                            'out_ptr3': 'buf367',
                            'out_ptr5': 'primals_342',
                            'xnumel': '1408',
                            'r0_numel': '392'},
 'original_stores': [{'parameter': 'in_out_ptr0',
                      'launch_arg': 'buf365',
                      'value': 'tmp5',
                      'layout': 'channel',
                      'shape': (1, 1408, 1, 1),
                      'stride': (1408, 1, 1408, 1408)},
                     {'parameter': 'out_ptr1',
                      'launch_arg': 'primals_341',
                      'value': 'tmp11',
                      'layout': 'channel',
                      'shape': (1408,),
                      'stride': (1,)},
                     {'parameter': 'out_ptr3',
                      'launch_arg': 'buf367',
                      'value': 'tmp22',
                      'layout': 'channel',
                      'shape': (1, 1408, 1, 1),
                      'stride': (1408, 1, 1, 1)},
                     {'parameter': 'out_ptr5',
                      'launch_arg': 'primals_342',
                      'value': 'tmp30',
                      'layout': 'channel',
                      'shape': (1408,),
                      'stride': (1,)}],
 'input_names': ['buf363', 'primals_341', 'primals_342'],
 'output_names': ['buf365', 'primals_341', 'buf367', 'primals_342'],
 'mutated_inputs': ['primals_341', 'primals_342'],
 'shape': (8, 1408, 7, 7),
 'xnumel': 1408,
 'r0_numel': 392,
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
    size_hints={'x': 2048, 'r0_': 512},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr1': '*fp32', 'out_ptr3': '*fp32', 'out_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_copy__7', 'mutated_arg_names': ['in_out_ptr0', 'in_ptr1', 'in_ptr2', 'out_ptr1', 'out_ptr5'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': set(), 'has_loadstore_with_contiguous_rdim': True, 'backend_hash': '91E57D0B4548E1C4B69719D71E4A6DC7716CF752312FD5A2B4909EBAE7CA076F', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': True, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': True, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_copy__7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, out_ptr1, out_ptr3, out_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1408
    r0_numel = 392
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
        r0_1 = (r0_index % 49)
        r0_2 = r0_index // 49
        tmp0 = tl.load(in_ptr0 + (r0_1 + 49*x0 + 68992*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tmp8 = tl.load(in_ptr1 + (x0), xmask)
    tmp4 = tl.full([1, 1], 392.0, tl.float32)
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
        r0_1 = (r0_index % 49)
        r0_2 = r0_index // 49
        tmp12 = tl.load(in_ptr0 + (r0_1 + 49*x0 + 68992*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp13 = tmp12 - tmp5
        tmp14 = tmp13 * tmp13
        tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
        tmp17 = _tmp16 + tmp15
        _tmp16 = tl.where(r0_mask & xmask, tmp17, _tmp16)
    tmp16 = tl.sum(_tmp16, 1)[:, None]
    tmp27 = tl.load(in_ptr2 + (x0), xmask)
    tmp18 = tl.full([1, 1], 392.0, tl.float32)
    tmp19 = (tmp16 / tmp18)
    tmp20 = tl.full([1, 1], 1e-05, tl.float32)
    tmp21 = tmp19 + tmp20
    tmp22 = libdevice.rsqrt(tmp21)
    tmp23 = tl.full([1, 1], 1.0025575447570332, tl.float32)
    tmp24 = tmp19 * tmp23
    tmp25 = tl.full([1, 1], 0.1, tl.float32)
    tmp26 = tmp24 * tmp25
    tmp28 = tl.full([1, 1], 0.9, tl.float32)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp26 + tmp29
    tl.store(out_ptr3 + (x0), tmp22, xmask)
    tl.store(out_ptr5 + (x0), tmp30, xmask)
'''

ORIGINAL_GRAPH_FRAGMENT = r'''%convolution_42 : Tensor "f32[8, 1408, 7, 7][68992, 49, 7, 1]npu:0" = PlaceHolder[target=convolution_42]
%buf364 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1408, 1408]npu:0" = PlaceHolder[target=buf364]
%buf365 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1408, 1408]npu:0" = PlaceHolder[target=buf365]
%copy__178 : Tensor "f32[1408][1]npu:0" = PlaceHolder[target=copy__178]
%add_335 : Tensor "f32[1408][1]npu:0" = PlaceHolder[target=add_335]
%buf366 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1408, 1408]npu:0" = PlaceHolder[target=buf366]
%copy__179 : Tensor "f32[1408][1]npu:0" = PlaceHolder[target=copy__179]
%add_336 : Tensor "f32[1408][1]npu:0" = PlaceHolder[target=add_336]
%var_mean_59 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_42, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
%getitem_119 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0"[num_users=3] = call_function[target=operator.getitem](args = (%var_mean_59, 1), kwargs = {})
%add_334 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_118, 1e-05), kwargs = {})
%rsqrt_59 : Tensor "f32[1, 1408, 1, 1][1408, 1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_334,), kwargs = {})
%squeeze_177 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_119, [0, 2, 3]), kwargs = {})
%mul_414 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_177, 0.1), kwargs = {})
%mul_415 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_341, 0.9), kwargs = {})
%add_335 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_414, %mul_415), kwargs = {})
%squeeze_179 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_118, [0, 2, 3]), kwargs = {})
%mul_416 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_179, 1.0025575447570332), kwargs = {})
%mul_417 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_416, 0.1), kwargs = {})
%mul_418 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_342, 0.9), kwargs = {})
%add_336 : Tensor "f32[1408][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_417, %mul_418), kwargs = {})
%copy__178 : Tensor "f32[1408][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_341, %add_335), kwargs = {})
%copy__179 : Tensor "f32[1408][1]npu:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_342, %add_336), kwargs = {})
return %buf364,%buf365,%add_335,%buf855,%buf366,%rsqrt_59,%add_336,%buf858'''

INPUT_SPECS = [{'name': 'buf363',
  'original_parameter': 'in_ptr0',
  'shape': (8, 1408, 7, 7),
  'stride': (68992, 49, 7, 1),
  'dtype': 'float32',
  'layout': 'nchw',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'DSL exact NCHW address arithmetic'},
 {'name': 'primals_341',
  'original_parameter': 'in_ptr1',
  'shape': (1408,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'normal',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'},
 {'name': 'primals_342',
  'original_parameter': 'in_ptr2',
  'shape': (1408,),
  'stride': (1,),
  'dtype': 'float32',
  'layout': 'channel',
  'fill': 'positive',
  'relu_input': False,
  'shape_source': 'wrapper allocation/benchmark metadata'}]

def eager_forward(buf363, primals_341, primals_342):
    tmp0 = buf363
    tmp1 = tmp0
    _tmp2 = tmp1
    tmp2 = torch.sum(_tmp2, dim=(0, 2, 3), keepdim=True)
    tmp8 = primals_341.reshape(1, 1408, 1, 1)
    tmp4 = 392.0
    tmp5 = (tmp2 / tmp4)
    tmp6 = 0.1
    tmp7 = (tmp5 * tmp6)
    tmp9 = 0.9
    tmp10 = (tmp8 * tmp9)
    tmp11 = (tmp7 + tmp10)
    tmp12 = buf363
    tmp13 = (tmp12 - tmp5)
    tmp14 = (tmp13 * tmp13)
    tmp15 = tmp14
    _tmp16 = tmp15
    tmp16 = torch.sum(_tmp16, dim=(0, 2, 3), keepdim=True)
    tmp27 = primals_342.reshape(1, 1408, 1, 1)
    tmp18 = 392.0
    tmp19 = (tmp16 / tmp18)
    tmp20 = 1e-05
    tmp21 = (tmp19 + tmp20)
    tmp22 = torch.rsqrt(tmp21)
    tmp23 = 1.0025575447570332
    tmp24 = (tmp19 * tmp23)
    tmp25 = 0.1
    tmp26 = (tmp24 * tmp25)
    tmp28 = 0.9
    tmp29 = (tmp27 * tmp28)
    tmp30 = (tmp26 + tmp29)
    primals_341.copy_(tmp11.reshape((1408,)))
    primals_342.copy_(tmp30.reshape((1408,)))
    output_0 = tmp5.reshape(-1).as_strided((1, 1408, 1, 1), (1408, 1, 1408, 1408))
    output_1 = primals_341
    output_2 = tmp22.reshape(-1).as_strided((1, 1408, 1, 1), (1408, 1, 1, 1))
    output_3 = primals_342
    return (output_0, output_1, output_2, output_3,)

def make_inputs(device):
    buf363 = _tensor((8, 1408, 7, 7), (68992, 49, 7, 1), torch.float32, device, fill='normal')
    primals_341 = _tensor((1408,), (1,), torch.float32, device, fill='normal')
    primals_342 = _tensor((1408,), (1,), torch.float32, device, fill='positive')
    return (buf363, primals_341, primals_342,)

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
