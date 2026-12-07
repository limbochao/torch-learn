"""CUDA Norm 性能测试，包含与 NPU 性能测试一致的 86 个用例。"""

import atexit
import csv
import sys
from collections import defaultdict
from datetime import datetime
from math import isfinite
from pathlib import Path

import pytest
import torch
from torch import empty_strided
from torch._dynamo.testing import rand_strided

_SCRIPTS_ROOT = str(Path(__file__).resolve().parents[2])
if _SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, _SCRIPTS_ROOT)

from tools.cuda_profiler import CudaProfileParser, TorchCudaProfiler

EPSILON = 1e-6
_PROF_ACTIVE_ITERS = 10
_WELFORD_DEGRADE_THRESHOLD = 5.0
_WELFORD_MODE = "默认"

# 这些用例要求 torch.compile 捕获完整的 forward。
_FULLGRAPH_CASES = {
    "zj_djw_multi2ln_64_1",
    "zj_djw_multi2ln_64_64",
    "zj_djw_multi4ln_32_32",
    "zj_djw_multi4ln_64_64",
}

_RESULT_DIR = Path.cwd() / f"result_{datetime.now():%Y%m%d_%H%M%S}"
_PERF_RESULTS = []


@pytest.fixture(scope="module")
def norm_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        pytest.fail("CUDA profiler is unavailable")
    torch.cuda.set_device(0)
    return "cuda:0"


def _write_perf_summary_csv():
    if not _PERF_RESULTS:
        return
    csv_path = _RESULT_DIR / "perf_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["用例名", "规约轴长度", "welford开关",
                         "inductor性能时间(us)", "eager性能时间(us)", "性能比值(%)"])
        for name, rnumel, inductor_us, eager_us in _PERF_RESULTS:
            ratio = eager_us / inductor_us * 100
            writer.writerow([name, rnumel, _WELFORD_MODE, f"{inductor_us:.3f}", f"{eager_us:.3f}", f"{ratio:.2f}"])
    print(f"\n[perf summary] CSV 已输出: {csv_path}")


atexit.register(_write_perf_summary_csv)


def profile_forward(fn, args, prof_dir):
    """从一轮 CUDA trace 统计 10 次有效 forward 内的 kernel 时间。"""
    wait, warmup, skip_first = 1, 1, 1
    first_active_step = skip_first + wait + warmup
    last_active_step = first_active_step + _PROF_ACTIVE_ITERS
    profiler = TorchCudaProfiler(
        prof_dir, wait=wait, warmup=warmup, active=_PROF_ACTIVE_ITERS, repeat=1,
        skip_first=skip_first, activities=("CUDA",),
    )
    with profiler.profile() as prof:
        for step in range(1, 17):
            _ = fn(*args)
            if step in (first_active_step, last_active_step):
                torch.cuda.synchronize()
            prof.step()

    if len(profiler.trace_paths) != 1:
        raise ValueError(f"Expected one CUDA profiler trace in {prof_dir}, found {len(profiler.trace_paths)}")
    records = CudaProfileParser(profiler.trace_paths[0]).kernel_records()
    if not records or any(not isfinite(record.duration) or record.duration < 0 for record in records):
        raise ValueError(f"Missing or invalid CUDA kernel durations in {prof_dir}")
    if len(records) % _PROF_ACTIVE_ITERS:
        raise ValueError(
            f"Incomplete profiler window in {prof_dir}: "
            f"kernel_details count={len(records)}, expected {_PROF_ACTIVE_ITERS} complete forwards"
        )

    durations_by_name = defaultdict(list)
    for record in records:
        durations_by_name[record.kernel_name].append(record.duration)
    totals = {name: sum(durations) for name, durations in durations_by_name.items()}
    total_us = sum(totals.values())
    if total_us <= 0:
        raise ValueError(f"No positive device time in {prof_dir}")

    with (prof_dir / "kernel_details.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Name", "Duration(us)", "Grid", "Block"))
        writer.writerows((record.kernel_name, record.duration, record.grid, record.block) for record in records)

    op_rows = []
    with (prof_dir / "op_statistic.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("OP Type", "Count", "Total Time(us)", "Avg Time(us)", "Ratio(%)"))
        for name in sorted(totals, key=totals.get, reverse=True):
            count = len(durations_by_name[name])
            elapsed = totals[name]
            row = (name, count, elapsed, elapsed / count, elapsed / total_us * 100)
            writer.writerow(row)
            op_rows.append(row)
    return total_us / _PROF_ACTIVE_ITERS, op_rows


def _print_statistics(ops_label, time_label, device_time_us, op_rows):
    print(f"  === {ops_label} 算子统计 (共 {len(op_rows)} 个算子) ===")
    for name, count, total, avg, ratio in op_rows:
        print(f"    {name:50s} count={count:3d}  avg={avg:.3f}us  total={total:.3f}us  ratio={ratio:.3f}%")
    print(f"  {time_label} 单次迭代平均总耗时 (Total Time求和/{_PROF_ACTIVE_ITERS}): {device_time_us:.3f} us")


def run_perf_compare(tag, forward, args, dtype, shape, rnumel=None):
    """总是采集 eager 和 CUDA Inductor，Welford 由上游 Inductor 选择。"""
    if rnumel is None:
        rnumel = int(shape.rstrip("xX").rsplit("x", 1)[-1]) if isinstance(shape, str) else shape[-1]

    print(f"\n[{tag}] dtype={dtype}, shape={shape}")
    for _ in range(3):
        _ = forward(*args)
    torch.cuda.synchronize()
    eager_us, eager_ops = profile_forward(forward, args, _RESULT_DIR / f"prof_eager_{tag}")
    _print_statistics("Eager", "Eager", eager_us, eager_ops)

    torch._dynamo.reset()
    compiled_fn = torch.compile(forward, backend="inductor", fullgraph=tag in _FULLGRAPH_CASES)
    for _ in range(3):
        _ = compiled_fn(*args)
    torch.cuda.synchronize()
    inductor_us, inductor_ops = profile_forward(compiled_fn, args, _RESULT_DIR / f"prof_inductor_{tag}")
    _print_statistics(
        f"Inductor welford {_WELFORD_MODE}", f"Inductor(welford {_WELFORD_MODE})", inductor_us, inductor_ops,
    )
    degrade = (inductor_us - eager_us) / eager_us * 100
    print(f"  Inductor(welford {_WELFORD_MODE}) degrade vs eager: {degrade:.1f}% "
          f"(eager={eager_us:.3f}us, inductor={inductor_us:.3f}us)")

    _PERF_RESULTS.append((tag, rnumel, inductor_us, eager_us))
    assert inductor_us <= eager_us * (1 + _WELFORD_DEGRADE_THRESHOLD / 100), (
        f"Inductor(welford {_WELFORD_MODE}) performance regression vs eager ({tag}): "
        f"degrade={degrade:.1f}% (require <= {_WELFORD_DEGRADE_THRESHOLD}%), "
        f"eager={eager_us:.3f}us, inductor={inductor_us:.3f}us"
    )


# 用例的算子链、输入与规约长度沿用 test_welford_norm_perf_npu.py。
# 本文件定义 CUDA 用例并在分配输入前选择 CUDA 设备。

def forward_batchnorm(x, weight, bias):
    return torch.nn.functional.batch_norm(
        x, None, None, weight, bias, training=True, momentum=0.0, eps=EPSILON)


def forward_groupnorm(x, weight, bias):
    return torch.nn.functional.group_norm(x, 8, weight, bias, EPSILON)


def forward_instancenorm(x):
    return torch.nn.functional.instance_norm(x, eps=EPSILON)


def forward_full_var_mean(x):
    # 全归约: r轴为全量规约轴, x轴等于1 (整张量规约出标量)
    return torch.var_mean(x, correction=0, keepdim=False)


def forward_layernorm(x, weight, bias):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, EPSILON)


# ============================================================
# 测试用例
# ============================================================

# -------------------- LayerNorm --------------------

@pytest.mark.norm_welford_perf
@pytest.mark.ai_generated
def test_TC_LN_PERF_001_layernorm_perf(norm_device):
    """
    TC_LN_PERF_001: LayerNorm 性能对比 (大规约).
    shape: (4, 2048, 8192), 规约维 8192, dtype=float32.
    """
    dtype = torch.float32
    shape = (4, 2048, 8192)
    x = torch.randn(shape, device=norm_device, dtype=dtype) * 0.1
    weight = torch.randn(shape[-1], device=norm_device, dtype=dtype) * 0.1
    bias = torch.randn(shape[-1], device=norm_device, dtype=dtype) * 0.1

    run_perf_compare("layernorm", forward_layernorm, (x, weight, bias), dtype, shape)


@pytest.mark.norm_welford_perf
@pytest.mark.ai_generated
def test_TC_LN_PERF_002_layernorm_large_reduction_perf(norm_device):
    """
    TC_LN_PERF_002: LayerNorm 大规约性能 (rnumel=8192).
    shape: (2, 4096, 8192), dtype=float32.
    """
    dtype = torch.float32
    shape = (2, 4096, 8192)
    x = torch.randn(shape, device=norm_device, dtype=dtype) * 0.1
    weight = torch.randn(shape[-1], device=norm_device, dtype=dtype) * 0.1
    bias = torch.randn(shape[-1], device=norm_device, dtype=dtype) * 0.1

    run_perf_compare(
        "layernorm_large", forward_layernorm, (x, weight, bias), dtype, shape)


# -------------------- BatchNorm --------------------

@pytest.mark.norm_welford_perf
@pytest.mark.ai_generated
def test_TC_BN_PERF_001_batchnorm_perf(norm_device):
    """
    TC_BN_PERF_001: BatchNorm 性能对比.
    training 模式按通道规约.
    shape: (32, 64, 16, 16), 规约维 = N*H*W = 8192 (> 4096, < 10000), dtype=float32.
    """
    dtype = torch.float32
    shape = (32, 64, 16, 16)  # NCHW
    x = torch.randn(shape, device=norm_device, dtype=dtype) * 0.1
    weight = torch.randn(shape[1], device=norm_device, dtype=dtype) * 0.1
    bias = torch.randn(shape[1], device=norm_device, dtype=dtype) * 0.1

    run_perf_compare("batchnorm", forward_batchnorm, (x, weight, bias), dtype, shape,
                     rnumel=shape[0] * shape[2] * shape[3])


@pytest.mark.norm_welford_perf
@pytest.mark.ai_generated
def test_TC_BN_PERF_002_batchnorm_large_reduction_perf(norm_device):
    """
    TC_BN_PERF_002: BatchNorm 大规约性能 (每通道规约维 = N*H*W = 16*24*24 = 9216).
    shape: (16, 256, 24, 24), dtype=float32.
    """
    dtype = torch.float32
    shape = (16, 256, 24, 24)  # NCHW
    x = torch.randn(shape, device=norm_device, dtype=dtype) * 0.1
    weight = torch.randn(shape[1], device=norm_device, dtype=dtype) * 0.1
    bias = torch.randn(shape[1], device=norm_device, dtype=dtype) * 0.1

    run_perf_compare("batchnorm_large", forward_batchnorm, (x, weight, bias), dtype, shape,
                     rnumel=shape[0] * shape[2] * shape[3])


# -------------------- GroupNorm --------------------

@pytest.mark.norm_welford_perf
@pytest.mark.ai_generated
def test_TC_GN_PERF_001_groupnorm_perf(norm_device):
    """
    TC_GN_PERF_001: GroupNorm 性能对比.
    num_groups=8, 每组规约维 = C/G*H*W = 16*24*24 = 9216 (> 4096, < 10000), dtype=float32.
    """
    dtype = torch.float32
    shape = (16, 128, 24, 24)  # NCHW, num_groups=8
    x = torch.randn(shape, device=norm_device, dtype=dtype) * 0.1
    weight = torch.randn(shape[1], device=norm_device, dtype=dtype) * 0.1
    bias = torch.randn(shape[1], device=norm_device, dtype=dtype) * 0.1

    run_perf_compare("groupnorm", forward_groupnorm, (x, weight, bias), dtype, shape,
                     rnumel=shape[1] // 8 * shape[2] * shape[3])


@pytest.mark.norm_welford_perf
@pytest.mark.ai_generated
def test_TC_GN_PERF_002_groupnorm_large_reduction_perf(norm_device):
    """
    TC_GN_PERF_002: GroupNorm 大规约性能 (每组规约维 = 32*16*16 = 8192 > 4096, < 10000).
    shape: (8, 256, 16, 16), num_groups=8, dtype=float32.
    """
    dtype = torch.float32
    shape = (8, 256, 16, 16)  # NCHW, num_groups=8
    x = torch.randn(shape, device=norm_device, dtype=dtype) * 0.1
    weight = torch.randn(shape[1], device=norm_device, dtype=dtype) * 0.1
    bias = torch.randn(shape[1], device=norm_device, dtype=dtype) * 0.1

    run_perf_compare("groupnorm_large", forward_groupnorm, (x, weight, bias), dtype, shape,
                     rnumel=shape[1] // 8 * shape[2] * shape[3])


# -------------------- InstanceNorm --------------------

@pytest.mark.norm_welford_perf
@pytest.mark.ai_generated
def test_TC_IN_PERF_001_instancenorm_perf(norm_device):
    """
    TC_IN_PERF_001: InstanceNorm 性能对比 (大规约).
    每样本每通道独立规约 (H*W), dtype=float32.
    shape: (8, 64, 80, 80), 规约维 = H*W = 6400.
    """
    dtype = torch.float32
    shape = (8, 64, 80, 80)  # NCHW
    x = torch.randn(shape, device=norm_device, dtype=dtype) * 0.1

    run_perf_compare("instancenorm", forward_instancenorm, (x,), dtype, shape,
                     rnumel=shape[-2] * shape[-1])


@pytest.mark.norm_welford_perf
@pytest.mark.ai_generated
def test_TC_IN_PERF_002_instancenorm_large_reduction_perf(norm_device):
    """
    TC_IN_PERF_002: InstanceNorm 大规约性能 (规约维 = H*W = 96*96 = 9216 > 4096, < 10000).
    shape: (4, 32, 96, 96), dtype=float32.
    """
    dtype = torch.float32
    shape = (4, 32, 96, 96)  # NCHW
    x = torch.randn(shape, device=norm_device, dtype=dtype) * 0.1

    run_perf_compare("instancenorm_large", forward_instancenorm, (x,), dtype, shape,
                     rnumel=shape[-2] * shape[-1])


# -------------------- 全归约 --------------------

@pytest.mark.norm_welford_perf
@pytest.mark.ai_generated
def test_TC_FULL_PERF_001_full_reduction_perf(norm_device):
    """
    TC_FULL_PERF_001: 全归约性能 — r轴为全量规约轴, x轴等于1.
    torch.var_mean(x, dim=None) 整张量规约出标量.
    shape: (2, 4096), 全量 8192 元素, dtype=float32.
    """
    dtype = torch.float32
    shape = (2, 4096)
    x = torch.randn(shape, device=norm_device, dtype=dtype) * 0.1

    run_perf_compare("full_reduction", forward_full_var_mean, (x,), dtype, shape,
                     rnumel=shape[0] * shape[1])


# -------------------- 尾块 (大数吃小数) --------------------

@pytest.mark.norm_welford_perf
@pytest.mark.ai_generated
def test_TC_TAIL_PERF_001_tail_block_perf(norm_device):
    """
    TC_TAIL_PERF_001: 尾块非整除规约性能 — rnumel=8191 触发尾块 mask.
    载体 layernorm, 大均值输入 (10000+randn, 大数吃小数场景).
    shape: (2, 4096, 8191), dtype=float32.
    """
    dtype = torch.float32
    shape = (2, 4096, 8191)
    x = (10000.0 + torch.randn(shape, device=norm_device, dtype=torch.float32)).to(dtype)
    weight = torch.randn(shape[-1], device=norm_device, dtype=dtype) * 0.1
    bias = torch.randn(shape[-1], device=norm_device, dtype=dtype) * 0.1

    run_perf_compare(
        "tail_block", forward_layernorm, (x, weight, bias), dtype, shape)


# ============================================================
# LayerNorm-family 集成用例
# 用例定义已内置 (自 norm.py 合入), 不依赖 norm.py 文件:
#   覆盖 modelA x5 / modelE1 x5 / qcv3 x3 / welford x1 / cvr_stack x3 /
#   cvr_add_permute x6 / union_ln_mm x1 / union_residual_ln1 x2 /
#   union_residual_ln2 x2 / zj_inlined x37  (合计 65 条, norm.py 实收口径)
# 用例保留来源算子链，归约维度按性能测试形状设置。
# ============================================================

# ===========================================================================
# Forward factory functions
# ===========================================================================

def make_forward_modelA(y0_numel, eps=EPSILON):
    """输入 (Y0, 512, 64, 16) 经 permute、clone 和 view 后，对 (Y0, 64, 8192) 做 LayerNorm。"""
    def forward(view_9, arg9_1, arg10_1):
        permute_3 = torch.ops.aten.permute.default(view_9, [0, 2, 1, 3]); view_9 = None
        clone_6 = torch.ops.aten.clone.default(permute_3, memory_format=torch.contiguous_format); permute_3 = None
        view_10 = torch.ops.aten.view.default(clone_6, [y0_numel, 64, 8192]); clone_6 = None
        output, _, _ = torch.ops.aten.native_layer_norm.default(view_10, [8192], arg9_1, arg10_1, eps)
        return output
    return forward


def make_forward_modelE1(y0_numel, eps=EPSILON):
    """将 (Y0, 80, 8192) 视为 (Y0, 1024, 80, 8)，转置后合并 1024 和 8 两维做 LayerNorm。"""
    def forward(arg0_1, arg1_1, arg2_1, arg3_1):
        view = torch.ops.aten.view.default(arg0_1, [-1, 1024, 80, 8]); arg0_1 = None
        permute = torch.ops.aten.permute.default(view, [0, 2, 1, 3]); view = None
        clone = torch.ops.aten.clone.default(permute, memory_format=torch.contiguous_format); permute = None
        view_1 = torch.ops.aten.view.default(clone, [y0_numel, 80, 8192]); clone = None
        result, _, _ = torch.ops.aten.native_layer_norm.default(view_1, [8192], arg1_1, arg2_1, eps)
        return result
    return forward


def forward_qcv3_dual_reduction(x, bmm, bias1, w1, b1, w2, b2):
    """两次 LayerNorm 间将 (512, 1024, 80, 8) 转置为 (512, 80, 1024, 8)，再合并末两维。"""
    value = torch.ops.aten.add.Tensor(bmm, bias1)
    value = torch.ops.aten.permute.default(value, [1, 0, 2])
    value = torch.ops.aten.add.Tensor(x, value)
    ln1_out, mean, rstd = torch.ops.aten.native_layer_norm.default(value, [8192], w1, b1, 1e-6)
    transposed = ln1_out.view(512, 1024, 80, 8).permute(0, 2, 1, 3).reshape(512, 80, 8192)
    out, _, _ = torch.ops.aten.native_layer_norm.default(transposed, [8192], w2, b2, 1e-6)
    return out, mean, rstd


def make_forward_qcv3_hotspot(shape, eps=EPSILON):
    """qcv3 hotspot: two consecutive native_layer_norm([8192]). 规约轴已放大至>4096 (512->8192)."""
    norm_shape = [shape[-1]]
    def forward(input_tensor, weight_1, bias_1, weight_2, bias_2):
        first = torch.ops.aten.native_layer_norm.default(input_tensor, norm_shape, weight_1, bias_1, eps)[0]
        second = torch.ops.aten.native_layer_norm.default(first, norm_shape, weight_2, bias_2, eps)[0]
        return first, second
    return forward


def make_forward_welford(normalized_shape, eps=EPSILON):
    """welford: simple native_layer_norm (representative case)."""
    def forward(x, weight, bias):
        return torch.ops.aten.native_layer_norm.default(x, normalized_shape, weight, bias, eps)[0]
    return forward


# --- zj_model cases (from zj_model_native_layernorm_forward_cases_20261120) ---

def make_forward_cvr_stack(eps=1e-9):
    """cvr_stack: native_layer_norm on stacked tensor [ROWS, AUX, 8192], no weight/bias.
    规约轴放大至>4096且<10000 (1536->8192)."""
    def forward(x):
        return torch.ops.aten.native_layer_norm.default(x, [8192], None, None, eps)
    return forward


def make_forward_cvr_add_permute(eps=1e-9):
    """cvr_add_permute: add + permute(1,0,2) + native_layer_norm([8192]), no weight/bias.
    规约轴已放大至>4096 (1024->8192)."""
    def forward(x, bias):
        value = torch.ops.aten.permute.default(torch.ops.aten.add.Tensor(x, bias), [1, 0, 2])
        return torch.ops.aten.native_layer_norm.default(value, [8192], None, None, eps)
    return forward


def make_forward_union_ln_mm(rows, eps=1e-4):
    """对输入做 LayerNorm，再乘以 (768, 8192) 布局的权重转置。"""
    def forward(x, weight, bias, linear_weight):
        normalized = torch.ops.aten.native_layer_norm.default(x, [8192], weight, bias, eps)[0]
        return torch.ops.aten.mm.default(normalized.reshape(rows, 8192), linear_weight.t())
    return forward


def make_forward_union_residual_ln1(rows, eps=1e-4):
    """union_residual_ln1: (mm + bias).reshape(rows,1,8192) + residual, then native_layer_norm([8192]).
    规约轴放大至>4096且<10000 (768->8192)."""
    def forward(mm, mm_bias, residual, weight, bias):
        value = (mm + mm_bias).reshape(rows, 1, 8192) + residual
        return torch.ops.aten.native_layer_norm.default(value, [8192], weight, bias, eps)
    return forward


def make_forward_union_residual_ln2(rows, eps=1e-4):
    """union_residual_ln2: two (mm + bias) chains + residual, then native_layer_norm([8192]).
    规约轴放大至>4096且<10000 (768->8192)."""
    def forward(mm0, bias0, mm1, bias1, residual, weight, bias):
        first = (mm0 + bias0).reshape(rows, 1, 8192) + residual
        value = (mm1 + bias1).reshape(rows, 1, 8192) + first
        return torch.ops.aten.native_layer_norm.default(value, [8192], weight, bias, eps)
    return forward


# ==============================================================================
# zj_models INLINED cases — FULLY SELF-CONTAINED (no external file deps)
# Each case has its own forward + make_inputs function hardcoded below.
# ==============================================================================

def _contiguous_stride(shape):
    """Compute contiguous strides for a shape."""
    strides = []
    s = 1
    for dim in reversed(shape):
        strides.append(s)
        s *= dim
    return list(reversed(strides))


# --- Original 28 cases: input construction functions ---

def make_inputs_modelA(y0_numel, dtype, device_str):
    """Construct modelA inputs: 4D view tensor + weight + bias."""
    reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
    arg10_1 = rand_strided((8192,), (1,), device=device_str, dtype=dtype)            # bias
    arg9_1 = rand_strided((8192,), (1,), device=device_str, dtype=dtype)             # weight
    buf3 = empty_strided((y0_numel, 64, 8192), (524288, 8192, 1), device=device_str, dtype=dtype)
    buf39 = reinterpret_tensor(buf3, (y0_numel, 512, 64, 16), (524288, 16, 8192, 1), 0)
    return (buf39, arg9_1, arg10_1)


def make_inputs_modelE1(y0_numel, dtype, device_str):
    """Construct modelE1 inputs: 3D tensor + weight + bias + unused tensor."""
    arg0_1 = rand_strided((y0_numel, 80, 8192), (655360, 8192, 1), device=device_str, dtype=dtype)
    arg1_1 = rand_strided((8192,), (1,), device=device_str, dtype=dtype)             # weight
    arg2_1 = rand_strided((8192,), (1,), device=device_str, dtype=dtype)             # bias
    arg3_1 = rand_strided((80, 8192, 80), (655360, 80, 1), device=device_str, dtype=dtype)  # unused
    return (arg0_1, arg1_1, arg2_1, arg3_1)


def make_inputs_qcv3_dual(dtype, device_str):
    """Construct qcv3 dual-reduction inputs (BATCH=512)."""
    batch = 512
    return (
        rand_strided((batch, 80, 8192), (80 * 8192, 8192, 1), device=device_str, dtype=dtype),
        rand_strided((80, batch, 8192), (batch * 8192, 8192, 1), device=device_str, dtype=dtype),
        rand_strided((80, 1, 8192), (8192, 8192, 1), device=device_str, dtype=dtype),
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),
    )


def make_inputs_qcv3_hotspot(shape, dtype, device_str):
    """Construct qcv3 hotspot inputs."""
    norm_dim = shape[-1]
    return (
        rand_strided(shape, (shape[-1], 1), device=device_str, dtype=dtype),
        rand_strided((norm_dim,), (1,), device=device_str, dtype=dtype),
        rand_strided((norm_dim,), (1,), device=device_str, dtype=dtype),
        rand_strided((norm_dim,), (1,), device=device_str, dtype=dtype),
        rand_strided((norm_dim,), (1,), device=device_str, dtype=dtype),
    )


def make_inputs_welford(shape, normalized_shape, dtype, device_str):
    """Construct welford inputs."""
    strides = []
    stride = 1
    for s in reversed(shape):
        strides.append(stride)
        stride *= s
    strides = tuple(reversed(strides))
    return (
        rand_strided(shape, strides, device=device_str, dtype=dtype),
        rand_strided(tuple(normalized_shape), (1,), device=device_str, dtype=dtype),
        rand_strided(tuple(normalized_shape), (1,), device=device_str, dtype=dtype),
    )


def make_inputs_cvr_stack(rows, aux, dtype, device_str):
    """Construct cvr_stack inputs: x [ROWS, AUX, 8192]."""
    return (
        rand_strided((rows, aux, 8192), (aux * 8192, 8192, 1), device=device_str, dtype=dtype),
    )


def make_inputs_cvr_add_permute(rows, aux, dtype, device_str):
    """Construct cvr_add_permute inputs: x [AUX, ROWS, 8192] + bias [AUX, 1, 8192]."""
    return (
        rand_strided((aux, rows, 8192), (rows * 8192, 8192, 1), device=device_str, dtype=dtype),
        rand_strided((aux, 1, 8192), (8192, 8192, 1), device=device_str, dtype=dtype),
    )


def make_inputs_union_ln_mm(rows, dtype, device_str):
    """Construct union_ln_mm inputs: x [ROWS,1,8192] + weight/bias [8192] + linear_weight [768,8192]."""
    return (
        rand_strided((rows, 1, 8192), (8192, 8192, 1), device=device_str, dtype=dtype),
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),
        rand_strided((768, 8192), (8192, 1), device=device_str, dtype=dtype),
    )


def make_inputs_union_residual_ln1(rows, dtype, device_str):
    """Construct union_residual_ln1 inputs.

    residual has transposed stride (8192, rows*8192, 1) for shape (rows, 1, 8192).
    """
    bare_device = device_str.split(":")[0]
    residual = empty_strided((rows, 1, 8192), (8192, rows * 8192, 1), device=bare_device, dtype=dtype)
    residual.normal_()
    return (
        rand_strided((rows, 8192), (8192, 1), device=device_str, dtype=dtype),       # mm
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),                # mm_bias
        residual,                                                                   # residual
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),                # weight
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),                # bias
    )


def make_inputs_union_residual_ln2(rows, dtype, device_str):
    """Construct union_residual_ln2 inputs (two mm chains + residual)."""
    bare_device = device_str.split(":")[0]
    residual = empty_strided((rows, 1, 8192), (8192, rows * 8192, 1), device=bare_device, dtype=dtype)
    residual.normal_()
    return (
        rand_strided((rows, 8192), (8192, 1), device=device_str, dtype=dtype),       # mm0
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),                # bias0
        rand_strided((rows, 8192), (8192, 1), device=device_str, dtype=dtype),       # mm1
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),                # bias1
        residual,                                                                   # residual
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),                # weight
        rand_strided((8192,), (1,), device=device_str, dtype=dtype),                # bias
    )


# --- Auto-generated inlined zj_models cases (self-contained, no external deps) ---

def forward_zj_v306_ln256_744x256(arg686_1, arg687_1, mul_1437):
    native_layer_norm_40 = torch.ops.aten.native_layer_norm.default(mul_1437, [8192], arg686_1, arg687_1, 1e-06)
    getitem_158 = native_layer_norm_40[0]
    return (getitem_158,)

def make_inputs_zj_v306_ln256_744x256(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([744, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_v306_ln512_2461x512(arg539_1, arg540_1, mul_467):
    native_layer_norm_15 = torch.ops.aten.native_layer_norm.default(mul_467, [8192], arg539_1, arg540_1, 1e-06)
    getitem_58 = native_layer_norm_15[0]
    return (getitem_58,)

def make_inputs_zj_v306_ln512_2461x512(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([2461, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_v306_multi2ln_64_2461x8x64(arg503_1, arg504_1, arg505_1, arg506_1, view_256, view_257):
    native_layer_norm_8 = torch.ops.aten.native_layer_norm.default(view_256, [8192], arg503_1, arg504_1, 1e-06)
    getitem_31 = native_layer_norm_8[0]
    native_layer_norm_9 = torch.ops.aten.native_layer_norm.default(view_257, [8192], arg505_1, arg506_1, 1e-06)
    getitem_34 = native_layer_norm_9[0]
    return (getitem_31, getitem_34)

def make_inputs_zj_v306_multi2ln_64_2461x8x64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([2461, 8, 8192], torch.float16)  # contiguous
    _inp5 = _rand([2461, 8, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v306_multi2ln_64_5856x1x64(arg1189_1, arg1190_1, arg1191_1, arg1192_1, view_468, view_469):
    native_layer_norm_116 = torch.ops.aten.native_layer_norm.default(view_468, [8192], arg1189_1, arg1190_1, 1e-06)
    getitem_482 = native_layer_norm_116[0]
    native_layer_norm_117 = torch.ops.aten.native_layer_norm.default(view_469, [8192], arg1191_1, arg1192_1, 1e-06)
    getitem_485 = native_layer_norm_117[0]
    return (getitem_482, getitem_485)

def make_inputs_zj_v306_multi2ln_64_5856x1x64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([5856, 1, 8192], torch.float16)  # contiguous
    _inp5 = _rand([5856, 1, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v306_ln512_512(arg508_1, arg509_1, arg510_1, getitem_25, mm_default_173):
    add_tensor_174 = torch.ops.aten.add.Tensor(arg508_1, mm_default_173)
    add_133 = torch.ops.aten.add.Tensor(add_tensor_174, getitem_25)
    div_84 = torch.ops.aten.div.Tensor(add_133, 50)
    tanh_15 = torch.ops.aten.tanh.default(div_84)
    mul_256 = torch.ops.aten.mul.Tensor(50, tanh_15)
    native_layer_norm_10 = torch.ops.aten.native_layer_norm.default(mul_256, [8192], arg509_1, arg510_1, 1e-06)
    getitem_40 = native_layer_norm_10[0]
    return (mul_256, getitem_40)

def make_inputs_zj_v306_ln512_512(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([2461, 8192], torch.float16)  # contiguous
    _inp4 = _rand([2461, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4,)

def forward_zj_v306_multi2ln_32_744x8x32(arg716_1, arg717_1, arg718_1, arg719_1, view_311, view_312):
    native_layer_norm_45 = torch.ops.aten.native_layer_norm.default(view_311, [8192], arg716_1, arg717_1, 1e-06)
    getitem_176 = native_layer_norm_45[0]
    native_layer_norm_46 = torch.ops.aten.native_layer_norm.default(view_312, [8192], arg718_1, arg719_1, 1e-06)
    getitem_179 = native_layer_norm_46[0]
    return (getitem_176, getitem_179)

def make_inputs_zj_v306_multi2ln_32_744x8x32(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([744, 8, 8192], torch.float16)  # contiguous
    _inp5 = _rand([744, 8, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v306_ln64_5856x64(arg1157_1, arg1158_1, empty_113):
    native_layer_norm_110 = torch.ops.aten.native_layer_norm.default(empty_113, [8192], arg1157_1, arg1158_1, 1e-06)
    getitem_461 = native_layer_norm_110[0]
    return (getitem_461,)

def make_inputs_zj_v306_ln64_5856x64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([5856, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_v306_ln64_64(arg1172_1, arg1173_1, arg1174_1, getitem_461, mm_default_77):
    add_tensor_78 = torch.ops.aten.add.Tensor(arg1172_1, mm_default_77)
    add_3483 = torch.ops.aten.add.Tensor(add_tensor_78, getitem_461)
    div_132 = torch.ops.aten.div.Tensor(add_3483, 50)
    tanh_63 = torch.ops.aten.tanh.default(div_132)
    mul_4259 = torch.ops.aten.mul.Tensor(50, tanh_63)
    native_layer_norm_114 = torch.ops.aten.native_layer_norm.default(mul_4259, [8192], arg1173_1, arg1174_1, 1e-06)
    getitem_476 = native_layer_norm_114[0]
    return (mul_4259, getitem_476)

def make_inputs_zj_v306_ln64_64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([5856, 8192], torch.float16)  # contiguous
    _inp4 = _rand([5856, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4,)

def forward_zj_v306_multi3ln_64_61x64x64(
    arg420_1, arg421_1, arg441_1, arg442_1, arg462_1, arg463_1, add_14, add_15, add_16,
):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(add_14, [8192], arg420_1, arg421_1, 1e-06)
    getitem = native_layer_norm[0]
    native_layer_norm_2 = torch.ops.aten.native_layer_norm.default(add_15, [8192], arg441_1, arg442_1, 1e-06)
    getitem_6 = native_layer_norm_2[0]
    native_layer_norm_4 = torch.ops.aten.native_layer_norm.default(add_16, [8192], arg462_1, arg463_1, 1e-06)
    getitem_12 = native_layer_norm_4[0]
    return (getitem, getitem_6, getitem_12)

def make_inputs_zj_v306_multi3ln_64_61x64x64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([61, 64, 8192], torch.float16)  # contiguous
    _inp7 = _rand([61, 300, 8192], torch.float16)  # contiguous
    _inp8 = _rand([61, 56, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8,)

def forward_zj_v306_multi2ln_64_61x64(arg449_1, arg450_1, arg470_1, arg471_1, squeeze_1, squeeze_2):
    native_layer_norm_3 = torch.ops.aten.native_layer_norm.default(squeeze_1, [8192], arg449_1, arg450_1, 1e-06)
    getitem_9 = native_layer_norm_3[0]
    native_layer_norm_5 = torch.ops.aten.native_layer_norm.default(squeeze_2, [8192], arg470_1, arg471_1, 1e-06)
    getitem_15 = native_layer_norm_5[0]
    return (getitem_9, getitem_15)

def make_inputs_zj_v306_multi2ln_64_61x64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([61, 8192], torch.float16)  # contiguous
    _inp5 = _rand([61, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v316fr_ln256_1216x256(arg752_1, arg753_1, mul_1905):
    native_layer_norm_52 = torch.ops.aten.native_layer_norm.default(mul_1905, [8192], arg752_1, arg753_1, 1e-06)
    getitem_203 = native_layer_norm_52[0]
    return (getitem_203,)

def make_inputs_zj_v316fr_ln256_1216x256(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([1216, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_v316fr_multi2ln_64_5184x1x64(arg1167_1, arg1168_1, arg1169_1, arg1170_1, view_452, view_453):
    native_layer_norm_112 = torch.ops.aten.native_layer_norm.default(view_452, [8192], arg1167_1, arg1168_1, 1e-06)
    getitem_467 = native_layer_norm_112[0]
    native_layer_norm_113 = torch.ops.aten.native_layer_norm.default(view_453, [8192], arg1169_1, arg1170_1, 1e-06)
    getitem_470 = native_layer_norm_113[0]
    return (getitem_467, getitem_470)

def make_inputs_zj_v316fr_multi2ln_64_5184x1x64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([5184, 1, 8192], torch.float16)  # contiguous
    _inp5 = _rand([5184, 1, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v316fr_multi2ln_32_1216x8x32(arg716_1, arg717_1, arg718_1, arg719_1, view_305, view_306):
    native_layer_norm_45 = torch.ops.aten.native_layer_norm.default(view_305, [8192], arg716_1, arg717_1, 1e-06)
    getitem_176 = native_layer_norm_45[0]
    native_layer_norm_46 = torch.ops.aten.native_layer_norm.default(view_306, [8192], arg718_1, arg719_1, 1e-06)
    getitem_179 = native_layer_norm_46[0]
    return (getitem_176, getitem_179)

def make_inputs_zj_v316fr_multi2ln_32_1216x8x32(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([1216, 8, 8192], torch.float16)  # contiguous
    _inp5 = _rand([1216, 8, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v316fr_ln512_4854x512(arg517_1, arg518_1, mul_311):
    native_layer_norm_11 = torch.ops.aten.native_layer_norm.default(mul_311, [8192], arg517_1, arg518_1, 1e-06)
    getitem_43 = native_layer_norm_11[0]
    return (getitem_43,)

def make_inputs_zj_v316fr_ln512_4854x512(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([4854, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_v316fr_ln64_5184x64(arg1157_1, arg1158_1, empty_113):
    native_layer_norm_110 = torch.ops.aten.native_layer_norm.default(empty_113, [8192], arg1157_1, arg1158_1, 1e-06)
    getitem_461 = native_layer_norm_110[0]
    return (getitem_461,)

def make_inputs_zj_v316fr_ln64_5184x64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([5184, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_v316fr_multi2ln_64_4854x8x64(arg569_1, arg570_1, arg571_1, arg572_1, view_265, view_266):
    native_layer_norm_20 = torch.ops.aten.native_layer_norm.default(view_265, [8192], arg569_1, arg570_1, 1e-06)
    getitem_76 = native_layer_norm_20[0]
    native_layer_norm_21 = torch.ops.aten.native_layer_norm.default(view_266, [8192], arg571_1, arg572_1, 1e-06)
    getitem_79 = native_layer_norm_21[0]
    return (getitem_76, getitem_79)

def make_inputs_zj_v316fr_multi2ln_64_4854x8x64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([4854, 8, 8192], torch.float16)  # contiguous
    _inp5 = _rand([4854, 8, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_v316fr_multi3ln_64_54x64x64(
    arg420_1, arg421_1, arg441_1, arg442_1, arg462_1, arg463_1, add_14, add_15, add_16,
):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(add_14, [8192], arg420_1, arg421_1, 1e-06)
    getitem = native_layer_norm[0]
    native_layer_norm_2 = torch.ops.aten.native_layer_norm.default(add_15, [8192], arg441_1, arg442_1, 1e-06)
    getitem_6 = native_layer_norm_2[0]
    native_layer_norm_4 = torch.ops.aten.native_layer_norm.default(add_16, [8192], arg462_1, arg463_1, 1e-06)
    getitem_12 = native_layer_norm_4[0]
    return (getitem, getitem_6, getitem_12)

def make_inputs_zj_v316fr_multi3ln_64_54x64x64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([54, 64, 8192], torch.float16)  # contiguous
    _inp7 = _rand([54, 300, 8192], torch.float16)  # contiguous
    _inp8 = _rand([54, 56, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8,)

def forward_zj_v316fr_multi3ln_64_54x64(
    arg428_1, arg429_1, arg449_1, arg450_1, arg470_1, arg471_1, squeeze, squeeze_1, squeeze_2,
):
    native_layer_norm_1 = torch.ops.aten.native_layer_norm.default(squeeze, [8192], arg428_1, arg429_1, 1e-06)
    getitem_3 = native_layer_norm_1[0]
    native_layer_norm_3 = torch.ops.aten.native_layer_norm.default(squeeze_1, [8192], arg449_1, arg450_1, 1e-06)
    getitem_9 = native_layer_norm_3[0]
    native_layer_norm_5 = torch.ops.aten.native_layer_norm.default(squeeze_2, [8192], arg470_1, arg471_1, 1e-06)
    getitem_15 = native_layer_norm_5[0]
    return (getitem_3, getitem_9, getitem_15)

def make_inputs_zj_v316fr_multi3ln_64_54x64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([54, 8192], torch.float16)  # contiguous
    _inp7 = _rand([54, 8192], torch.float16)  # contiguous
    _inp8 = _rand([54, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8,)

def forward_zj_djw_multi2ln_32_32(arg694_1, arg695_1, arg696_1, arg697_1, addmm_176, addmm_177):
    _target_device = arg694_1.device
    view_306 = torch.ops.aten.reshape.default(addmm_176, [-1, 8, 8192])
    native_layer_norm_41 = torch.ops.aten.native_layer_norm.default(view_306, [8192], arg694_1, arg695_1, 1e-06)
    getitem_161 = native_layer_norm_41[0]
    view_307 = torch.ops.aten.reshape.default(addmm_177, [-1, 8, 8192])
    native_layer_norm_42 = torch.ops.aten.native_layer_norm.default(view_307, [8192], arg696_1, arg697_1, 1e-06)
    getitem_164 = native_layer_norm_42[0]
    return (getitem_161, getitem_164,)

def make_inputs_zj_djw_multi2ln_32_32(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([400, 65536], torch.float16)  # contiguous
    _inp5 = _rand([400, 65536], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_djw_multi2ln_64_1(
    arg1_1, arg488_1, arg503_1, arg504_1, arg505_1, arg506_1, addmm_12, multi_slice_concat_default, addmm_86,
    addmm_83, multi_slice_concat_default_46, sym_size_int, indexed_slice_concat_default_11,
    indexed_slice_concat_default_12, mm_default_174, sum_112, empty_3, addmm_115, addmm_116, addmm_117,
):
    _target_device = arg1_1.device
    view_194 = torch.ops.aten.reshape.default(multi_slice_concat_default, [15, 92, 64])
    sum_106 = torch.ops.aten.sum.dim_IntList(view_194, [0])
    cat_75 = torch.ops.aten.cat.default([multi_slice_concat_default_46, addmm_12, sum_106, addmm_86, addmm_83])
    cat_81 = torch.ops.aten.cat.default([indexed_slice_concat_default_11, addmm_12, sum_106, addmm_86, addmm_83], -1)
    cat_72 = torch.ops.aten.cat.default([indexed_slice_concat_default_12, addmm_83], 1)
    add_tensor_175 = torch.ops.aten.add.Tensor(arg488_1, mm_default_174)
    relu_46_replacement = torch.ops.aten.relu.default(add_tensor_175)
    view_254 = torch.ops.aten.reshape.default(relu_46_replacement, [-1, 512])
    convert_element_type_255 = torch.ops.prims.convert_element_type.default(arg1_1, torch.int32)
    cumsum_1 = torch.ops.aten.cumsum.default(convert_element_type_255, 0)
    constant_pad_nd_6 = torch.ops.aten.constant_pad_nd.default(cumsum_1, [1, 0], 0.0)
    cumsum = torch.ops.aten.cumsum.default(sum_112, 0)
    constant_pad_nd_5 = torch.ops.aten.constant_pad_nd.default(cumsum, [1, 0], 0.0)
    iota_1 = torch.ops.prims.iota.default(
        92, start=0, step=1, dtype=torch.int64, device=_target_device, requires_grad=False,
    )
    add_34 = torch.ops.aten.add.Tensor(iota_1, 1)
    full_default = torch.ops.aten.full.default(
        [sym_size_int], 0, dtype=torch.int64, layout=torch.strided, device=_target_device, pin_memory=False,
    )
    full_default_33 = torch.ops.aten.full.default(
        [92], 0, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False,
    )
    full_24 = torch.ops.aten.full.default(
        [sym_size_int], 1, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False,
    )
    view_256 = torch.ops.aten.reshape.default(addmm_115, [-1, 8, 8192])
    native_layer_norm_8 = torch.ops.aten.native_layer_norm.default(view_256, [8192], arg503_1, arg504_1, 1e-06)
    getitem_31 = native_layer_norm_8[0]
    view_257 = torch.ops.aten.reshape.default(addmm_116, [-1, 8, 8192])
    native_layer_norm_9 = torch.ops.aten.native_layer_norm.default(view_257, [8192], arg505_1, arg506_1, 1e-06)
    getitem_34 = native_layer_norm_9[0]
    convert_element_type_258 = torch.ops.prims.convert_element_type.default(empty_3, torch.int32)
    convert_element_type_259 = torch.ops.prims.convert_element_type.default(empty_3, torch.int32)
    add_39 = torch.ops.aten.add.Tensor(constant_pad_nd_6, constant_pad_nd_5)
    convert_element_type_260 = torch.ops.prims.convert_element_type.default(add_39, torch.int32)
    convert_element_type_261 = torch.ops.prims.convert_element_type.default(add_39, torch.int32)
    view_258 = torch.ops.aten.reshape.default(addmm_117, [-1, 8, 8192])
    return (
        sum_106, cat_75, cat_81, cat_72, view_254, constant_pad_nd_6, constant_pad_nd_5, iota_1, add_34,
        full_default, full_default_33, full_24, getitem_31, getitem_34, convert_element_type_258,
        convert_element_type_259, add_39, convert_element_type_260, convert_element_type_261, view_258,
    )

def make_inputs_zj_djw_multi2ln_64_1(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([1], torch.int64)  # contiguous
    _inp1 = _rand([512], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([92, 64], torch.float16)  # contiguous
    _inp7 = _rand([1380, 64], torch.float16)  # contiguous
    _inp8 = _rand([92, 64], torch.float16)  # contiguous
    _inp9 = _rand([92, 64], torch.float16)  # contiguous
    _inp10 = _rand([2668, 64], torch.float16)  # contiguous
    _inp11 = torch.tensor(32, dtype=torch.int64, device=device_str)  # scalar
    _inp12 = _rand([92, 3072], torch.float16)  # contiguous
    _inp13 = _rand([92, 410], torch.float16)  # contiguous
    _inp14 = _rand([92, 512], torch.float16)  # contiguous
    _inp15 = _rand([1], torch.int64)  # contiguous
    _inp16 = _rand([124], torch.int64)  # contiguous
    _inp17 = _rand([124, 65536], torch.float16)  # contiguous
    _inp18 = _rand([124, 65536], torch.float16)  # contiguous
    _inp19 = _rand([124, 65536], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13,
        _inp14, _inp15, _inp16, _inp17, _inp18, _inp19,
    )

def forward_zj_djw_multi2ln_64_1_1(
    arg1_1, arg503_1, arg504_1, arg505_1, arg506_1, sum_112, addmm_115, addmm_116, addmm_117,
):
    _target_device = arg1_1.device
    convert_element_type_255 = torch.ops.prims.convert_element_type.default(arg1_1, torch.int32)
    cumsum_1 = torch.ops.aten.cumsum.default(convert_element_type_255, 0)
    constant_pad_nd_6 = torch.ops.aten.constant_pad_nd.default(cumsum_1, [1, 0], 0.0)
    cumsum = torch.ops.aten.cumsum.default(sum_112, 0)
    constant_pad_nd_5 = torch.ops.aten.constant_pad_nd.default(cumsum, [1, 0], 0.0)
    view_256 = torch.ops.aten.reshape.default(addmm_115, [-1, 8, 8192])
    native_layer_norm_8 = torch.ops.aten.native_layer_norm.default(view_256, [8192], arg503_1, arg504_1, 1e-06)
    getitem_31 = native_layer_norm_8[0]
    view_257 = torch.ops.aten.reshape.default(addmm_116, [-1, 8, 8192])
    native_layer_norm_9 = torch.ops.aten.native_layer_norm.default(view_257, [8192], arg505_1, arg506_1, 1e-06)
    getitem_34 = native_layer_norm_9[0]
    add_39 = torch.ops.aten.add.Tensor(constant_pad_nd_6, constant_pad_nd_5)
    convert_element_type_260 = torch.ops.prims.convert_element_type.default(add_39, torch.int32)
    convert_element_type_261 = torch.ops.prims.convert_element_type.default(add_39, torch.int32)
    view_258 = torch.ops.aten.reshape.default(addmm_117, [-1, 8, 8192])
    return (
        constant_pad_nd_6, constant_pad_nd_5, getitem_31, getitem_34, add_39, convert_element_type_260,
        convert_element_type_261, view_258,
    )

def make_inputs_zj_djw_multi2ln_64_1_1(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([1], torch.int64)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([1], torch.int64)  # contiguous
    _inp6 = _rand([124, 65536], torch.float16)  # contiguous
    _inp7 = _rand([124, 65536], torch.float16)  # contiguous
    _inp8 = _rand([124, 65536], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8,)

def forward_zj_djw_multi3ln_64_6505(
    arg325_1, arg418_1, arg420_1, arg421_1, arg439_1, arg441_1, arg442_1, arg460_1, arg462_1, arg463_1, bmm,
    mm_default_254, cat_56_1, bmm_1, mm_default_186, bmm_2, mm_default_180, mm_default_38,
):
    _target_device = arg325_1.device
    add_tensor_258 = torch.ops.aten.add.Tensor(arg418_1, mm_default_254)
    unsqueeze = torch.ops.aten.unsqueeze.default(add_tensor_258, 1)
    add_14 = torch.ops.aten.add.Tensor(bmm, unsqueeze)
    native_layer_norm = torch.ops.aten.native_layer_norm.default(add_14, [8192], arg420_1, arg421_1, 1e-06)
    getitem = native_layer_norm[0]
    add_tensor_189 = torch.ops.aten.add.Tensor(arg439_1, mm_default_186)
    unsqueeze_4 = torch.ops.aten.unsqueeze.default(add_tensor_189, 1)
    add_15 = torch.ops.aten.add.Tensor(bmm_1, unsqueeze_4)
    native_layer_norm_2 = torch.ops.aten.native_layer_norm.default(add_15, [8192], arg441_1, arg442_1, 1e-06)
    getitem_6 = native_layer_norm_2[0]
    add_tensor_182 = torch.ops.aten.add.Tensor(arg460_1, mm_default_180)
    unsqueeze_8 = torch.ops.aten.unsqueeze.default(add_tensor_182, 1)
    add_16 = torch.ops.aten.add.Tensor(bmm_2, unsqueeze_8)
    native_layer_norm_4 = torch.ops.aten.native_layer_norm.default(add_16, [8192], arg462_1, arg463_1, 1e-06)
    getitem_12 = native_layer_norm_4[0]
    add_tensor_39 = torch.ops.aten.add.Tensor(arg325_1, mm_default_38)
    div_69 = torch.ops.aten.div.Tensor(add_tensor_39, 2.0)
    tanh = torch.ops.aten.tanh.default(div_69)
    mul_67 = torch.ops.aten.mul.Tensor(tanh, 2.0)
    mul_68 = torch.ops.aten.mul.Tensor(cat_56_1, mul_67)
    add = torch.ops.aten.add.Tensor(mul_68, cat_56_1)
    div_70 = torch.ops.aten.div.Tensor(add, 15.0)
    tanh_1 = torch.ops.aten.tanh.default(div_70)
    mul_69 = torch.ops.aten.mul.Tensor(tanh_1, 15.0)
    return (getitem, getitem_6, getitem_12, mul_69,)

def make_inputs_zj_djw_multi3ln_64_6505(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([6505], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([8192], torch.float16)  # contiguous
    _inp7 = _rand([8192], torch.float16)  # contiguous
    _inp8 = _rand([8192], torch.float16)  # contiguous
    _inp9 = _rand([8192], torch.float16)  # contiguous
    _inp10 = _rand([92, 64, 8192], torch.float16)  # contiguous
    _inp11 = _rand([92, 8192], torch.float16)  # contiguous
    _inp12 = _rand([92, 6505], torch.float16)  # contiguous
    _inp13 = _rand([92, 300, 8192], torch.float16)  # contiguous
    _inp14 = _rand([92, 8192], torch.float16)  # contiguous
    _inp15 = _rand([92, 56, 8192], torch.float16)  # contiguous
    _inp16 = _rand([92, 8192], torch.float16)  # contiguous
    _inp17 = _rand([92, 6505], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13,
        _inp14, _inp15, _inp16, _inp17,
    )

def forward_zj_djw_multi2ln_64_64(
    arg1062_1, arg1063_1, arg1064_1, arg1065_1, cumsum_18, empty_93, addmm_295, addmm_296, addmm_297,
    sym_size_int_138, cat_103, cumsum_20,
):
    _target_device = arg1062_1.device
    iota_1 = torch.ops.prims.iota.default(
        92, start=0, step=1, dtype=torch.int64, device=_target_device, requires_grad=False,
    )
    iota_24 = torch.ops.prims.iota.default(
        93, start=0, step=1, dtype=torch.int64, device=_target_device, requires_grad=False,
    )
    mul_3459 = torch.ops.aten.mul.Tensor(iota_24, 4)
    constant_pad_nd_23 = torch.ops.aten.constant_pad_nd.default(cumsum_18, [1, 0], 0.0)
    add_2792 = torch.ops.aten.add.Tensor(mul_3459, constant_pad_nd_23)
    view_421 = torch.ops.aten.reshape.default(addmm_295, [-1, 4, 8192])
    native_layer_norm_98 = torch.ops.aten.native_layer_norm.default(view_421, [8192], arg1062_1, arg1063_1, 1e-06)
    getitem_404 = native_layer_norm_98[0]
    view_422 = torch.ops.aten.reshape.default(addmm_296, [-1, 4, 8192])
    native_layer_norm_99 = torch.ops.aten.native_layer_norm.default(view_422, [8192], arg1064_1, arg1065_1, 1e-06)
    getitem_407 = native_layer_norm_99[0]
    convert_element_type_426 = torch.ops.prims.convert_element_type.default(empty_93, torch.int32)
    convert_element_type_427 = torch.ops.prims.convert_element_type.default(empty_93, torch.int32)
    convert_element_type_428 = torch.ops.prims.convert_element_type.default(add_2792, torch.int32)
    convert_element_type_429 = torch.ops.prims.convert_element_type.default(add_2792, torch.int32)
    view_423 = torch.ops.aten.reshape.default(addmm_297, [-1, 4, 8192])
    view_442 = torch.ops.aten.reshape.default(cat_103, [-1, 128])
    mul_3810 = torch.ops.aten.mul.Tensor(iota_24, 4)
    constant_pad_nd_25 = torch.ops.aten.constant_pad_nd.default(cumsum_20, [1, 0], 0.0)
    add_3088 = torch.ops.aten.add.Tensor(iota_1, 1)
    view_441 = torch.ops.aten.reshape.default(add_3088, [92, 1])
    repeat_33 = torch.ops.aten.repeat.default(view_441, [1, 4])
    view_443 = torch.ops.aten.reshape.default(repeat_33, [368])
    full_default_7 = torch.ops.aten.full.default(
        [sym_size_int_138], 0, dtype=torch.int64, layout=torch.strided, device=_target_device, pin_memory=False,
    )
    full_default_61 = torch.ops.aten.full.default(
        [368], 0, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False,
    )
    full_62 = torch.ops.aten.full.default(
        [sym_size_int_138], 1, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False,
    )
    return (
        iota_1, iota_24, mul_3459, constant_pad_nd_23, add_2792, getitem_404, getitem_407, convert_element_type_426,
        convert_element_type_427, convert_element_type_428, convert_element_type_429, view_423, view_442, mul_3810,
        constant_pad_nd_25, view_443, full_default_7, full_default_61, full_62,
    )

def make_inputs_zj_djw_multi2ln_64_64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([92], torch.int64)  # contiguous
    _inp5 = _rand([400], torch.int64)  # contiguous
    _inp6 = _rand([400, 32768], torch.float16)  # contiguous
    _inp7 = _rand([400, 32768], torch.float16)  # contiguous
    _inp8 = _rand([400, 32768], torch.float16)  # contiguous
    _inp9 = torch.tensor(32, dtype=torch.int64, device=device_str)  # scalar
    _inp10 = _rand([92, 4, 128], torch.float16)  # contiguous
    _inp11 = _rand([92], torch.int64)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11,)

def forward_zj_djw_ln256_256(arg743_1, arg744_1, arg745_1, mul_1749, mm_default_133):
    _target_device = arg743_1.device
    add_tensor_134 = torch.ops.aten.add.Tensor(arg743_1, mm_default_133)
    add_1397 = torch.ops.aten.add.Tensor(add_tensor_134, mul_1749)
    div_104 = torch.ops.aten.div.Tensor(add_1397, 50)
    tanh_35 = torch.ops.aten.tanh.default(div_104)
    mul_1850 = torch.ops.aten.mul.Tensor(50, tanh_35)
    native_layer_norm_51 = torch.ops.aten.native_layer_norm.default(mul_1850, [8192], arg744_1, arg745_1, 1e-06)
    getitem_200 = native_layer_norm_51[0]
    return (mul_1850, getitem_200,)

def make_inputs_zj_djw_ln256_256(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([400, 8192], torch.float16)  # contiguous
    _inp4 = _rand([400, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4,)

def forward_zj_djw_ln256_u3_368x256(
    arg530_1, arg538_1, arg686_1, arg687_1, mul_311, mm_default_169, mm_default_166, mul_1437,
):
    _target_device = arg530_1.device
    add_tensor_170 = torch.ops.aten.add.Tensor(arg530_1, mm_default_169)
    add_254 = torch.ops.aten.add.Tensor(add_tensor_170, mul_311)
    div_86 = torch.ops.aten.div.Tensor(add_254, 50)
    tanh_17 = torch.ops.aten.tanh.default(div_86)
    mul_412 = torch.ops.aten.mul.Tensor(50, tanh_17)
    add_tensor_167 = torch.ops.aten.add.Tensor(arg538_1, mm_default_166)
    add_291 = torch.ops.aten.add.Tensor(add_tensor_167, mul_412)
    div_87 = torch.ops.aten.div.Tensor(add_291, 50)
    tanh_18 = torch.ops.aten.tanh.default(div_87)
    mul_467 = torch.ops.aten.mul.Tensor(50, tanh_18)
    native_layer_norm_40 = torch.ops.aten.native_layer_norm.default(mul_1437, [8192], arg686_1, arg687_1, 1e-06)
    getitem_158 = native_layer_norm_40[0]
    return (mul_412, mul_467, getitem_158,)

def make_inputs_zj_djw_ln256_u3_368x256(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([512], torch.float16)  # contiguous
    _inp1 = _rand([512], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([124, 512], torch.float16)  # contiguous
    _inp5 = _rand([124, 512], torch.float16)  # contiguous
    _inp6 = _rand([124, 512], torch.float16)  # contiguous
    _inp7 = _rand([400, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7,)

def forward_zj_djw_multi5ln_32_32(
    arg650_1, arg651_1, arg652_1, arg653_1, arg797_1, arg798_1, arg799_1, arg800_1, arg858_1, arg859_1, addmm_162,
    addmm_163, addmm_209, addmm_210, addmm_229,
):
    _target_device = arg650_1.device
    view_296 = torch.ops.aten.reshape.default(addmm_162, [-1, 8, 8192])
    native_layer_norm_33 = torch.ops.aten.native_layer_norm.default(view_296, [8192], arg650_1, arg651_1, 1e-06)
    getitem_131 = native_layer_norm_33[0]
    view_297 = torch.ops.aten.reshape.default(addmm_163, [-1, 8, 8192])
    native_layer_norm_34 = torch.ops.aten.native_layer_norm.default(view_297, [8192], arg652_1, arg653_1, 1e-06)
    getitem_134 = native_layer_norm_34[0]
    view_336 = torch.ops.aten.reshape.default(addmm_209, [-1, 4, 8192])
    native_layer_norm_58 = torch.ops.aten.native_layer_norm.default(view_336, [8192], arg797_1, arg798_1, 1e-06)
    getitem_231 = native_layer_norm_58[0]
    view_337 = torch.ops.aten.reshape.default(addmm_210, [-1, 4, 8192])
    native_layer_norm_59 = torch.ops.aten.native_layer_norm.default(view_337, [8192], arg799_1, arg800_1, 1e-06)
    getitem_234 = native_layer_norm_59[0]
    view_354 = torch.ops.aten.reshape.default(addmm_229, [-1, 1, 8192])
    native_layer_norm_67 = torch.ops.aten.native_layer_norm.default(view_354, [8192], arg858_1, arg859_1, 1e-06)
    getitem_269 = native_layer_norm_67[0]
    return (getitem_131, getitem_134, getitem_231, getitem_234, getitem_269,)

def make_inputs_zj_djw_multi5ln_32_32(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([8192], torch.float16)  # contiguous
    _inp7 = _rand([8192], torch.float16)  # contiguous
    _inp8 = _rand([8192], torch.float16)  # contiguous
    _inp9 = _rand([8192], torch.float16)  # contiguous
    _inp10 = _rand([400, 65536], torch.float16)  # contiguous
    _inp11 = _rand([400, 65536], torch.float16)  # contiguous
    _inp12 = _rand([400, 32768], torch.float16)  # contiguous
    _inp13 = _rand([400, 32768], torch.float16)  # contiguous
    _inp14 = _rand([400, 8192], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13,
        _inp14,
    )

def forward_zj_djw_ln512_u0_92x512(arg605_1, arg606_1, mul_935):
    _target_device = arg605_1.device
    native_layer_norm_27 = torch.ops.aten.native_layer_norm.default(mul_935, [8192], arg605_1, arg606_1, 1e-06)
    getitem_103 = native_layer_norm_27[0]
    return (getitem_103,)

def make_inputs_zj_djw_ln512_u0_92x512(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([124, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_djw_ln64_u24_368x64(arg1157_1, arg1158_1, empty_113):
    _target_device = arg1157_1.device
    native_layer_norm_110 = torch.ops.aten.native_layer_norm.default(empty_113, [8192], arg1157_1, arg1158_1, 1e-06)
    getitem_461 = native_layer_norm_110[0]
    return (getitem_461,)

def make_inputs_zj_djw_ln64_u24_368x64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([400, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_djw_ln256_u3_368x256_1(arg752_1, arg753_1, mul_1905):
    _target_device = arg752_1.device
    native_layer_norm_52 = torch.ops.aten.native_layer_norm.default(mul_1905, [8192], arg752_1, arg753_1, 1e-06)
    getitem_203 = native_layer_norm_52[0]
    return (getitem_203,)

def make_inputs_zj_djw_ln256_u3_368x256_1(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([400, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2,)

def forward_zj_djw_multi3ln_64_64(
    arg428_1, arg429_1, arg449_1, arg450_1, arg470_1, arg471_1, arg486_1, arg639_1, arg786_1, arg845_1, arg906_1,
    sum_108, sum_109, sum_110, cat_82, cat_84, cat_86, cat_88, cat_90,
):
    _target_device = arg428_1.device
    convert_element_type_242 = torch.ops.prims.convert_element_type.default(sum_108, torch.float16)
    squeeze = torch.ops.aten.squeeze.dim(convert_element_type_242, 1)
    native_layer_norm_1 = torch.ops.aten.native_layer_norm.default(squeeze, [8192], arg428_1, arg429_1, 1e-06)
    getitem_3 = native_layer_norm_1[0]
    convert_element_type_247 = torch.ops.prims.convert_element_type.default(sum_109, torch.float16)
    squeeze_1 = torch.ops.aten.squeeze.dim(convert_element_type_247, 1)
    native_layer_norm_3 = torch.ops.aten.native_layer_norm.default(squeeze_1, [8192], arg449_1, arg450_1, 1e-06)
    getitem_9 = native_layer_norm_3[0]
    convert_element_type_252 = torch.ops.prims.convert_element_type.default(sum_110, torch.float16)
    squeeze_2 = torch.ops.aten.squeeze.dim(convert_element_type_252, 1)
    native_layer_norm_5 = torch.ops.aten.native_layer_norm.default(squeeze_2, [8192], arg470_1, arg471_1, 1e-06)
    getitem_15 = native_layer_norm_5[0]
    unsqueeze_13 = torch.ops.aten.unsqueeze.default(cat_82, 1)
    repeat_3 = torch.ops.aten.repeat.default(arg486_1, [92, 1, 1])
    cat_83 = torch.ops.aten.cat.default([unsqueeze_13, repeat_3], -1)
    view_288 = torch.ops.aten.reshape.default(cat_84, [-1, 3, 256])
    repeat_7 = torch.ops.aten.repeat.default(arg639_1, [92, 1, 1])
    cat_85 = torch.ops.aten.cat.default([view_288, repeat_7], 1)
    view_328 = torch.ops.aten.reshape.default(cat_86, [-1, 3, 256])
    repeat_11 = torch.ops.aten.repeat.default(arg786_1, [92, 1, 1])
    cat_87 = torch.ops.aten.cat.default([view_328, repeat_11], 1)
    view_348 = torch.ops.aten.reshape.default(cat_88, [-1, 3, 128])
    repeat_15 = torch.ops.aten.repeat.default(arg845_1, [92, 1, 1])
    cat_89 = torch.ops.aten.cat.default([view_348, repeat_15], 1)
    view_366 = torch.ops.aten.reshape.default(cat_90, [-1, 3, 256])
    repeat_19 = torch.ops.aten.repeat.default(arg906_1, [92, 1, 1])
    cat_91 = torch.ops.aten.cat.default([view_366, repeat_19], 1)
    return (getitem_3, getitem_9, getitem_15, cat_83, cat_85, cat_87, cat_89, cat_91,)

def make_inputs_zj_djw_multi3ln_64_64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([1, 1, 512], torch.float16)  # contiguous
    _inp7 = _rand([1, 1, 256], torch.float16)  # contiguous
    _inp8 = _rand([1, 1, 256], torch.float16)  # contiguous
    _inp9 = _rand([1, 1, 128], torch.float16)  # contiguous
    _inp10 = _rand([1, 1, 256], torch.float16)  # contiguous
    _inp11 = _rand([92, 1, 8192], torch.float32)  # contiguous
    _inp12 = _rand([92, 1, 8192], torch.float32)  # contiguous
    _inp13 = _rand([92, 1, 8192], torch.float32)  # contiguous
    _inp14 = _rand([92, 1536], torch.float16)  # contiguous
    _inp15 = _rand([92, 768], torch.float16)  # contiguous
    _inp16 = _rand([92, 768], torch.float16)  # contiguous
    _inp17 = _rand([92, 384], torch.float16)  # contiguous
    _inp18 = _rand([92, 768], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13,
        _inp14, _inp15, _inp16, _inp17, _inp18,
    )

def forward_zj_djw_multi3ln_32_32(
    arg1110_1, arg1111_1, arg1167_1, arg1168_1, arg1169_1, arg1170_1, addmm_310, addmm_328, addmm_329,
):
    _target_device = arg1110_1.device
    view_445 = torch.ops.aten.reshape.default(addmm_310, [-1, 4, 8192])
    native_layer_norm_104 = torch.ops.aten.native_layer_norm.default(view_445, [8192], arg1110_1, arg1111_1, 1e-06)
    getitem_432 = native_layer_norm_104[0]
    view_463 = torch.ops.aten.reshape.default(addmm_328, [-1, 1, 8192])
    native_layer_norm_112 = torch.ops.aten.native_layer_norm.default(view_463, [8192], arg1167_1, arg1168_1, 1e-06)
    getitem_467 = native_layer_norm_112[0]
    view_464 = torch.ops.aten.reshape.default(addmm_329, [-1, 1, 8192])
    native_layer_norm_113 = torch.ops.aten.native_layer_norm.default(view_464, [8192], arg1169_1, arg1170_1, 1e-06)
    getitem_470 = native_layer_norm_113[0]
    return (getitem_432, getitem_467, getitem_470,)

def make_inputs_zj_djw_multi3ln_32_32(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([400, 32768], torch.float16)  # contiguous
    _inp7 = _rand([400, 8192], torch.float16)  # contiguous
    _inp8 = _rand([400, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8,)

def forward_zj_djw_multi2ln_512_512(
    arg552_1, arg553_1, arg554_1, arg699_1, arg700_1, arg701_1, mul_467, mm_default_165, mul_1437, mm_default_141,
):
    _target_device = arg552_1.device
    add_tensor_166 = torch.ops.aten.add.Tensor(arg552_1, mm_default_165)
    add_375 = torch.ops.aten.add.Tensor(add_tensor_166, mul_467)
    div_88 = torch.ops.aten.div.Tensor(add_375, 50)
    tanh_19 = torch.ops.aten.tanh.default(div_88)
    mul_568 = torch.ops.aten.mul.Tensor(50, tanh_19)
    native_layer_norm_18 = torch.ops.aten.native_layer_norm.default(mul_568, [8192], arg553_1, arg554_1, 1e-06)
    getitem_70 = native_layer_norm_18[0]
    add_tensor_142 = torch.ops.aten.add.Tensor(arg699_1, mm_default_141)
    add_1155 = torch.ops.aten.add.Tensor(add_tensor_142, mul_1437)
    div_100 = torch.ops.aten.div.Tensor(add_1155, 50)
    tanh_31 = torch.ops.aten.tanh.default(div_100)
    mul_1538 = torch.ops.aten.mul.Tensor(50, tanh_31)
    native_layer_norm_43 = torch.ops.aten.native_layer_norm.default(mul_1538, [8192], arg700_1, arg701_1, 1e-06)
    getitem_170 = native_layer_norm_43[0]
    return (mul_568, getitem_70, mul_1538, getitem_170,)

def make_inputs_zj_djw_multi2ln_512_512(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([124, 8192], torch.float16)  # contiguous
    _inp7 = _rand([124, 8192], torch.float16)  # contiguous
    _inp8 = _rand([400, 8192], torch.float16)  # contiguous
    _inp9 = _rand([400, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9,)

def forward_zj_djw_multi4ln_32_32(
    arg1108_1, arg1109_1, arg1110_1, arg1111_1, arg1130_1, arg1131_1, arg1132_1, arg1133_1, sym_size_int_138,
    cumsum_20, empty_104, addmm_309, addmm_310, addmm_311, addmm_316, addmm_317, addmm_318,
):
    _target_device = arg1108_1.device
    iota_1 = torch.ops.prims.iota.default(
        92, start=0, step=1, dtype=torch.int64, device=_target_device, requires_grad=False,
    )
    iota_24 = torch.ops.prims.iota.default(
        93, start=0, step=1, dtype=torch.int64, device=_target_device, requires_grad=False,
    )
    mul_3810 = torch.ops.aten.mul.Tensor(iota_24, 4)
    constant_pad_nd_25 = torch.ops.aten.constant_pad_nd.default(cumsum_20, [1, 0], 0.0)
    add_3088 = torch.ops.aten.add.Tensor(iota_1, 1)
    view_441 = torch.ops.aten.reshape.default(add_3088, [92, 1])
    repeat_33 = torch.ops.aten.repeat.default(view_441, [1, 4])
    view_443 = torch.ops.aten.reshape.default(repeat_33, [368])
    full_default_7 = torch.ops.aten.full.default(
        [sym_size_int_138], 0, dtype=torch.int64, layout=torch.strided, device=_target_device, pin_memory=False,
    )
    full_default_61 = torch.ops.aten.full.default(
        [368], 0, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False,
    )
    full_62 = torch.ops.aten.full.default(
        [sym_size_int_138], 1, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False,
    )
    view_444 = torch.ops.aten.reshape.default(addmm_309, [-1, 4, 8192])
    native_layer_norm_103 = torch.ops.aten.native_layer_norm.default(view_444, [8192], arg1108_1, arg1109_1, 1e-06)
    getitem_429 = native_layer_norm_103[0]
    view_445 = torch.ops.aten.reshape.default(addmm_310, [-1, 4, 8192])
    native_layer_norm_104 = torch.ops.aten.native_layer_norm.default(view_445, [8192], arg1110_1, arg1111_1, 1e-06)
    getitem_432 = native_layer_norm_104[0]
    convert_element_type_443 = torch.ops.prims.convert_element_type.default(empty_104, torch.int32)
    convert_element_type_444 = torch.ops.prims.convert_element_type.default(empty_104, torch.int32)
    add_3093 = torch.ops.aten.add.Tensor(mul_3810, constant_pad_nd_25)
    convert_element_type_445 = torch.ops.prims.convert_element_type.default(add_3093, torch.int32)
    convert_element_type_446 = torch.ops.prims.convert_element_type.default(add_3093, torch.int32)
    view_446 = torch.ops.aten.reshape.default(addmm_311, [-1, 4, 8192])
    view_449 = torch.ops.aten.reshape.default(addmm_316, [-1, 4, 8192])
    native_layer_norm_107 = torch.ops.aten.native_layer_norm.default(view_449, [8192], arg1130_1, arg1131_1, 1e-06)
    getitem_444 = native_layer_norm_107[0]
    view_450 = torch.ops.aten.reshape.default(addmm_317, [-1, 4, 8192])
    native_layer_norm_108 = torch.ops.aten.native_layer_norm.default(view_450, [8192], arg1132_1, arg1133_1, 1e-06)
    getitem_447 = native_layer_norm_108[0]
    convert_element_type_449 = torch.ops.prims.convert_element_type.default(empty_104, torch.int32)
    convert_element_type_450 = torch.ops.prims.convert_element_type.default(empty_104, torch.int32)
    convert_element_type_451 = torch.ops.prims.convert_element_type.default(add_3093, torch.int32)
    convert_element_type_452 = torch.ops.prims.convert_element_type.default(add_3093, torch.int32)
    view_451 = torch.ops.aten.reshape.default(addmm_318, [-1, 4, 8192])
    return (
        iota_1, iota_24, mul_3810, constant_pad_nd_25, view_443, full_default_7, full_default_61, full_62,
        getitem_429, getitem_432, convert_element_type_443, convert_element_type_444, add_3093,
        convert_element_type_445, convert_element_type_446, view_446, getitem_444, getitem_447,
        convert_element_type_449, convert_element_type_450, convert_element_type_451, convert_element_type_452,
        view_451,
    )

def make_inputs_zj_djw_multi4ln_32_32(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([8192], torch.float16)  # contiguous
    _inp7 = _rand([8192], torch.float16)  # contiguous
    _inp8 = torch.tensor(32, dtype=torch.int64, device=device_str)  # scalar
    _inp9 = _rand([92], torch.int64)  # contiguous
    _inp10 = _rand([400], torch.int64)  # contiguous
    _inp11 = _rand([400, 32768], torch.float16)  # contiguous
    _inp12 = _rand([400, 32768], torch.float16)  # contiguous
    _inp13 = _rand([400, 32768], torch.float16)  # contiguous
    _inp14 = _rand([400, 32768], torch.float16)  # contiguous
    _inp15 = _rand([400, 32768], torch.float16)  # contiguous
    _inp16 = _rand([400, 32768], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13,
        _inp14, _inp15, _inp16,
    )

def forward_zj_djw_multi4ln_64_64(
    arg1167_1, arg1168_1, arg1169_1, arg1170_1, arg1189_1, arg1190_1, arg1191_1, arg1192_1, sym_size_int_152,
    cumsum_22, empty_115, addmm_328, addmm_329, addmm_330, addmm_335, addmm_336, addmm_337,
):
    _target_device = arg1167_1.device
    iota_24 = torch.ops.prims.iota.default(
        93, start=0, step=1, dtype=torch.int64, device=_target_device, requires_grad=False,
    )
    mul_4156 = torch.ops.aten.mul.Tensor(iota_24, 4)
    constant_pad_nd_27 = torch.ops.aten.constant_pad_nd.default(cumsum_22, [1, 0], 0.0)
    full_default_76 = torch.ops.aten.full.default(
        [368], 0, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False,
    )
    full_75 = torch.ops.aten.full.default(
        [sym_size_int_152], 1, dtype=torch.float16, layout=torch.strided, device=_target_device, pin_memory=False,
    )
    view_463 = torch.ops.aten.reshape.default(addmm_328, [-1, 1, 8192])
    native_layer_norm_112 = torch.ops.aten.native_layer_norm.default(view_463, [8192], arg1167_1, arg1168_1, 1e-06)
    getitem_467 = native_layer_norm_112[0]
    view_464 = torch.ops.aten.reshape.default(addmm_329, [-1, 1, 8192])
    native_layer_norm_113 = torch.ops.aten.native_layer_norm.default(view_464, [8192], arg1169_1, arg1170_1, 1e-06)
    getitem_470 = native_layer_norm_113[0]
    convert_element_type_463 = torch.ops.prims.convert_element_type.default(empty_115, torch.int32)
    convert_element_type_464 = torch.ops.prims.convert_element_type.default(empty_115, torch.int32)
    add_3389 = torch.ops.aten.add.Tensor(mul_4156, constant_pad_nd_27)
    convert_element_type_465 = torch.ops.prims.convert_element_type.default(add_3389, torch.int32)
    convert_element_type_466 = torch.ops.prims.convert_element_type.default(add_3389, torch.int32)
    view_465 = torch.ops.aten.reshape.default(addmm_330, [-1, 1, 8192])
    view_468 = torch.ops.aten.reshape.default(addmm_335, [-1, 1, 8192])
    native_layer_norm_116 = torch.ops.aten.native_layer_norm.default(view_468, [8192], arg1189_1, arg1190_1, 1e-06)
    getitem_482 = native_layer_norm_116[0]
    view_469 = torch.ops.aten.reshape.default(addmm_336, [-1, 1, 8192])
    native_layer_norm_117 = torch.ops.aten.native_layer_norm.default(view_469, [8192], arg1191_1, arg1192_1, 1e-06)
    getitem_485 = native_layer_norm_117[0]
    convert_element_type_469 = torch.ops.prims.convert_element_type.default(empty_115, torch.int32)
    convert_element_type_470 = torch.ops.prims.convert_element_type.default(empty_115, torch.int32)
    convert_element_type_471 = torch.ops.prims.convert_element_type.default(add_3389, torch.int32)
    convert_element_type_472 = torch.ops.prims.convert_element_type.default(add_3389, torch.int32)
    view_470 = torch.ops.aten.reshape.default(addmm_337, [-1, 1, 8192])
    return (
        iota_24, mul_4156, constant_pad_nd_27, full_default_76, full_75, getitem_467, getitem_470,
        convert_element_type_463, convert_element_type_464, add_3389, convert_element_type_465,
        convert_element_type_466, view_465, getitem_482, getitem_485, convert_element_type_469,
        convert_element_type_470, convert_element_type_471, convert_element_type_472, view_470,
    )

def make_inputs_zj_djw_multi4ln_64_64(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([8192], torch.float16)  # contiguous
    _inp7 = _rand([8192], torch.float16)  # contiguous
    _inp8 = torch.tensor(32, dtype=torch.int64, device=device_str)  # scalar
    _inp9 = _rand([92], torch.int64)  # contiguous
    _inp10 = _rand([400], torch.int64)  # contiguous
    _inp11 = _rand([400, 8192], torch.float16)  # contiguous
    _inp12 = _rand([400, 8192], torch.float16)  # contiguous
    _inp13 = _rand([400, 8192], torch.float16)  # contiguous
    _inp14 = _rand([400, 8192], torch.float16)  # contiguous
    _inp15 = _rand([400, 8192], torch.float16)  # contiguous
    _inp16 = _rand([400, 8192], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13,
        _inp14, _inp15, _inp16,
    )

def forward_zj_djw_multi2ln_512_u0_92x512(arg539_1, arg540_1, arg686_1, arg687_1, mul_467, mul_1437):
    _target_device = arg539_1.device
    native_layer_norm_15 = torch.ops.aten.native_layer_norm.default(mul_467, [8192], arg539_1, arg540_1, 1e-06)
    getitem_58 = native_layer_norm_15[0]
    native_layer_norm_40 = torch.ops.aten.native_layer_norm.default(mul_1437, [8192], arg686_1, arg687_1, 1e-06)
    getitem_158 = native_layer_norm_40[0]
    return (getitem_58, getitem_158,)

def make_inputs_zj_djw_multi2ln_512_u0_92x512(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([124, 8192], torch.float16)  # contiguous
    _inp5 = _rand([400, 8192], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5,)

def forward_zj_djw_multi3ln_64_64_1(
    arg428_1, arg429_1, arg449_1, arg450_1, arg470_1, arg471_1, cat_70, cat_71, sum_108, sum_109, sum_110, cat_72,
    cat_110, mul_91,
):
    _target_device = arg428_1.device
    convert_element_type_242 = torch.ops.prims.convert_element_type.default(sum_108, torch.float16)
    squeeze = torch.ops.aten.squeeze.dim(convert_element_type_242, 1)
    native_layer_norm_1 = torch.ops.aten.native_layer_norm.default(squeeze, [8192], arg428_1, arg429_1, 1e-06)
    getitem_3 = native_layer_norm_1[0]
    convert_element_type_247 = torch.ops.prims.convert_element_type.default(sum_109, torch.float16)
    squeeze_1 = torch.ops.aten.squeeze.dim(convert_element_type_247, 1)
    native_layer_norm_3 = torch.ops.aten.native_layer_norm.default(squeeze_1, [8192], arg449_1, arg450_1, 1e-06)
    getitem_9 = native_layer_norm_3[0]
    convert_element_type_252 = torch.ops.prims.convert_element_type.default(sum_110, torch.float16)
    squeeze_2 = torch.ops.aten.squeeze.dim(convert_element_type_252, 1)
    native_layer_norm_5 = torch.ops.aten.native_layer_norm.default(squeeze_2, [8192], arg470_1, arg471_1, 1e-06)
    getitem_15 = native_layer_norm_5[0]
    cat_112 = torch.ops.aten.cat.default([cat_70, cat_71, cat_72, getitem_3, getitem_15, getitem_9, cat_110, mul_91], 1)
    return (getitem_3, getitem_9, getitem_15, cat_112,)

def make_inputs_zj_djw_multi3ln_64_64_1(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([8192], torch.float16)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([92, 3224], torch.float16)  # contiguous
    _inp7 = _rand([92, 1152], torch.float16)  # contiguous
    _inp8 = _rand([92, 1, 8192], torch.float32)  # contiguous
    _inp9 = _rand([92, 1, 8192], torch.float32)  # contiguous
    _inp10 = _rand([92, 1, 8192], torch.float32)  # contiguous
    _inp11 = _rand([92, 474], torch.float16)  # contiguous
    _inp12 = _rand([92, 6400], torch.float16)  # contiguous
    _inp13 = _rand([92, 256], torch.float16)  # contiguous
    return (_inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13,)

def forward_zj_djw_multi4ln_64_1(
    arg1_1, arg547_1, arg548_1, arg549_1, arg550_1, arg694_1, arg695_1, arg696_1, arg697_1, addmm_129, addmm_130,
    sum_115, addmm_176, addmm_177, addmm_178,
):
    _target_device = arg1_1.device
    view_266 = torch.ops.aten.reshape.default(addmm_129, [-1, 8, 8192])
    native_layer_norm_16 = torch.ops.aten.native_layer_norm.default(view_266, [8192], arg547_1, arg548_1, 1e-06)
    getitem_61 = native_layer_norm_16[0]
    view_267 = torch.ops.aten.reshape.default(addmm_130, [-1, 8, 8192])
    native_layer_norm_17 = torch.ops.aten.native_layer_norm.default(view_267, [8192], arg549_1, arg550_1, 1e-06)
    getitem_64 = native_layer_norm_17[0]
    convert_element_type_298 = torch.ops.prims.convert_element_type.default(arg1_1, torch.int32)
    cumsum_4 = torch.ops.aten.cumsum.default(convert_element_type_298, 0)
    constant_pad_nd_9 = torch.ops.aten.constant_pad_nd.default(cumsum_4, [1, 0], 0.0)
    mul_1112 = torch.ops.aten.mul.Tensor(constant_pad_nd_9, 4)
    cumsum_3 = torch.ops.aten.cumsum.default(sum_115, 0)
    constant_pad_nd_8 = torch.ops.aten.constant_pad_nd.default(cumsum_3, [1, 0], 0.0)
    add_819 = torch.ops.aten.add.Tensor(mul_1112, constant_pad_nd_8)
    view_306 = torch.ops.aten.reshape.default(addmm_176, [-1, 8, 8192])
    native_layer_norm_41 = torch.ops.aten.native_layer_norm.default(view_306, [8192], arg694_1, arg695_1, 1e-06)
    getitem_161 = native_layer_norm_41[0]
    view_307 = torch.ops.aten.reshape.default(addmm_177, [-1, 8, 8192])
    native_layer_norm_42 = torch.ops.aten.native_layer_norm.default(view_307, [8192], arg696_1, arg697_1, 1e-06)
    getitem_164 = native_layer_norm_42[0]
    convert_element_type_315 = torch.ops.prims.convert_element_type.default(add_819, torch.int32)
    convert_element_type_316 = torch.ops.prims.convert_element_type.default(add_819, torch.int32)
    view_308 = torch.ops.aten.reshape.default(addmm_178, [-1, 8, 8192])
    return (
        getitem_61, getitem_64, mul_1112, constant_pad_nd_8, add_819, getitem_161, getitem_164,
        convert_element_type_315, convert_element_type_316, view_308,
    )

def make_inputs_zj_djw_multi4ln_64_1(device_str="cuda:0", seed=42):
    bare_device = device_str.split(":")[0]
    try:
        g = torch.Generator(device=bare_device).manual_seed(seed)
    except Exception:
        g = None
    _std = 0.2
    def _rand(shape, dtype, stride=None):
        if stride is None:
            stride = _contiguous_stride(shape)
        if list(stride) == _contiguous_stride(shape) and len(shape) > 0:
            t = torch.empty(shape, dtype=dtype, device=device_str)
        else:
            storage_size = max(1, sum(max(n-1,0)*s for n,s in zip(shape,stride)) + 1)
            t = torch.empty(storage_size, dtype=dtype, device=device_str).as_strided(shape, stride)
        if dtype.is_floating_point and g is not None:
            t.normal_(0.0, _std, generator=g)
        elif dtype.is_floating_point:
            t.normal_(0.0, _std)
        elif dtype in (torch.int32, torch.int64) and g is not None:
            t.random_(0, 100, generator=g)
        elif dtype in (torch.int32, torch.int64):
            t.random_(0, 100)
        return t

    _inp0 = _rand([1], torch.int64)  # contiguous
    _inp1 = _rand([8192], torch.float16)  # contiguous
    _inp2 = _rand([8192], torch.float16)  # contiguous
    _inp3 = _rand([8192], torch.float16)  # contiguous
    _inp4 = _rand([8192], torch.float16)  # contiguous
    _inp5 = _rand([8192], torch.float16)  # contiguous
    _inp6 = _rand([8192], torch.float16)  # contiguous
    _inp7 = _rand([8192], torch.float16)  # contiguous
    _inp8 = _rand([8192], torch.float16)  # contiguous
    _inp9 = _rand([124, 65536], torch.float16)  # contiguous
    _inp10 = _rand([124, 65536], torch.float16)  # contiguous
    _inp11 = _rand([1], torch.int64)  # contiguous
    _inp12 = _rand([400, 65536], torch.float16)  # contiguous
    _inp13 = _rand([400, 65536], torch.float16)  # contiguous
    _inp14 = _rand([400, 65536], torch.float16)  # contiguous
    return (
        _inp0, _inp1, _inp2, _inp3, _inp4, _inp5, _inp6, _inp7, _inp8, _inp9, _inp10, _inp11, _inp12, _inp13,
        _inp14,
    )


# ===========================================================================
# 新增的 11 个 FP16 用例沿用 NPU 版的算子、输入布局和规约长度。
# ===========================================================================

def forward_layernorm_npu_qianchuan_v4403_M374_N4544(arg0_1, arg1_1, arg2_1):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(arg0_1, [4544], arg1_1, arg2_1, 1e-06)
    return native_layer_norm[0]


def make_inputs_layernorm_npu_qianchuan_v4403_M374_N4544(device_str="cuda:0"):
    return (
        rand_strided((374, 4544), (4544, 1), device=device_str, dtype=torch.float16),
        rand_strided((4544,), (1,), device=device_str, dtype=torch.float16),
        rand_strided((4544,), (1,), device=device_str, dtype=torch.float16),
    )


def forward_layernorm_npu_qianchuan_v4403_M374_N5036(arg0_1, arg1_1, arg2_1):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(arg0_1, [5036], arg1_1, arg2_1, 1e-06)
    return native_layer_norm[0]


def make_inputs_layernorm_npu_qianchuan_v4403_M374_N5036(device_str="cuda:0"):
    return (
        rand_strided((374, 5036), (5036, 1), device=device_str, dtype=torch.float16),
        rand_strided((5036,), (1,), device=device_str, dtype=torch.float16),
        rand_strided((5036,), (1,), device=device_str, dtype=torch.float16),
    )


def forward_layernorm_npu_qianchuan_v4952_M384_N4544(arg0_1, arg1_1, arg2_1):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(arg0_1, [4544], arg1_1, arg2_1, 1e-06)
    return native_layer_norm[0]


def make_inputs_layernorm_npu_qianchuan_v4952_M384_N4544(device_str="cuda:0"):
    return (
        rand_strided((384, 4544), (4544, 1), device=device_str, dtype=torch.float16),
        rand_strided((4544,), (1,), device=device_str, dtype=torch.float16),
        rand_strided((4544,), (1,), device=device_str, dtype=torch.float16),
    )


def forward_layernorm_npu_qianchuan_v4952_M384_N5036(arg0_1, arg1_1, arg2_1):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(arg0_1, [5036], arg1_1, arg2_1, 1e-06)
    return native_layer_norm[0]


def make_inputs_layernorm_npu_qianchuan_v4952_M384_N5036(device_str="cuda:0"):
    return (
        rand_strided((384, 5036), (5036, 1), device=device_str, dtype=torch.float16),
        rand_strided((5036,), (1,), device=device_str, dtype=torch.float16),
        rand_strided((5036,), (1,), device=device_str, dtype=torch.float16),
    )


def forward_layernorm_npu_qianchuan_v4960_M361_N4544(arg0_1, arg1_1, arg2_1):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(arg0_1, [4544], arg1_1, arg2_1, 1e-06)
    return native_layer_norm[0]


def make_inputs_layernorm_npu_qianchuan_v4960_M361_N4544(device_str="cuda:0"):
    return (
        rand_strided((361, 4544), (4544, 1), device=device_str, dtype=torch.float16),
        rand_strided((4544,), (1,), device=device_str, dtype=torch.float16),
        rand_strided((4544,), (1,), device=device_str, dtype=torch.float16),
    )


def forward_layernorm_npu_qianchuan_v4960_M361_N4924(arg0_1, arg1_1, arg2_1):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(arg0_1, [4924], arg1_1, arg2_1, 1e-06)
    return native_layer_norm[0]


def make_inputs_layernorm_npu_qianchuan_v4960_M361_N4924(device_str="cuda:0"):
    return (
        rand_strided((361, 4924), (4924, 1), device=device_str, dtype=torch.float16),
        rand_strided((4924,), (1,), device=device_str, dtype=torch.float16),
        rand_strided((4924,), (1,), device=device_str, dtype=torch.float16),
    )


def forward_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4226(arg0_1, arg1_1, arg2_1):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(arg0_1, [4226], arg1_1, arg2_1, 1e-06)
    return native_layer_norm[0]


def make_inputs_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4226(device_str="cuda:0"):
    return (
        rand_strided((199, 4226), (4226, 1), device=device_str, dtype=torch.float16),
        rand_strided((4226,), (1,), device=device_str, dtype=torch.float16),
        rand_strided((4226,), (1,), device=device_str, dtype=torch.float16),
    )


def forward_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4544(arg0_1, arg1_1, arg2_1):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(arg0_1, [4544], arg1_1, arg2_1, 1e-06)
    return native_layer_norm[0]


def make_inputs_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4544(device_str="cuda:0"):
    return (
        rand_strided((199, 4544), (4544, 1), device=device_str, dtype=torch.float16),
        rand_strided((4544,), (1,), device=device_str, dtype=torch.float16),
        rand_strided((4544,), (1,), device=device_str, dtype=torch.float16),
    )


def forward_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N5272(arg0_1, arg1_1, arg2_1):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(arg0_1, [5272], arg1_1, arg2_1, 1e-06)
    return native_layer_norm[0]


def make_inputs_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N5272(device_str="cuda:0"):
    return (
        rand_strided((199, 5272), (5272, 1), device=device_str, dtype=torch.float16),
        rand_strided((5272,), (1,), device=device_str, dtype=torch.float16),
        rand_strided((5272,), (1,), device=device_str, dtype=torch.float16),
    )


def forward_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N8976(arg0_1, arg1_1, arg2_1):
    native_layer_norm = torch.ops.aten.native_layer_norm.default(arg0_1, [8976], arg1_1, arg2_1, 1e-06)
    return native_layer_norm[0]


def make_inputs_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N8976(device_str="cuda:0"):
    return (
        rand_strided((199, 8976), (8976, 1), device=device_str, dtype=torch.float16),
        rand_strided((8976,), (1,), device=device_str, dtype=torch.float16),
        rand_strided((8976,), (1,), device=device_str, dtype=torch.float16),
    )


def forward_rmsnorm_npu_aweme_cvr_M320_N11704(arg0_1, arg1_1):
    return torch.ops.aten.rms_norm.default(arg0_1, [11704], arg1_1, 1e-06)


def make_inputs_rmsnorm_npu_aweme_cvr_M320_N11704(device_str="cuda:0"):
    return (
        rand_strided((320, 11704), (11704, 1), device=device_str, dtype=torch.float16),
        rand_strided((11704,), (1,), device=device_str, dtype=torch.float16),
    )


# ===========================================================================
# Test case definitions
# ===========================================================================

TEST_CASES = [
    # --- modelA series (float32, normalized_shape=[8192]) ---
    dict(name="modelA_286x64x1024", category="modelA", kind="modelA",
         y0_numel=286, shape_str="286x512x64x16", dtype=torch.float32),
    dict(name="modelA_bs18_18x64x1024", category="modelA", kind="modelA",
         y0_numel=18, shape_str="18x512x64x16", dtype=torch.float32),
    dict(name="modelA_bs36_36x64x1024", category="modelA", kind="modelA",
         y0_numel=36, shape_str="36x512x64x16", dtype=torch.float32),
    dict(name="modelA_bs72_72x64x1024", category="modelA", kind="modelA",
         y0_numel=72, shape_str="72x512x64x16", dtype=torch.float32),
    dict(name="modelA_bs143_143x64x1024", category="modelA", kind="modelA",
         y0_numel=143, shape_str="143x512x64x16", dtype=torch.float32),

    # --- modelE1 series (float16, normalized_shape=[8192]) ---
    dict(name="modelE1_381x80x640", category="modelE1", kind="modelE1",
         y0_numel=381, shape_str="381x80x8192", dtype=torch.float16),
    dict(name="modelE1_bs24_24x80x640", category="modelE1", kind="modelE1",
         y0_numel=24, shape_str="24x80x8192", dtype=torch.float16),
    dict(name="modelE1_bs48_48x80x640", category="modelE1", kind="modelE1",
         y0_numel=48, shape_str="48x80x8192", dtype=torch.float16),
    dict(name="modelE1_bs96_96x80x640", category="modelE1", kind="modelE1",
         y0_numel=96, shape_str="96x80x8192", dtype=torch.float16),
    dict(name="modelE1_bs190_190x80x640", category="modelE1", kind="modelE1",
         y0_numel=190, shape_str="190x80x8192", dtype=torch.float16),

    # --- qcv3 series (float16) ---
    dict(name="qcv3_dual_reduction_512x80x640", category="qcv3_dual", kind="qcv3_dual",
         shape_str="512x80x8192", dtype=torch.float16),
    dict(name="qcv3_hotspot_17000x512", category="qcv3_hotspot", kind="qcv3_hotspot",
         hotspot_shape=(17000, 8192), shape_str="17000x8192", dtype=torch.float16),
    dict(name="qcv3_hotspot_2192x512", category="qcv3_hotspot", kind="qcv3_hotspot",
         hotspot_shape=(2192, 8192), shape_str="2192x8192", dtype=torch.float16),

    # --- welford (float32, representative case) ---
    dict(name="welford_286x64x1024", category="welford", kind="welford",
         welford_shape=(286, 64, 8192), normalized_shape=[8192],
         shape_str="286x64x8192", dtype=torch.float32),

    # --- zj_model cases: cvr_stack (float16, native_layer_norm on stacked tensor) ---
    dict(name="cvr_stack_61x40x1536", category="cvr_stack", kind="cvr_stack",
         zj_rows=61, zj_aux=40, shape_str="61x40x1536", dtype=torch.float16),
    dict(name="cvr_stack_54x40x1536", category="cvr_stack", kind="cvr_stack",
         zj_rows=54, zj_aux=40, shape_str="54x40x1536", dtype=torch.float16),
    dict(name="cvr_stack_92x40x1536", category="cvr_stack", kind="cvr_stack",
         zj_rows=92, zj_aux=40, shape_str="92x40x1536", dtype=torch.float16),

    # --- zj_model cases: cvr_add_permute (float16, add+permute+LN) ---
    dict(name="cvr_add_permute_61x16x1024", category="cvr_add_permute", kind="cvr_add_permute",
         zj_rows=61, zj_aux=16, shape_str="61x16x1024", dtype=torch.float16),
    dict(name="cvr_add_permute_61x8x1024", category="cvr_add_permute", kind="cvr_add_permute",
         zj_rows=61, zj_aux=8, shape_str="61x8x1024", dtype=torch.float16),
    dict(name="cvr_add_permute_54x16x1024", category="cvr_add_permute", kind="cvr_add_permute",
         zj_rows=54, zj_aux=16, shape_str="54x16x1024", dtype=torch.float16),
    dict(name="cvr_add_permute_54x8x1024", category="cvr_add_permute", kind="cvr_add_permute",
         zj_rows=54, zj_aux=8, shape_str="54x8x1024", dtype=torch.float16),
    dict(name="cvr_add_permute_92x16x1024", category="cvr_add_permute", kind="cvr_add_permute",
         zj_rows=92, zj_aux=16, shape_str="92x16x1024", dtype=torch.float16),
    dict(name="cvr_add_permute_92x8x1024", category="cvr_add_permute", kind="cvr_add_permute",
         zj_rows=92, zj_aux=8, shape_str="92x8x1024", dtype=torch.float16),

    # --- zj_model cases: union_ln_mm (float16, LN + mm) ---
    dict(name="union_ln_mm_23x768", category="union_ln_mm", kind="union_ln_mm",
         zj_rows=23, shape_str="23x1x8192", dtype=torch.float16),

    # --- zj_model cases: union_residual_ln1 (float16, residual + LN) ---
    dict(name="union_residual_ln1_23x1x768", category="union_residual_ln1", kind="union_residual_ln1",
         zj_rows=23, shape_str="23x1x768", dtype=torch.float16),
    dict(name="union_residual_ln1_115x1x768", category="union_residual_ln1", kind="union_residual_ln1",
         zj_rows=115, shape_str="115x1x768", dtype=torch.float16),

    # --- zj_model cases: union_residual_ln2 (float16, two residuals + LN) ---
    dict(name="union_residual_ln2_23x1x768", category="union_residual_ln2", kind="union_residual_ln2",
         zj_rows=23, shape_str="23x1x768", dtype=torch.float16),
    dict(name="union_residual_ln2_115x1x768", category="union_residual_ln2", kind="union_residual_ln2",
         zj_rows=115, shape_str="115x1x768", dtype=torch.float16),

    # --- zj_models inlined cases (self-contained, no external deps) ---
dict(name="zj_v306_ln256_744x256", category="zj_ln256", kind="zj_inlined",
         forward_fn="forward_zj_v306_ln256_744x256", inputs_fn="make_inputs_zj_v306_ln256_744x256",
         shape_str="744x256", dtype=torch.float16),
    dict(name="zj_v306_ln512_2461x512", category="zj_ln512", kind="zj_inlined",
         forward_fn="forward_zj_v306_ln512_2461x512", inputs_fn="make_inputs_zj_v306_ln512_2461x512",
         shape_str="2461x512", dtype=torch.float16),
    dict(name="zj_v306_multi2ln_64_2461x8x64", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v306_multi2ln_64_2461x8x64", inputs_fn="make_inputs_zj_v306_multi2ln_64_2461x8x64",
         shape_str="2461x8x64", dtype=torch.float16),
    dict(name="zj_v306_multi2ln_64_5856x1x64", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v306_multi2ln_64_5856x1x64", inputs_fn="make_inputs_zj_v306_multi2ln_64_5856x1x64",
         shape_str="5856x1x64", dtype=torch.float16),
    dict(name="zj_v306_ln512_512", category="zj_ln512", kind="zj_inlined",
         forward_fn="forward_zj_v306_ln512_512", inputs_fn="make_inputs_zj_v306_ln512_512",
         shape_str="512", dtype=torch.float16),
    dict(name="zj_v306_multi2ln_32_744x8x32", category="zj_dual_ln32", kind="zj_inlined",
         forward_fn="forward_zj_v306_multi2ln_32_744x8x32", inputs_fn="make_inputs_zj_v306_multi2ln_32_744x8x32",
         shape_str="744x8x32", dtype=torch.float16),
    dict(name="zj_v306_ln64_5856x64", category="zj_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v306_ln64_5856x64", inputs_fn="make_inputs_zj_v306_ln64_5856x64",
         shape_str="5856x64", dtype=torch.float16),
    dict(name="zj_v306_ln64_64", category="zj_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v306_ln64_64", inputs_fn="make_inputs_zj_v306_ln64_64",
         shape_str="64", dtype=torch.float16),
    dict(name="zj_v306_multi3ln_64_61x64x64", category="zj_multi3_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v306_multi3ln_64_61x64x64", inputs_fn="make_inputs_zj_v306_multi3ln_64_61x64x64",
         shape_str="61x64x64", dtype=torch.float16),
    dict(name="zj_v306_multi2ln_64_61x64", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v306_multi2ln_64_61x64", inputs_fn="make_inputs_zj_v306_multi2ln_64_61x64",
         shape_str="61x64", dtype=torch.float16),
    dict(name="zj_v316fr_ln256_1216x256", category="zj_ln256", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_ln256_1216x256", inputs_fn="make_inputs_zj_v316fr_ln256_1216x256",
         shape_str="1216x256", dtype=torch.float16),
    dict(name="zj_v316fr_multi2ln_64_5184x1x64", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_multi2ln_64_5184x1x64", inputs_fn="make_inputs_zj_v316fr_multi2ln_64_5184x1x64",
         shape_str="5184x1x64", dtype=torch.float16),
    dict(name="zj_v316fr_multi2ln_32_1216x8x32", category="zj_dual_ln32", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_multi2ln_32_1216x8x32", inputs_fn="make_inputs_zj_v316fr_multi2ln_32_1216x8x32",
         shape_str="1216x8x32", dtype=torch.float16),
    dict(name="zj_v316fr_ln512_4854x512", category="zj_ln512", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_ln512_4854x512", inputs_fn="make_inputs_zj_v316fr_ln512_4854x512",
         shape_str="4854x512", dtype=torch.float16),
    dict(name="zj_v316fr_ln64_5184x64", category="zj_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_ln64_5184x64", inputs_fn="make_inputs_zj_v316fr_ln64_5184x64",
         shape_str="5184x64", dtype=torch.float16),
    dict(name="zj_v316fr_multi2ln_64_4854x8x64", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_multi2ln_64_4854x8x64", inputs_fn="make_inputs_zj_v316fr_multi2ln_64_4854x8x64",
         shape_str="4854x8x64", dtype=torch.float16),
    dict(name="zj_v316fr_multi3ln_64_54x64x64", category="zj_multi3_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_multi3ln_64_54x64x64", inputs_fn="make_inputs_zj_v316fr_multi3ln_64_54x64x64",
         shape_str="54x64x64", dtype=torch.float16),
    dict(name="zj_v316fr_multi3ln_64_54x64", category="zj_multi3_ln64", kind="zj_inlined",
         forward_fn="forward_zj_v316fr_multi3ln_64_54x64", inputs_fn="make_inputs_zj_v316fr_multi3ln_64_54x64",
         shape_str="54x64", dtype=torch.float16),
    dict(name="zj_djw_multi2ln_32_32", category="zj_dual_ln32", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi2ln_32_32", inputs_fn="make_inputs_zj_djw_multi2ln_32_32",
         shape_str="32", dtype=torch.float16),
    dict(name="zj_djw_multi2ln_64_1", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi2ln_64_1", inputs_fn="make_inputs_zj_djw_multi2ln_64_1",
         shape_str="1", dtype=torch.float16),
    dict(name="zj_djw_multi2ln_64_1_1", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi2ln_64_1_1", inputs_fn="make_inputs_zj_djw_multi2ln_64_1_1",
         shape_str="1", dtype=torch.float16),
    dict(name="zj_djw_multi3ln_64_6505", category="zj_multi3_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi3ln_64_6505", inputs_fn="make_inputs_zj_djw_multi3ln_64_6505",
         shape_str="6505", dtype=torch.float16),
    dict(name="zj_djw_multi2ln_64_64", category="zj_dual_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi2ln_64_64", inputs_fn="make_inputs_zj_djw_multi2ln_64_64",
         shape_str="64", dtype=torch.float16),
    dict(name="zj_djw_ln256_256", category="zj_ln256", kind="zj_inlined",
         forward_fn="forward_zj_djw_ln256_256", inputs_fn="make_inputs_zj_djw_ln256_256",
         shape_str="256", dtype=torch.float16),
    dict(name="zj_djw_ln256_u3_368x256", category="zj_ln256", kind="zj_inlined",
         forward_fn="forward_zj_djw_ln256_u3_368x256", inputs_fn="make_inputs_zj_djw_ln256_u3_368x256",
         shape_str="u3_368x256", dtype=torch.float16),
    dict(name="zj_djw_multi5ln_32_32", category="zj_multi5_ln32", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi5ln_32_32", inputs_fn="make_inputs_zj_djw_multi5ln_32_32",
         shape_str="32", dtype=torch.float16),
    dict(name="zj_djw_ln512_u0_92x512", category="zj_ln512", kind="zj_inlined",
         forward_fn="forward_zj_djw_ln512_u0_92x512", inputs_fn="make_inputs_zj_djw_ln512_u0_92x512",
         shape_str="u0_92x512", dtype=torch.float16),
    dict(name="zj_djw_ln64_u24_368x64", category="zj_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_ln64_u24_368x64", inputs_fn="make_inputs_zj_djw_ln64_u24_368x64",
         shape_str="u24_368x64", dtype=torch.float16),
    dict(name="zj_djw_ln256_u3_368x256_1", category="zj_ln256", kind="zj_inlined",
         forward_fn="forward_zj_djw_ln256_u3_368x256_1", inputs_fn="make_inputs_zj_djw_ln256_u3_368x256_1",
         shape_str="u3_368x256", dtype=torch.float16),
    dict(name="zj_djw_multi3ln_64_64", category="zj_multi3_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi3ln_64_64", inputs_fn="make_inputs_zj_djw_multi3ln_64_64",
         shape_str="64", dtype=torch.float16),
    dict(name="zj_djw_multi3ln_32_32", category="zj_multi3_ln32", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi3ln_32_32", inputs_fn="make_inputs_zj_djw_multi3ln_32_32",
         shape_str="32", dtype=torch.float16),
    dict(name="zj_djw_multi2ln_512_512", category="zj_dual_ln512", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi2ln_512_512", inputs_fn="make_inputs_zj_djw_multi2ln_512_512",
         shape_str="512", dtype=torch.float16),
    dict(name="zj_djw_multi4ln_32_32", category="zj_multi4_ln32", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi4ln_32_32", inputs_fn="make_inputs_zj_djw_multi4ln_32_32",
         shape_str="32", dtype=torch.float16),
    dict(name="zj_djw_multi4ln_64_64", category="zj_multi4_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi4ln_64_64", inputs_fn="make_inputs_zj_djw_multi4ln_64_64",
         shape_str="64", dtype=torch.float16),
    dict(name="zj_djw_multi2ln_512_u0_92x512", category="zj_dual_ln512", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi2ln_512_u0_92x512", inputs_fn="make_inputs_zj_djw_multi2ln_512_u0_92x512",
         shape_str="u0_92x512", dtype=torch.float16),
    dict(name="zj_djw_multi3ln_64_64_1", category="zj_multi3_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi3ln_64_64_1", inputs_fn="make_inputs_zj_djw_multi3ln_64_64_1",
         shape_str="64", dtype=torch.float16),
    dict(name="zj_djw_multi4ln_64_1", category="zj_multi4_ln64", kind="zj_inlined",
         forward_fn="forward_zj_djw_multi4ln_64_1", inputs_fn="make_inputs_zj_djw_multi4ln_64_1",
         shape_str="1", dtype=torch.float16),

    # --- 新增的 LayerNorm 和 RMSNorm 用例 ---
    dict(name="layernorm_npu_qianchuan_v4403_M374_N4544", category="new_norm", kind="zj_inlined",
         forward_fn="forward_layernorm_npu_qianchuan_v4403_M374_N4544",
         inputs_fn="make_inputs_layernorm_npu_qianchuan_v4403_M374_N4544",
         shape_str="374x4544", dtype=torch.float16),
    dict(name="layernorm_npu_qianchuan_v4403_M374_N5036", category="new_norm", kind="zj_inlined",
         forward_fn="forward_layernorm_npu_qianchuan_v4403_M374_N5036",
         inputs_fn="make_inputs_layernorm_npu_qianchuan_v4403_M374_N5036",
         shape_str="374x5036", dtype=torch.float16),
    dict(name="layernorm_npu_qianchuan_v4952_M384_N4544", category="new_norm", kind="zj_inlined",
         forward_fn="forward_layernorm_npu_qianchuan_v4952_M384_N4544",
         inputs_fn="make_inputs_layernorm_npu_qianchuan_v4952_M384_N4544",
         shape_str="384x4544", dtype=torch.float16),
    dict(name="layernorm_npu_qianchuan_v4952_M384_N5036", category="new_norm", kind="zj_inlined",
         forward_fn="forward_layernorm_npu_qianchuan_v4952_M384_N5036",
         inputs_fn="make_inputs_layernorm_npu_qianchuan_v4952_M384_N5036",
         shape_str="384x5036", dtype=torch.float16),
    dict(name="layernorm_npu_qianchuan_v4960_M361_N4544", category="new_norm", kind="zj_inlined",
         forward_fn="forward_layernorm_npu_qianchuan_v4960_M361_N4544",
         inputs_fn="make_inputs_layernorm_npu_qianchuan_v4960_M361_N4544",
         shape_str="361x4544", dtype=torch.float16),
    dict(name="layernorm_npu_qianchuan_v4960_M361_N4924", category="new_norm", kind="zj_inlined",
         forward_fn="forward_layernorm_npu_qianchuan_v4960_M361_N4924",
         inputs_fn="make_inputs_layernorm_npu_qianchuan_v4960_M361_N4924",
         shape_str="361x4924", dtype=torch.float16),
    dict(name="layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4226", category="new_norm", kind="zj_inlined",
         forward_fn="forward_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4226",
         inputs_fn="make_inputs_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4226",
         shape_str="199x4226", dtype=torch.float16),
    dict(name="layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4544", category="new_norm", kind="zj_inlined",
         forward_fn="forward_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4544",
         inputs_fn="make_inputs_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4544",
         shape_str="199x4544", dtype=torch.float16),
    dict(name="layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N5272", category="new_norm", kind="zj_inlined",
         forward_fn="forward_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N5272",
         inputs_fn="make_inputs_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N5272",
         shape_str="199x5272", dtype=torch.float16),
    dict(name="layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N8976", category="new_norm", kind="zj_inlined",
         forward_fn="forward_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N8976",
         inputs_fn="make_inputs_layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N8976",
         shape_str="199x8976", dtype=torch.float16),
    dict(name="rmsnorm_npu_aweme_cvr_M320_N11704", category="new_norm", kind="zj_inlined",
         forward_fn="forward_rmsnorm_npu_aweme_cvr_M320_N11704",
         inputs_fn="make_inputs_rmsnorm_npu_aweme_cvr_M320_N11704",
         shape_str="320x11704", dtype=torch.float16),
]

# 规约轴长度写死映射表 (用例名 -> rnumel).
# 依据: 各 forward 实现中 native_layer_norm 的归约窗参数逐一核对;
# shape_str 末段可能是行数 (如 multi3ln_64_6505 的 6505), 不可靠.
# multi5ln 等含多种归约窗的用例取命名标注的主规约轴.
# 集成用例沿用原模型的算子链和用例名，表中记录实际规约长度。
RNUMEL_MAP = {
    # modelA / modelE1 / welford: 规约窗 8192 (已放大)
    "modelA_286x64x1024": 8192,
    "modelA_bs18_18x64x1024": 8192,
    "modelA_bs36_36x64x1024": 8192,
    "modelA_bs72_72x64x1024": 8192,
    "modelA_bs143_143x64x1024": 8192,
    "modelE1_381x80x640": 8192,
    "modelE1_bs24_24x80x640": 8192,
    "modelE1_bs48_48x80x640": 8192,
    "modelE1_bs96_96x80x640": 8192,
    "modelE1_bs190_190x80x640": 8192,
    "welford_286x64x1024": 8192,
    # qcv3
    "qcv3_dual_reduction_512x80x640": 8192,
    "qcv3_hotspot_17000x512": 8192,
    "qcv3_hotspot_2192x512": 8192,
    # cvr
    "cvr_stack_61x40x1536": 8192,
    "cvr_stack_54x40x1536": 8192,
    "cvr_stack_92x40x1536": 8192,
    "cvr_add_permute_61x16x1024": 8192,
    "cvr_add_permute_61x8x1024": 8192,
    "cvr_add_permute_54x16x1024": 8192,
    "cvr_add_permute_54x8x1024": 8192,
    "cvr_add_permute_92x16x1024": 8192,
    "cvr_add_permute_92x8x1024": 8192,
    # union
    "union_ln_mm_23x768": 8192,
    "union_residual_ln1_23x1x768": 8192,
    "union_residual_ln1_115x1x768": 8192,
    "union_residual_ln2_23x1x768": 8192,
    "union_residual_ln2_115x1x768": 8192,
    # zj v306
    "zj_v306_ln256_744x256": 8192,
    "zj_v306_ln512_2461x512": 8192,
    "zj_v306_multi2ln_64_2461x8x64": 8192,
    "zj_v306_multi2ln_64_5856x1x64": 8192,
    "zj_v306_ln512_512": 8192,
    "zj_v306_multi2ln_32_744x8x32": 8192,
    "zj_v306_ln64_5856x64": 8192,
    "zj_v306_ln64_64": 8192,
    "zj_v306_multi3ln_64_61x64x64": 8192,
    "zj_v306_multi2ln_64_61x64": 8192,
    # zj v316fr
    "zj_v316fr_ln256_1216x256": 8192,
    "zj_v316fr_multi2ln_64_5184x1x64": 8192,
    "zj_v316fr_multi2ln_32_1216x8x32": 8192,
    "zj_v316fr_ln512_4854x512": 8192,
    "zj_v316fr_ln64_5184x64": 8192,
    "zj_v316fr_multi2ln_64_4854x8x64": 8192,
    "zj_v316fr_multi3ln_64_54x64x64": 8192,
    "zj_v316fr_multi3ln_64_54x64": 8192,
    # zj djw
    "zj_djw_multi2ln_32_32": 8192,
    "zj_djw_multi2ln_64_1": 8192,
    "zj_djw_multi2ln_64_1_1": 8192,
    "zj_djw_multi3ln_64_6505": 8192,
    "zj_djw_multi2ln_64_64": 8192,
    "zj_djw_ln256_256": 8192,
    "zj_djw_ln256_u3_368x256": 8192,
    "zj_djw_multi5ln_32_32": 8192,
    "zj_djw_ln512_u0_92x512": 8192,
    "zj_djw_ln64_u24_368x64": 8192,
    "zj_djw_ln256_u3_368x256_1": 8192,
    "zj_djw_multi3ln_64_64": 8192,
    "zj_djw_multi3ln_32_32": 8192,
    "zj_djw_multi2ln_512_512": 8192,
    "zj_djw_multi4ln_32_32": 8192,
    "zj_djw_multi4ln_64_64": 8192,
    "zj_djw_multi2ln_512_u0_92x512": 8192,
    "zj_djw_multi3ln_64_64_1": 8192,
    "zj_djw_multi4ln_64_1": 8192,

    # 新增的 LayerNorm 和 RMSNorm 用例保留原始规约长度。
    "layernorm_npu_qianchuan_v4403_M374_N4544": 4544,
    "layernorm_npu_qianchuan_v4403_M374_N5036": 5036,
    "layernorm_npu_qianchuan_v4952_M384_N4544": 4544,
    "layernorm_npu_qianchuan_v4952_M384_N5036": 5036,
    "layernorm_npu_qianchuan_v4960_M361_N4544": 4544,
    "layernorm_npu_qianchuan_v4960_M361_N4924": 4924,
    "layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4226": 4226,
    "layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N4544": 4544,
    "layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N5272": 5272,
    "layernorm_npu_ad_noc_ecom_cvr_lrm_v71_M199_N8976": 8976,
    "rmsnorm_npu_aweme_cvr_M320_N11704": 11704,
}


# ===========================================================================
# Core: run one test case
# ===========================================================================

def build_forward_and_inputs(case, device_str):
    """Build forward function and input args for a test case."""
    kind = case["kind"]
    dtype = case["dtype"]

    if kind == "modelA":
        y0 = case["y0_numel"]
        fwd = make_forward_modelA(y0)
        args = make_inputs_modelA(y0, dtype, device_str)
    elif kind == "modelE1":
        y0 = case["y0_numel"]
        fwd = make_forward_modelE1(y0)
        args = make_inputs_modelE1(y0, dtype, device_str)
    elif kind == "qcv3_dual":
        fwd = forward_qcv3_dual_reduction
        args = make_inputs_qcv3_dual(dtype, device_str)
    elif kind == "qcv3_hotspot":
        shape = case["hotspot_shape"]
        fwd = make_forward_qcv3_hotspot(shape)
        args = make_inputs_qcv3_hotspot(shape, dtype, device_str)
    elif kind == "welford":
        shape = case["welford_shape"]
        norm_shape = case["normalized_shape"]
        fwd = make_forward_welford(norm_shape)
        args = make_inputs_welford(shape, norm_shape, dtype, device_str)

    # --- zj_model cases ---
    elif kind == "cvr_stack":
        rows, aux = case["zj_rows"], case["zj_aux"]
        fwd = make_forward_cvr_stack()
        args = make_inputs_cvr_stack(rows, aux, dtype, device_str)
    elif kind == "cvr_add_permute":
        rows, aux = case["zj_rows"], case["zj_aux"]
        fwd = make_forward_cvr_add_permute()
        args = make_inputs_cvr_add_permute(rows, aux, dtype, device_str)
    elif kind == "union_ln_mm":
        rows = case["zj_rows"]
        fwd = make_forward_union_ln_mm(rows)
        args = make_inputs_union_ln_mm(rows, dtype, device_str)
    elif kind == "union_residual_ln1":
        rows = case["zj_rows"]
        fwd = make_forward_union_residual_ln1(rows)
        args = make_inputs_union_residual_ln1(rows, dtype, device_str)
    elif kind == "union_residual_ln2":
        rows = case["zj_rows"]
        fwd = make_forward_union_residual_ln2(rows)
        args = make_inputs_union_residual_ln2(rows, dtype, device_str)
    elif kind == "zj_inlined":
        fwd = globals()[case["forward_fn"]]
        args = globals()[case["inputs_fn"]](device_str)
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return fwd, args

@pytest.mark.norm_welford_perf
@pytest.mark.ai_generated
@pytest.mark.parametrize("case", TEST_CASES, ids=lambda c: c["name"])
def test_TC_LNINT_PERF_001_integrated_layernorm_welford_perf(norm_device, case):
    fwd, args = build_forward_and_inputs(case, norm_device)
    run_perf_compare(case["name"], fwd, args, case["dtype"], case["shape_str"],
                     rnumel=RNUMEL_MAP.get(case["name"]))
