"""CUDA norm / var_mean 性能对照，覆盖 12 个固定场景和 65 个集成用例。

从 torch-learn 仓库根目录串行运行 75 个 Welford 用例（需要 CUDA PyTorch、Triton、pytest）：
    python -m pytest -q -s scripts/tests/welford/test_welford_norm_perf_cuda.py -k 'not rmsnorm'
只运行全规约：
    python -m pytest -q -s scripts/tests/welford/test_welford_norm_perf_cuda.py -k full_reduction

设备为 CUDA_VISIBLE_DEVICES 映射后的 cuda:0；请在进程启动前选择空闲 GPU。
默认产物位于 /tmp/welford_norm_perf_cuda/<timestamp>_<pid>/，可通过
WELFORD_CUDA_OUTPUT_DIR 指定仓库外的输出根目录。每个 eager / inductor 子目录包含
Chrome trace、kernel 明细和统计 CSV；perf_summary.csv 汇总各用例的结果。

计时口径为 active 阶段所有 CUDA kernel 的总 duration / forward 次数，单位 us。
不包含 CPU 提交、同步等待、memcpy；它不是端到端延迟。编译、输入生成、精度检查和
预热均在 active 阶段之外。复用 scripts/tools/cuda_profiler.py 解析设备 kernel。

比较 eager 与上游 Inductor 默认策略，没有 NPU 的 TORCHINDUCTOR_ENABLE_WELFORD 开关；
RMSNorm 仅需平方和，是非 Welford 对照。R > 4096 不代表 CUDA 一定使用非 persistent kernel。
保留原始测试名和形状；两个 LayerNorm 的 M、R 相同，部分 large 用例的 R 并没有增加。
默认只断言精度及采集有效性。若需原文件的 5% 性能门槛，设置
WELFORD_CUDA_MAX_DEGRADE_PCT=5；结果会在性能断言之前写入汇总表。
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pytest


SCRIPTS_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = SCRIPTS_ROOT.parent
OUTPUT_ROOT = Path(os.getenv(
    "WELFORD_CUDA_OUTPUT_DIR", str(Path(tempfile.gettempdir()) / "welford_norm_perf_cuda")
)).expanduser().resolve()
# 即使用户开启 TORCH_COMPILE_DEBUG，默认也不向仓库写入 generated code。
os.environ.setdefault("TORCH_COMPILE_DEBUG_DIR", str(OUTPUT_ROOT / "compile_debug"))

if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from tools.cuda_profiler import CudaProfileParser, TorchCudaProfiler


torch = pytest.importorskip("torch", minversion="2.4")

from test_welford_norm_ori import RNUMEL_MAP, TEST_CASES, build_forward_and_inputs

EPSILON = 1e-6
WARMUP_ITERS = 10
PROFILE_ACTIVE = 10
SUMMARY_COLUMNS = (
    "用例名", "shape", "dtype", "输出统计组数(M)", "规约轴长度(R)",
    "inductor默认策略性能时间(us)", "eager性能时间(us)", "性能比值(%)eager/inductor",
    "inductor每次forward的kernel数", "eager每次forward的kernel数", "采集forward次数",
)


@pytest.fixture(scope="module")
def perf_run():
    # 在测试体分配任何输入前检查设备；不触发 NPU 注册或修改 CUDA 可见设备映射。
    if torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    torch.cuda.set_device(0)
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        pytest.fail("CUDA profiler is unavailable; check the PyTorch build and CUPTI installation")
    if REPO_ROOT == OUTPUT_ROOT or REPO_ROOT in OUTPUT_ROOT.parents:
        pytest.fail("WELFORD_CUDA_OUTPUT_DIR must be outside the torch-learn repository")

    threshold_text = os.getenv("WELFORD_CUDA_MAX_DEGRADE_PCT")
    threshold = None if threshold_text is None else float(threshold_text)
    if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
        pytest.fail("WELFORD_CUDA_MAX_DEGRADE_PCT must be finite and non-negative")

    import triton

    output_dir = OUTPUT_ROOT / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{os.getpid()}"
    output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "torch": torch.__version__,
        "torch_git_version": torch.version.git_version,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "device": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "compile": {"backend": "inductor", "mode": "default", "fullgraph": True, "dynamic": False},
        "seed": 0,
        "warmup_iters": WARMUP_ITERS,
        "profile": {"wait": 1, "warmup": 1, "active": PROFILE_ACTIVE, "repeat": 1, "skip_first": 1},
        "timing": "sum CUDA kernel durations / active forwards (us); excludes memcpy and host time",
        "max_degrade_pct": threshold,
    }
    (output_dir / "run_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\n[CUDA] {metadata['device']}, torch={metadata['torch']}, CUDA={metadata['cuda']}")
    print(f"[results] {output_dir}")
    state = {"device": torch.device("cuda:0"), "output_dir": output_dir, "rows": [], "threshold": threshold}
    yield state
    if state["rows"]:
        print(f"\n[perf summary] {output_dir / 'perf_summary.csv'}")


def make_inputs(perf_run, shape, affine_size=None, with_bias=False, large_mean=False):
    torch.manual_seed(0)
    device = perf_run["device"]
    x = torch.randn(shape, device=device, dtype=torch.float32)
    x = 10000.0 + x if large_mean else x * 0.1
    values = [x]
    if affine_size is not None:
        values.append(torch.randn(affine_size, device=device, dtype=torch.float32) * 0.1)
        if with_bias:
            values.append(torch.randn(affine_size, device=device, dtype=torch.float32) * 0.1)
    return tuple(values)


def check_outputs(tag, args, eager_output, compiled_output):
    if tag != "tail_block":
        # assert_close 也检查 var_mean 返回的两个标量，并拒绝 NaN。
        torch.testing.assert_close(compiled_output, eager_output, rtol=1e-4, atol=1e-5, equal_nan=False)
        return

    # 大均值 FP32 输入会放大减均值时的舍入差异。对同一份已量化输入构造 FP64 参考，
    # 同时校验 eager 和 compiled，避免把 eager 的误差当成正确答案。
    # 使用显式压力用例容差；它比普通随机输入宽松，不表示两条路径逐位一致。
    # 分块校验全部行，限制 FP64 临时张量的显存占用；该过程不计入 profile。
    x, weight, bias = (arg.cpu() for arg in args)
    width = x.shape[-1]
    rows = x.reshape(-1, width)
    eager_rows = eager_output.reshape(-1, width)
    compiled_rows = compiled_output.reshape(-1, width)
    weight64, bias64 = weight.double(), bias.double()
    for start in range(0, rows.shape[0], 128):
        chunk = rows[start:start + 128].double()
        mean = chunk.mean(dim=-1, keepdim=True)
        centered = chunk - mean
        variance = centered.square().mean(dim=-1, keepdim=True)
        reference = (centered * torch.rsqrt(variance + EPSILON) * weight64 + bias64).float()
        for label, result in (("eager", eager_rows), ("inductor", compiled_rows)):
            torch.testing.assert_close(
                result[start:start + 128], reference, rtol=1e-3, atol=5e-3, equal_nan=False,
                msg=lambda message, label=label: f"tail_block {label} vs FP64 reference: {message}",
            )


def check_integrated_outputs(_tag, _args, eager_output, compiled_output):
    torch.testing.assert_close(compiled_output, eager_output)


def profile_forward(forward, args, output_dir):
    # active 阶段每个 step 恰好执行一次 forward；工具在 step 结束前同步设备，
    # 保证 warmup 的异步 kernel 不混入 active trace。
    profiler = TorchCudaProfiler(output_dir, wait=1, warmup=1, active=PROFILE_ACTIVE, repeat=1, skip_first=1)
    profiler.run_steps(lambda: forward(*args))
    if len(profiler.trace_paths) != 1:
        raise RuntimeError(f"Expected one active CUDA trace, got {len(profiler.trace_paths)}")
    parser = CudaProfileParser(profiler.trace_paths[0])
    records = parser.kernel_records()
    if not records or any(not math.isfinite(record.duration) or record.duration < 0 for record in records):
        raise RuntimeError(f"Missing or invalid CUDA kernel durations in {output_dir}")
    total_us = sum(record.duration for record in records)
    if total_us <= 0:
        raise RuntimeError(f"CUDA kernel duration sum is zero in {output_dir}")
    parser.export_kernel_csv(output_dir / "kernel_details.csv")

    # 同名 kernel 在一次 forward 内可以调用多次。必须按总时长除以 forward 数，
    # 不能把各 kernel 类型的单次调用 Avg Time 直接相加。
    grouped = defaultdict(list)
    for record in records:
        grouped[record.kernel_name].append(record.duration)
    with (output_dir / "kernel_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kernel_name", "count", "total_us", "avg_per_launch_us", "us_per_forward"))
        for name, durations in sorted(grouped.items()):
            writer.writerow((name, len(durations), sum(durations),
                             sum(durations) / len(durations), sum(durations) / PROFILE_ACTIVE))
    return total_us / PROFILE_ACTIVE, len(records) / PROFILE_ACTIVE


def run_perf_compare(perf_run, tag, forward, args, rnumel, *, check=check_outputs, group_count_from_input=True):
    assert rnumel > 0
    torch._dynamo.reset()
    try:
        # fullgraph=True 让 graph break 明确报错；禁止悄悄退回 eager 后仍标为 compiled。
        compiled = torch.compile(forward, backend="inductor", fullgraph=True, dynamic=False)
        with torch.no_grad():
            for _ in range(WARMUP_ITERS):
                forward(*args)
                compiled(*args)
            torch.cuda.synchronize()

            case_dir = perf_run["output_dir"] / tag
            eager_us, eager_kernels = profile_forward(forward, args, case_dir / "eager")
            inductor_us, inductor_kernels = profile_forward(compiled, args, case_dir / "inductor")

        x = args[0]
        groups = x.numel() // rnumel if group_count_from_input else None
        ratio = eager_us / inductor_us * 100
        perf_run["rows"].append((
            tag, str(tuple(x.shape)), str(x.dtype), groups, rnumel,
            f"{inductor_us:.3f}", f"{eager_us:.3f}", f"{ratio:.2f}",
            inductor_kernels, eager_kernels, PROFILE_ACTIVE,
        ))
        # 每个用例完成即落盘，即使后续某个用例失败，已获得的数据仍然可用。
        with (perf_run["output_dir"] / "perf_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(SUMMARY_COLUMNS)
            writer.writerows(perf_run["rows"])
        print(f"\n[{tag}] shape={tuple(x.shape)}, M={groups}, R={rnumel}")
        print(f"  eager={eager_us:.3f} us, inductor={inductor_us:.3f} us, eager/inductor={ratio:.2f}%")
        print(f"  kernels/forward: eager={eager_kernels:g}, inductor={inductor_kernels:g}")

        # 将输出逐次传回 CPU，避免在 GPU 上同时保留两份整图输出。
        with torch.no_grad():
            copy_output = torch.utils._pytree.tree_map_only
            eager_output = copy_output(torch.Tensor, torch.Tensor.cpu, forward(*args))
            compiled_output = copy_output(torch.Tensor, torch.Tensor.cpu, compiled(*args))
            check(tag, args, eager_output, compiled_output)

        threshold = perf_run["threshold"]
        if threshold is not None:
            assert inductor_us <= eager_us * (1 + threshold / 100), (
                f"{tag}: Inductor exceeds the {threshold:g}% degradation limit; "
                f"eager={eager_us:.3f} us, inductor={inductor_us:.3f} us"
            )
    finally:
        torch._dynamo.reset()


def forward_layernorm(x, weight, bias):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, EPSILON)


def forward_rmsnorm(x, weight):
    return torch.nn.functional.rms_norm(x, x.shape[-1:], weight, EPSILON)


def forward_batchnorm(x, weight, bias):
    return torch.nn.functional.batch_norm(
        x, None, None, weight, bias, training=True, momentum=0.0, eps=EPSILON,
    )


def forward_groupnorm(x, weight, bias):
    return torch.nn.functional.group_norm(x, 8, weight, bias, EPSILON)


def forward_instancenorm(x):
    return torch.nn.functional.instance_norm(x, eps=EPSILON)


def forward_full_var_mean(x):
    return torch.var_mean(x, correction=0, keepdim=False)


def test_TC_LN_PERF_001_layernorm_perf(perf_run):
    shape = (4, 2048, 8192)
    args = make_inputs(perf_run, shape, affine_size=shape[-1], with_bias=True)
    run_perf_compare(perf_run, "layernorm", forward_layernorm, args, rnumel=shape[-1])


def test_TC_LN_PERF_002_layernorm_large_reduction_perf(perf_run):
    shape = (2, 4096, 8192)
    args = make_inputs(perf_run, shape, affine_size=shape[-1], with_bias=True)
    run_perf_compare(perf_run, "layernorm_large", forward_layernorm, args, rnumel=shape[-1])


def test_TC_RMS_PERF_001_rmsnorm_perf(perf_run):
    shape = (4, 512, 8192)
    args = make_inputs(perf_run, shape, affine_size=shape[-1])
    run_perf_compare(perf_run, "rmsnorm", forward_rmsnorm, args, rnumel=shape[-1])


def test_TC_RMS_PERF_002_rmsnorm_large_reduction_perf(perf_run):
    shape = (2, 512, 8192)
    args = make_inputs(perf_run, shape, affine_size=shape[-1])
    run_perf_compare(perf_run, "rmsnorm_large", forward_rmsnorm, args, rnumel=shape[-1])


def test_TC_BN_PERF_001_batchnorm_perf(perf_run):
    shape = (32, 64, 56, 56)
    args = make_inputs(perf_run, shape, affine_size=shape[1], with_bias=True)
    run_perf_compare(perf_run, "batchnorm", forward_batchnorm, args, rnumel=shape[0] * shape[2] * shape[3])


def test_TC_BN_PERF_002_batchnorm_large_reduction_perf(perf_run):
    shape = (16, 256, 56, 56)
    args = make_inputs(perf_run, shape, affine_size=shape[1], with_bias=True)
    run_perf_compare(perf_run, "batchnorm_large", forward_batchnorm, args, rnumel=shape[0] * shape[2] * shape[3])


def test_TC_GN_PERF_001_groupnorm_perf(perf_run):
    shape = (16, 128, 28, 28)
    args = make_inputs(perf_run, shape, affine_size=shape[1], with_bias=True)
    run_perf_compare(perf_run, "groupnorm", forward_groupnorm, args, rnumel=shape[1] // 8 * shape[2] * shape[3])


def test_TC_GN_PERF_002_groupnorm_large_reduction_perf(perf_run):
    shape = (8, 256, 32, 32)
    args = make_inputs(perf_run, shape, affine_size=shape[1], with_bias=True)
    run_perf_compare(perf_run, "groupnorm_large", forward_groupnorm, args, rnumel=shape[1] // 8 * shape[2] * shape[3])


def test_TC_IN_PERF_001_instancenorm_perf(perf_run):
    shape = (8, 64, 80, 80)
    args = make_inputs(perf_run, shape)
    run_perf_compare(perf_run, "instancenorm", forward_instancenorm, args, rnumel=shape[2] * shape[3])


def test_TC_IN_PERF_002_instancenorm_large_reduction_perf(perf_run):
    shape = (4, 32, 128, 128)
    args = make_inputs(perf_run, shape)
    run_perf_compare(perf_run, "instancenorm_large", forward_instancenorm, args, rnumel=shape[2] * shape[3])


def test_TC_FULL_PERF_001_full_reduction_perf(perf_run):
    shape = (1024, 8192)
    args = make_inputs(perf_run, shape)
    run_perf_compare(perf_run, "full_reduction", forward_full_var_mean, args, rnumel=shape[0] * shape[1])


def test_TC_TAIL_PERF_001_tail_block_perf(perf_run):
    shape = (2, 4096, 8191)
    args = make_inputs(perf_run, shape, affine_size=shape[-1], with_bias=True, large_mean=True)
    run_perf_compare(perf_run, "tail_block", forward_layernorm, args, rnumel=shape[-1])


@pytest.mark.parametrize("case", TEST_CASES, ids=lambda case: case["name"])
def test_integrated_welford_cuda(perf_run, case):
    torch.manual_seed(0)
    name = case["name"]
    forward, args = build_forward_and_inputs(case, str(perf_run["device"]))
    run_perf_compare(
        perf_run, name, forward, args, RNUMEL_MAP[name],
        check=check_integrated_outputs, group_count_from_input=False,
    )
