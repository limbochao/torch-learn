"""Run one original NPU performance case and retain timing/correctness evidence.

Run from a working directory outside the repository, on a selected idle device:
    ASCEND_RT_VISIBLE_DEVICES=3 python <repo>/scripts/tests/welford/run_welford_norm_audit.py \
        --case full_reduction --output-dir <outside-repo>/full_reduction

Device time is the sum of the operator Total Time divided by the profiler's active forwards.
This wrapper also records the raw statistics and kernel details for timing audits.
It collects outputs after each profiler has stopped, so correctness checks are not timed.
--welford off is an optional diagnostic control using the actual torch_npu config.
Each invocation must use a fresh output directory; compile/debug artifacts stay there.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path


CASES = {
    "layernorm": "test_TC_LN_PERF_001_layernorm_perf",
    "layernorm_large": "test_TC_LN_PERF_002_layernorm_large_reduction_perf",
    "rmsnorm": "test_TC_RMS_PERF_001_rmsnorm_perf",
    "rmsnorm_large": "test_TC_RMS_PERF_002_rmsnorm_large_reduction_perf",
    "batchnorm": "test_TC_BN_PERF_001_batchnorm_perf",
    "batchnorm_large": "test_TC_BN_PERF_002_batchnorm_large_reduction_perf",
    "groupnorm": "test_TC_GN_PERF_001_groupnorm_perf",
    "groupnorm_large": "test_TC_GN_PERF_002_groupnorm_large_reduction_perf",
    "instancenorm": "test_TC_IN_PERF_001_instancenorm_perf",
    "instancenorm_large": "test_TC_IN_PERF_002_instancenorm_large_reduction_perf",
    "full_reduction": "test_TC_FULL_PERF_001_full_reduction_perf",
    "tail_block": "test_TC_TAIL_PERF_001_tail_block_perf",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def profile_evidence(directory, active_forwards):
    stats_files = list(Path(directory).rglob("op_statistic.csv"))
    kernel_files = list(Path(directory).rglob("kernel_details.csv"))
    if len(stats_files) != 1 or len(kernel_files) != 1:
        raise RuntimeError(f"Expected one statistics file and one kernel file: {directory}")
    stat_headers, stats = read_csv(stats_files[0])
    kernel_headers, kernels = read_csv(kernel_files[0])
    total = sum(float(row["Total Time(us)"]) for row in stats)
    device_time_us = total / active_forwards
    kernel_total = sum(float(row["Duration(us)"]) for row in kernels)
    count = sum(int(row["Count"]) for row in stats)
    if not count or count % active_forwards or count != len(kernels) or abs(total - kernel_total) > 0.005 * active_forwards:
        raise RuntimeError(
            f"Incomplete profiler window in {directory}: op_statistic count={count}, "
            f"kernel_details count={len(kernels)}, expected {active_forwards} complete forwards"
        )
    trace_files = list(Path(directory).rglob("trace_view.json"))
    steps = []
    if len(trace_files) == 1:
        trace = json.loads(trace_files[0].read_text())
        events = trace.get("traceEvents", []) if isinstance(trace, dict) else trace
        steps = sorted({event["name"] for event in events if event.get("name", "").startswith("ProfilerStep#")})
    return {
        "statistic_headers": stat_headers,
        "statistics": stats,
        "kernel_headers": kernel_headers,
        "kernel_count": len(kernels),
        "kernel_total_us": kernel_total,
        "device_time_us": device_time_us,
        "sum_avg_us": sum(float(row["Avg Time(us)"]) for row in stats),
        "sum_total_per_forward_us": device_time_us,
        "kernel_total_per_forward_us": kernel_total / active_forwards,
        "scheduled_active_forwards": active_forwards,
        "profiler_steps": steps,
        "statistics_path": str(stats_files[0]),
        "kernel_path": str(kernel_files[0]),
    }


def output_error(torch, actual, expected, atol=1e-5, rtol=1e-4):
    actuals = actual if isinstance(actual, (tuple, list)) else (actual,)
    expecteds = expected if isinstance(expected, (tuple, list)) else (expected,)
    details = []
    for value, reference in zip(actuals, expecteds, strict=True):
        close = torch.isclose(value, reference, atol=atol, rtol=rtol, equal_nan=False)
        details.append({
            "numel": value.numel(), "mismatched": int((~close).sum()),
            "nonfinite": int((~torch.isfinite(value)).sum()),
            "max_abs_error": float((value - reference).abs().max()), "atol": atol, "rtol": rtol,
        })
    return {"passed": all(row["mismatched"] == 0 for row in details), "outputs": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--welford", choices=("on", "off"), default="on")
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    repo = Path(__file__).resolve().parents[3]
    if output_dir == repo or repo in output_dir.parents:
        parser.error("--output-dir must be outside torch-learn")
    output_dir.mkdir(parents=True, exist_ok=False)
    os.chdir(output_dir)
    os.environ["TORCH_COMPILE_DEBUG"] = "1"
    os.environ["TORCH_COMPILE_DEBUG_DIR"] = str(output_dir / "debug")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(output_dir / "inductor_cache")
    os.environ["TRITON_CACHE_DIR"] = str(output_dir / "triton_cache")
    os.environ["TORCHINDUCTOR_ENABLE_WELFORD"] = "1" if args.welford == "on" else "0"

    import torch
    import torch_npu
    import triton
    from torch_npu._inductor import config as npu_config
    from torch_npu.version import git_version as npu_git_version

    torch.npu.set_device(0)
    torch.manual_seed(0)
    torch.set_num_threads(8)
    source = Path(__file__).with_name("test_welford_norm_perf.py")
    spec = importlib.util.spec_from_file_location("original_welford_perf", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = {
        "case": args.case, "test": CASES[args.case], "welford": args.welford,
        "torch": torch.__version__, "torch_git_version": torch.version.git_version,
        "torch_npu": torch_npu.__version__, "torch_npu_git_version": npu_git_version,
        "triton": triton.__version__, "python": sys.version,
        "device": torch.npu.get_device_name(0),
        "visible_devices": os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
        "original_script_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "profiles": {},
    }
    outputs = {}
    original_profile = module.run_profiler
    original_compare = module.run_perf_compare

    def set_config(_):
        enabled = args.welford == "on"
        os.environ["TORCHINDUCTOR_ENABLE_WELFORD"] = "1" if enabled else "0"
        npu_config.enable_welford = enabled
        report["effective_enable_welford"] = npu_config.enable_welford

    def run_profiler(forward, values, prof_dir, num_iters=16):
        backend = "eager" if Path(prof_dir).name.startswith("prof_eager_") else "inductor"
        for attempt in range(3):
            result = original_profile(forward, values, prof_dir, num_iters)
            try:
                report["profiles"][backend] = profile_evidence(prof_dir, module.PROFILE_ACTIVE)
            except RuntimeError as error:
                if attempt == 2:
                    raise
                print(f"[PROFILE RETRY] {error}", flush=True)
            else:
                break
        # One untimed call obtains output values from this exact compiled callable.
        value = forward(*values)
        torch.npu.synchronize()
        outputs[backend] = tuple(item.detach().cpu() for item in value) if isinstance(value, tuple) else value.cpu()
        return result

    def compare(tag, forward, values, dtype, shape, rnumel=None):
        report.update(shape=shape, dtype=str(dtype), rnumel=rnumel or shape[-1],
                      input_strides=[item.stride() for item in values])
        try:
            original_compare(tag, forward, values, dtype, shape, rnumel)
            report["original_perf_assertion"] = "passed"
        except AssertionError as error:
            # Preserve a measured performance regression as evidence and continue the audit.
            if not str(error).startswith("Inductor(welford on) performance regression"):
                raise
            report["original_perf_assertion"] = str(error)
        if set(outputs) == {"eager", "inductor"}:
            report["correctness"] = output_error(torch, outputs["inductor"], outputs["eager"])
        if tag == "tail_block" and set(outputs) == {"eager", "inductor"}:
            # Full FP64 CPU reference over the same FP32 input, in row chunks.
            x, weight, bias = [item.detach().cpu() for item in values]
            width = x.shape[-1]
            rows = x.reshape(-1, width)
            reference = torch.empty_like(rows)
            for start in range(0, len(rows), 128):
                chunk = rows[start:start + 128].double()
                centered = chunk - chunk.mean(-1, keepdim=True)
                variance = centered.square().mean(-1, keepdim=True)
                reference[start:start + 128] = centered * torch.rsqrt(variance + module.EPSILON) * weight + bias
            report["fp64_reference"] = {
                backend: output_error(torch, value.reshape(-1, width), reference, atol=5e-3, rtol=1e-3)
                for backend, value in outputs.items()
            }

    module.set_welford_config = set_config
    module.run_profiler = run_profiler
    module.run_perf_compare = compare
    try:
        getattr(module, CASES[args.case])()
        report["status"] = "completed"
    except Exception:
        report["status"] = "error"
        report["exception"] = traceback.format_exc()
        raise
    finally:
        (output_dir / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[AUDIT] {output_dir / 'audit.json'}", flush=True)


if __name__ == "__main__":
    main()
