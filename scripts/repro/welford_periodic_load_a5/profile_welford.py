"""Compare generated Welford forward and eager with CANN device durations."""

import argparse
import csv
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import statistics
import subprocess
from decimal import Decimal
from functools import partial
from pathlib import Path

import torch
import torch_npu
from torch._inductor.utils import run_and_get_code
from torch_npu import profiler
from torch_npu._inductor import config as npu_config

from eager_forward import INPUT_LAYOUTS, SEED, eager_forward, make_inputs


COMPILE_OPTIONS = {"fullgraph": True, "dynamic": False, "mode": "max-autotune-no-cudagraphs"}


def outside_processes(physical, own_pid, timeout=6):
    try:
        result = subprocess.run(
            ["npu-smi", "info"], capture_output=True, text=True, timeout=timeout, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    peers = []
    for line in result.stdout.splitlines():
        if not line.startswith("|"):
            continue
        fields = [part.strip() for part in line.strip("|").split("|")]
        if len(fields) == 5 and fields[0] == str(physical) and fields[1].isdigit():
            if fields[-1] != str(own_pid):
                peers.append(fields[1])
    return peers


def metadata(tensor):
    return tuple(tensor.shape), tensor.stride(), tensor.dtype, tensor.storage_offset()


def kernel_names(source):
    return re.findall(r"^\s*(\w+)\s*=\s*async_compile\.triton\(", source, re.M)


def load_wrapper(path):
    spec = importlib.util.spec_from_file_location("baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_output(actual, expected):
    assert metadata(actual) == metadata(expected)
    torch.testing.assert_close(actual, expected, rtol=5e-3, atol=5e-3)
    return (actual.float() - expected.float()).abs().max().item()


def summarize_profile(path, labels, physical, names):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert {r["Device_id"] for r in rows} == {str(physical)}
    assert len({r["Stream ID"] for r in rows}) == 1

    def valid_task(label, task):
        if label == "eager":
            return task.startswith("aclnn")
        return any(task.startswith(name) for name in names[label]) or task.startswith("aclnn")

    windows = {label: [] for label in dict.fromkeys(labels)}
    pending = []
    marker_count = 0
    for row in sorted(rows, key=lambda r: Decimal(r["Start Time(us)"].strip())):
        if not row["Name"].lower().startswith("aclnnneg_"):
            pending.append(row)
            continue
        label = labels[marker_count]
        tasks = [item["Name"] for item in pending]
        assert tasks and all(valid_task(label, name) for name in tasks), (label, tasks, names)
        if label == "eager":
            assert len(tasks) >= 3 and any("layernorm" in name.lower() for name in tasks), tasks
        else:
            assert any(name.startswith(tuple(names[label])) for name in tasks), tasks
        windows[label].append(pending)
        marker_count += 1
        pending = []
    assert marker_count == len(labels) and not pending, (marker_count, len(labels), pending)

    summary = {}
    for label, runs in windows.items():
        tasks = [row["Name"] for row in runs[0]]
        assert all([row["Name"] for row in run] == tasks for run in runs), label
        totals = [sum(float(row["Duration(us)"]) for row in run) for run in runs]
        summary[label] = {
            "forwards": len(totals),
            "device_us_median": statistics.median(totals),
            "device_us_samples": totals,
            "tasks": [
                {
                    "name": name,
                    "duration_us_median": statistics.median(float(row["Duration(us)"]) for row in task_rows),
                    "aiv_scalar_us_median": statistics.median(
                        float(row["aiv_scalar_time(us)"] or "0") for row in task_rows
                    ),
                }
                for name, task_rows in zip(tasks, zip(*runs, strict=True), strict=True)
            ],
        }
    return summary


def collect_profile(calls, physical, names, iterations):
    marker_input = torch.ones(32, device="npu", dtype=torch.float16)
    marker_output = torch.empty_like(marker_input)
    torch.neg(marker_input, out=marker_output)
    for call in calls.values():
        for _ in range(40):
            call()
        torch.npu.synchronize()

    peers_before = outside_processes(physical, os.getpid(), timeout=24)
    assert peers_before == [], (physical, peers_before)
    labels = [label for order in (list(calls), list(reversed(calls))) for label in order for _ in range(iterations)]
    experimental = profiler._ExperimentalConfig(
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
        profiler_level=profiler.ProfilerLevel.Level1,
        l2_cache=False,
        data_simplification=False,
    )
    handler = profiler.tensorboard_trace_handler("profiler", async_mode=False)
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=experimental,
        on_trace_ready=handler,
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
    ) as capture:
        for label in labels:
            calls[label]()
            torch.neg(marker_input, out=marker_output)
        torch.npu.synchronize()
        capture.step()
    (details,) = Path("profiler").rglob("kernel_details.csv")
    shutil.copyfile(details, "kernel_details.csv")
    peers_after = outside_processes(physical, os.getpid(), timeout=24)
    assert peers_after == [], (physical, peers_after)
    return summarize_profile(details, labels, physical, names)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-wrapper", type=Path)
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--only-compile", action="store_true")
    parser.add_argument("--mode", choices=("default", COMPILE_OPTIONS["mode"]), default=COMPILE_OPTIONS["mode"])
    args = parser.parse_args()

    assert npu_config.enable_welford
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    assert torch.npu.device_count() == 1
    physical = int(os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    inputs = make_inputs("npu:0")
    layouts = tuple(metadata(tensor) for tensor in inputs)
    assert layouts == tuple((shape, stride, torch.float16, 0) for shape, stride in INPUT_LAYOUTS)
    snapshots = tuple(tensor.cpu() for tensor in inputs)
    eager, = eager_forward(*inputs)
    compile_options = {**COMPILE_OPTIONS, "mode": args.mode}
    compiled = torch.compile(eager_forward, **compile_options)
    (actual,), sources = run_and_get_code(compiled, *inputs)
    (source,) = sources
    Path("generated_output_code.py").write_text(source)
    print(f"Compiled kernels: {kernel_names(source)}", flush=True)
    assert "_acc_m2" in source and kernel_names(source), "Welford-on Triton path must be generated"

    report = {
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "torch_npu_wheel_commit": torch_npu.version.git_version,
        "torch_npu_source": os.getenv("VALIDATED_CODEGEN_REVISION"),
        "triton_ascend": importlib.metadata.version("triton-ascend"),
        "device": torch.npu.get_device_name(0),
        "physical_npu": physical,
        "seed": SEED,
        "compile_options": compile_options,
        "max_abs_diff": {"compiled_vs_eager": check_output(actual, eager)},
    }
    calls = {"eager": partial(eager_forward, *inputs), "compiled": partial(compiled, *inputs)}
    names = {"compiled": kernel_names(source)}
    if args.baseline_wrapper:
        baseline = load_wrapper(args.baseline_wrapper)
        calls["baseline"] = lambda: baseline.call(list(inputs))
        names["baseline"] = kernel_names(args.baseline_wrapper.read_text())
        baseline_output, = calls["baseline"]()
        report["max_abs_diff"]["baseline_vs_eager"] = check_output(baseline_output, eager)
        report["max_abs_diff"]["compiled_vs_baseline"] = check_output(actual, baseline_output)
    if not args.only_compile:
        report["profile"] = collect_profile(calls, physical, names, args.iterations)
    assert tuple(metadata(tensor) for tensor in inputs) == layouts
    assert all(torch.equal(tensor.cpu(), original) for tensor, original in zip(inputs, snapshots, strict=True))
    report["inputs_verified_unchanged"] = True
    Path("results.json").write_text(json.dumps(report, indent=2) + "\n")
    for label, stats in report.get("profile", {}).items():
        print(f"{label}: {stats['device_us_median']:.3f} device us/forward ({stats['forwards']} forwards)")


if __name__ == "__main__":
    main()
