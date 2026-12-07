#!/usr/bin/env python3
"""Measure NPU kernel time for the two unified-axis reproducers.

Run from a torch-learn checkout with CANN and torch-npu loaded.

    python scripts/tests/npu_unified_axis_perf.py
    python scripts/tests/npu_unified_axis_perf.py --case mean-cat --device 1
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from decimal import Decimal
from functools import partial
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.npu_profiler import ProfileResultParser, TorchNpuProfiler


WAIT = 1
WARMUP = 2
SKIP_FIRST = 1
EDGE_STEPS = 2
FIRST_ACTIVE = WAIT + WARMUP + SKIP_FIRST
CASES = ("mean-cat", "densenet")


def prepare_mean_cat(device):
    import torch

    from repro.npu_unified_axis_mean_cat import eager_forward, make_inputs

    inputs = make_inputs(device)
    expected = eager_forward(*inputs)
    compiled = torch.compile(eager_forward, backend="inductor", fullgraph=True, dynamic=False)
    step = partial(compiled, *inputs)
    torch.testing.assert_close(step(), expected, atol=1e-3, rtol=1e-3)
    return step


def densenet_fragment():
    """Match Fragment(1) in the repro_model_y4.py linked in the performance report."""
    import torch
    from torch import nn

    class DenseLayer(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.branch = nn.Sequential(
                nn.BatchNorm2d(channels), nn.ReLU(),
                nn.Conv2d(channels, 32, 1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(),
                nn.Conv2d(32, 16, 3, padding=1, bias=False),
            )

        def forward(self, x):
            return torch.cat([self.branch(x), x], dim=1)

    def transition(channels):
        return nn.Sequential(
            nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels, channels // 2, 1, bias=False),
            nn.AvgPool2d(2),
        )

    return nn.Sequential(
        DenseLayer(144), transition(160),
        *(DenseLayer(channels) for channels in range(80, 176, 16)),
        transition(176), DenseLayer(88),
    )


def prepare_densenet(device):
    import torch

    torch.manual_seed(0)
    torch.npu.manual_seed(0)
    model = densenet_fragment().eval().to(device)
    x = torch.randn(128, 144, 16, 16, device=device, dtype=torch.float32, requires_grad=True)

    def step(fn):
        model.zero_grad(set_to_none=True)
        x.grad = None
        out = fn(x)
        out.sum().backward()
        return out

    def snapshot(out):
        tensors = [out, x.grad, *(param.grad for param in model.parameters())]
        return tuple(tensor.detach().cpu() for tensor in tensors)

    expected = snapshot(step(model))
    compiled = torch.compile(model, backend="inductor", dynamic=False)
    compiled_step = partial(step, compiled)
    torch.testing.assert_close(snapshot(compiled_step()), expected, atol=1e-3, rtol=1e-3)
    return compiled_step


def profile_steps(capture, step_count):
    """Join kernel_details to host profiler steps via HostToDevice flows."""
    kernel_files = sorted(capture.rglob(ProfileResultParser.KERNEL_FILE))
    trace_files = sorted(capture.rglob("trace_view.json"))
    if len(kernel_files) != 1 or len(trace_files) != 1:
        raise RuntimeError(f"Expected one kernel_details.csv and one trace_view.json in {capture}")

    events = json.loads(trace_files[0].read_text(encoding="utf-8"), parse_float=Decimal)
    if isinstance(events, dict):
        events = events["traceEvents"]
    windows = []
    host_launches = {}
    device_launches = {}
    for event in events:
        phase = event.get("ph")
        name = event.get("name", "")
        if phase == "X" and name.startswith("ProfilerStep#"):
            start = Decimal(event["ts"])
            step = int(name.rsplit("#", 1)[1])
            windows.append((start, start + Decimal(event["dur"]), step))
        elif event.get("cat") == "HostToDevice":
            if phase == "s":
                host_launches[event["id"]] = Decimal(event["ts"])
            elif phase == "f":
                key = (str(event["tid"]), Decimal(event["ts"]))
                device_launches[key] = event["id"]

    active_steps = range(FIRST_ACTIVE, FIRST_ACTIVE + step_count + 2 * EDGE_STEPS)
    windows.sort()
    if [step for _, _, step in windows] != list(active_steps):
        raise RuntimeError(f"Incomplete profiler steps in {capture}")
    starts = [start for start, _, _ in windows]
    by_step = defaultdict(list)
    devices = set()
    for row in ProfileResultParser(kernel_files[0]).kernel_rows():
        devices.add(row["Device_id"].strip())
        key = (row["Stream ID"].strip(), Decimal(row["Start Time(us)"].strip()))
        stamp = host_launches.get(device_launches.get(key))
        index = bisect_right(starts, stamp) - 1 if stamp is not None else -1
        if index < 0 or stamp >= windows[index][1]:
            raise RuntimeError(f"Could not associate device kernel {row['Name']} with a profiler step in {capture}")
        duration = Decimal(row["Duration(us)"].strip())
        if not duration.is_finite() or duration <= 0:
            raise RuntimeError(f"Invalid device duration for {row['Name']} in {capture}")
        by_step[windows[index][2]].append((row["Name"], duration))

    selected = [by_step[step] for step in active_steps[EDGE_STEPS:-EDGE_STEPS]]
    pattern = Counter(name for name, _ in selected[0])
    if not pattern or any(Counter(name for name, _ in step) != pattern for step in selected):
        raise RuntimeError(f"Incomplete kernel records in {capture}: counts={[len(step) for step in selected]}")
    if len(devices) != 1 or "" in devices:
        raise RuntimeError(f"Expected records from one NPU device in {capture}, got {sorted(devices)}")
    return devices.pop(), pattern, [sum(duration for _, duration in step) for step in selected]


def benchmark(case, args, directory):
    import torch
    from torch._inductor import config

    mean_cat = case == "mean-cat"
    step_count = args.steps or (30 if mean_cat else 12)
    captures = args.captures or (3 if mean_cat else 1)
    settings = {
        "combo_kernels": mean_cat,
        "max_autotune": mean_cat,
        "compile_threads": 1,
        "force_disable_caches": True,
        "triton.cudagraphs": False,
        "triton.cudagraph_trees": False,
    }
    if mean_cat:
        settings.update(combo_kernel_per_subkernel_blocks=True, cpp_wrapper=False)

    device = f"npu:{args.device}"
    print(f"{case} compiling and checking against eager", flush=True)
    with config.patch(settings):
        step = prepare_mean_cat(device) if mean_cat else prepare_densenet(device)
        for _ in range(30 if mean_cat else 8):
            step()
        torch.npu.synchronize()

        samples = []
        reference = None
        for capture in range(1, captures + 1):
            capture_dir = directory / case / f"capture-{capture}"
            collector = TorchNpuProfiler(
                capture_dir, wait=WAIT, warmup=WARMUP, skip_first=SKIP_FIRST,
                active=step_count + 2 * EDGE_STEPS, record_shapes=False, with_stack=False,
            )
            collector.run_steps(step)
            device_id, pattern, durations = profile_steps(capture_dir, step_count)
            if reference is not None and reference != (device_id, pattern):
                raise RuntimeError(f"{case} profiler device or kernel counts changed between captures")
            reference = device_id, pattern
            samples.extend(durations)
            print(f"{case} capture={capture} steps={len(durations)} device_mean_us={mean(durations):.4f}", flush=True)
        print(
            f"{case} status=OK scope={'forward' if mean_cat else 'forward+backward'} "
            f"device={device} device_id={device_id} steps={len(samples)} "
            f"kernels_per_step={sum(pattern.values())} device_mean_us={mean(samples):.4f} "
            f"device_median_us={median(samples):.4f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--device", type=int, default=0, help="logical NPU index, default 0")
    parser.add_argument(
        "--steps", type=int, help="measured steps per capture, default 30 for mean-cat and 12 for densenet",
    )
    parser.add_argument("--captures", type=int, help="captures per case, default 3 for mean-cat and 1 for densenet")
    parser.add_argument("--out", type=Path, help="parent of the run directory, default system temporary directory")
    args = parser.parse_args()
    if args.device < 0:
        parser.error("--device must be non-negative")
    if any(value is not None and value < 1 for value in (args.steps, args.captures)):
        parser.error("--steps and --captures must be positive")
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)

    directory = Path(tempfile.mkdtemp(prefix="npu-unified-axis-perf-", dir=args.out)).resolve()
    os.environ["TORCHINDUCTOR_NPU_BACKEND"] = "default"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(directory / "inductor-cache")
    os.environ["TRITON_CACHE_DIR"] = str(directory / "triton-cache")

    import torch
    import torch_npu
    from torch._dynamo.exc import BackendCompilerFailed

    if args.device >= torch.npu.device_count():
        parser.error(f"logical NPU {args.device} is unavailable")
    torch.npu.set_device(args.device)
    print(
        f"torch={torch.__version__} torch_npu={torch_npu.__version__} "
        f"device=npu:{args.device} ({torch.npu.get_device_name()})",
        flush=True,
    )
    print(f"profile_dir={directory}", flush=True)

    cases = CASES if args.case == "all" else (args.case,)
    failed = False
    for case in cases:
        try:
            benchmark(case, args, directory)
        except BackendCompilerFailed:
            print(f"{case} status=COMPILE_FAILED", flush=True)
            failed = True
        except Exception as error:
            message = str(error).partition("\n")[0]
            print(f"{case} status=FAILED ({type(error).__name__}) {message}", flush=True)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
