"""Compare standalone LogSoftmax routes with the A5 wheel and branch installed."""
import csv
from pathlib import Path
from statistics import median

import torch
from torch._inductor.utils import run_and_get_code
from torch_npu.utils._dynamo import register_inductor_npu

from profiler import NPUProfiler


def native(x):
    return torch.log_softmax(x, dim=-1)


def expanded(x):
    # FP32, last axis, contiguous. Match the upstream _log_softmax arithmetic.
    shifted = x - x.amax(dim=-1, keepdim=True)
    return shifted - shifted.exp().sum(dim=-1, keepdim=True).log()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def main():
    register_inductor_npu()
    from torch_npu._inductor import _get_backend, config
    from torch_npu._inductor.profiler import KernelMonitor

    assert _get_backend() == "default" and KernelMonitor and config.aggresive_autotune
    assert "libmspti.so" in Path("/proc/self/maps").read_text()
    assert torch.npu.device_count() == 1 and torch.npu.current_device() == 0
    torch.manual_seed(1234)
    cases = []
    sizes = []
    for rows, cols in [(128, 512), (128, 16384), (16384, 30522)]:
        x = torch.randn(rows, cols, device="npu", dtype=torch.float32)
        ref = native(x)
        for label, fn in [("native", native), ("branch", native), ("expanded", expanded)]:
            if label == "native":
                route = "aclnn"
                err = 0.0
            else:
                fn = torch.compile(fn, fullgraph=True, dynamic=False)
                y, code = run_and_get_code(fn, x)
                route = "aclnn" if "torch.ops.aten._log_softmax.default(" in "".join(code) else "triton"
                torch.testing.assert_close(y, ref, rtol=1e-4, atol=1e-5)
                err = (y - ref).abs().max().item()
                del y
            sizes.append(1 if route == "aclnn" else "".join(code).count(".run("))
            cases.append((x, label, route, fn, err))
            print("route", rows, cols, label, route, err, flush=True)
        del ref

    # Warm every callable again after run_and_get_code reset the Dynamo cache.
    for x, _, _, fn, _ in cases:
        fn(x)
    torch.npu.synchronize()
    directory = Path("profile").resolve()
    prof = NPUProfiler(enable=True, warmup=5, active=25, save_path=str(directory))
    prof.start()
    for _ in range(30):
        for x, _, _, fn, _ in cases:
            fn(x)
        torch.npu.synchronize()
        prof.step()
    prof.stop()
    trace, = directory.rglob("step_trace_time.csv")
    times = read(trace)
    events = read(trace.with_name("kernel_details.csv"))
    assert len(times) == 25 and len(events) % 25 == 0
    assert abs(sum(float(e["Duration(us)"]) for e in events) - sum(float(s["Computing"]) for s in times)) < 1e-3
    n = len(events) // 25
    names = [e["Name"] for e in events[:n]]
    assert [e["Name"] for e in events] == names * 25
    print("kernels", names, flush=True)
    assert min(sizes) > 0 and n == sum(sizes), (n, sizes)
    start = 0
    with open("standalone.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["rows", "columns", "case", "route", "max_abs", "median_us", "kernel"])
        for i, (x, label, route, _, err) in enumerate(cases):
            end = start + sizes[i]
            us = median(sum(float(e["Duration(us)"]) for e in events[j + start:j + end])
                        for j in range(0, len(events), n))
            assert ("LogSoftmax" in names[start]) == (route == "aclnn")
            out.writerow([*x.shape, label, route, err, us, "+".join(names[start:end])])
            start = end


if __name__ == "__main__":
    main()
