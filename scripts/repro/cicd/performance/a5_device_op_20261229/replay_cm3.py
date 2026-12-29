"""Replay a trusted CM3 dynamic Softmax kernel from the local TorchBench output."""
import csv
import importlib.util
from pathlib import Path
from statistics import median
import sys

import torch
from torch_npu.utils._dynamo import register_inductor_npu

from cm3_positive import attention, read
from profiler import NPUProfiler


def load_kernel(source):
    # Only use the output_code.py generated in this experiment, which contains executable Python.
    name = "triton_red_fused__softmax_add_nan_to_num_prepare_softmax_online_slice_unsqueeze_58"
    code = source.read_text()
    start = code.index("@triton.jit\ndef " + name + "(")
    body = code[start:code.index("\n'''", start)]
    assert "18*x0 + ks0*x0" in body and body.count("tl.range(") == 2
    assert "triton_helpers.online_softmax_reduce(" in body
    path = Path("layer18_kernel.py").resolve()
    imports = (
        "import triton\nimport triton.language as tl\n"
        "from torch_npu._inductor.runtime import triton_helpers\n"
        "from torch_npu._inductor.runtime.triton_helpers import libdevice\n"
    )
    path.write_text(imports + body + "\n")
    spec = importlib.util.spec_from_file_location("layer18_kernel", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, name)


@torch.no_grad()
def main():
    register_inductor_npu()
    kernel = load_kernel(Path(sys.argv[1]))
    torch.manual_seed(20261229)
    torch.npu.manual_seed(20261229)
    mask = torch.zeros(2048, 2048, device="npu")
    lengths = list(range(42, 1555, 24))
    samples = []
    for length in lengths:
        x = torch.randn(16, 1, length, device="npu")
        x[0, 0, 0] = float("nan")
        x[1, 0, 0] = float("inf")
        x[2, 0, 0] = float("-inf")
        samples.append((x, attention(x, mask)))

    def launch(x, width):
        length = x.size(-1)
        kernel[(16,)](x, mask, length - 18, 16, length, 1, width, num_warps=16, num_stages=2,
                      compile_mode="simt_only")

    results = []
    for width in (4, 64, 128, 512):
        for x, ref in samples:
            test = x.clone()
            launch(test, width)
            torch.testing.assert_close(test, ref, atol=1e-6, rtol=1e-4)
        print("CORRECT", width, len(lengths), flush=True)
        batches = [[x.clone() for x, _ in samples] for _ in range(30)]
        output = Path("profile") / str(width)
        prof = NPUProfiler(enable=True, warmup=5, active=25, save_path=str(output.resolve()))
        torch.npu.synchronize()
        prof.start()
        for batch in batches:
            for x in batch:
                launch(x, width)
            torch.npu.synchronize()
            prof.step()
        prof.stop()
        trace, = output.rglob("step_trace_time.csv")
        steps = list(read(trace))
        kernels = list(read(trace.parent / "kernel_details.csv"))
        assert len(steps) == 25 and len(kernels) == 25 * len(lengths)
        assert len({k["Name"] for k in kernels}) == 1
        us = [float(k["Duration(us)"]) for k in kernels]
        assert abs(sum(us) - sum(float(s["Computing"]) for s in steps)) < 1e-4
        calls = [us[i:i + 64] for i in range(0, len(us), 64)]
        row = [width, 16, 1, 25, len(lengths), median(map(sum, calls)), median(us[::64]), median(us[63::64])]
        print("MEASURE", *row, flush=True)
        results.append(row)
        del batches
    with open("comparison.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["r0_block", "warps", "xblock", "steps", "calls_per_step", "sum_median_us", "L42_us", "L1554_us"])
        out.writerows(results)


if __name__ == "__main__":
    main()
