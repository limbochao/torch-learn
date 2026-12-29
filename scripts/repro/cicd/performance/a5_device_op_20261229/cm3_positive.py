"""Isolate the dynamic Softmax traversal and two-step KV layout in cm3leon_generate."""
import csv
import os
from pathlib import Path
from statistics import median

import torch
import torch_npu
from torch._inductor import config
from torch_npu.utils._dynamo import register_inductor_npu

from profiler import NPUProfiler


def attention(x, mask):
    return torch.softmax(torch.nan_to_num(x) + mask[:1, :1].unsqueeze(0), dim=-1)


def symbolic_attention(x, mask):
    return attention(x, mask)


def fixed_attention(x, mask):
    return attention(x, mask)


def append_and_multiply(values, row1, row2, probs):
    v = torch.cat((values, row1), dim=1)
    y = torch.bmm(probs, v)
    return y, torch.cat((v, row2), dim=1)


def regular_cat(values, row1, row2, probs):
    return append_and_multiply(values, row1, row2, probs)


def pointwise_cat(values, row1, row2, probs):
    return append_and_multiply(values, row1, row2, probs)


def mark_seq(t, dim, lo, hi):
    torch._dynamo.mark_dynamic(t, dim, min=lo, max=hi)
    return t


def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def measure(label, invoke):
    output = Path('profile') / label
    prof = NPUProfiler(enable=True, warmup=5, active=25, save_path=str(output.resolve()))
    torch.npu.synchronize()
    prof.start()
    for _ in range(30):
        for _ in range(10):
            invoke()
        torch.npu.synchronize()
        prof.step()
    prof.stop()
    trace, = output.rglob("step_trace_time.csv")
    active = list(read(trace))
    assert len(active) == 25
    kernels = list(read(trace.parent / "kernel_details.csv"))
    # A step marker can split an invocation. Reconstruct each call from its ordered kernel sequence.
    invocations = 25 * 10
    count, remainder = divmod(len(kernels), invocations)
    assert count and not remainder
    names = [r["Name"] for r in kernels[:count]]
    times = []
    for start in range(0, len(kernels), count):
        group = kernels[start:start + count]
        assert [r["Name"] for r in group] == names
        times.append([float(r["Duration(us)"]) for r in group])
    assert abs(sum(map(sum, times)) - sum(float(r["Computing"]) for r in active)) < 1e-4
    duration = median(map(sum, times))
    print("MEASURE", label, "median_us", duration, "calls", count,
          "kernels", list(zip(names, map(median, zip(*times)))), flush=True)
    variant, length = label.split("_")
    return [variant, length, invocations, count, duration, "|".join(names)]


@torch.no_grad()
def main():
    assert not os.environ.get('NPU_INDUCTOR_FALLBACK_LIST')
    register_inductor_npu()
    from torch_npu._inductor import config as nc, _get_backend
    from torch_npu._inductor.profiler import KernelMonitor
    assert _get_backend() == 'default' and nc.aggresive_autotune and KernelMonitor
    assert 'libmspti.so' in Path('/proc/self/maps').read_text()
    assert torch.npu.device_count() == 1 and torch.npu.current_device() == 0
    print('BACKEND', _get_backend(), 'MSPTI', KernelMonitor, 'autotune', nc.aggresive_autotune, flush=True)
    torch.manual_seed(20261229)
    torch.npu.manual_seed(20261229)
    dyn = torch.compile(symbolic_attention, fullgraph=True)
    static = torch.compile(fixed_attention, fullgraph=True, dynamic=False)
    regular = torch.compile(regular_cat, fullgraph=True)
    forced = torch.compile(pointwise_cat, fullgraph=True)
    cases = []
    for length in (385, 1537):
        x = torch.randn(16, 1, length, device='npu')
        x[0, 0, 0] = float('nan')
        x[1, 0, 0] = float('-inf')
        x[2, 0, 0] = float('inf')
        mask = torch.zeros((2048, 2048), device='npu')
        expected = attention(x, mask)
        xs = x.clone()
        mark_seq(x, 2, 25, 1560)
        soft = [('dynamic', dyn, (x, mask)), ('static', static, (xs, mask))]
        for name, fn, args in soft:
            actual = fn(*args)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
            cases.append((f'{name}_{length}', fn, args, False))
        v0 = mark_seq(torch.randn(16, length-1, 96, device='npu'), 1, 24, 1559)
        v1 = torch.randn(16, 1, 96, device='npu')
        v2 = torch.randn_like(v1)
        p = mark_seq(expected.contiguous(), 2, 25, 1560)
        args = (v0, v1, v2, p)
        target = append_and_multiply(*args)
        for name, fn, force in [('regular', regular, False), ('pointwise', forced, True)]:
            with config.patch(force_pointwise_cat=force):
                actual = fn(*args)
                torch.testing.assert_close(actual[0], target[0], rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(actual[1], target[1], rtol=0, atol=0)
                cases.append((f'{name}_{length}', fn, args, force))
        padded = torch.cat((v0, v1, v2), dim=1)
        prefix = padded[:, :length, :]
        dense = prefix.contiguous()
        assert prefix.stride() == (96*(length+1), 96, 1)
        assert dense.stride() == (96*length, 96, 1)
        for name, operand in [('stride', prefix), ('dense', dense)]:
            torch.testing.assert_close(torch.bmm(p, operand), target[0], rtol=1e-4, atol=1e-5)
            cases.append((f'{name}_{length}', torch.bmm, (p, operand), False))
        print('CORRECT', length, flush=True)
    rows = []
    for name, fn, args, force in cases:
        with config.patch(force_pointwise_cat=force):
            for _ in range(5):
                fn(*args)
            rows.append(measure(name, lambda: fn(*args)))
    with Path('comparison.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(["variant", "kv_len", "invocations", "kernels_per_call", "median_us", "kernel_sequence"])
        w.writerows(rows)


if __name__ == '__main__':
    main()
