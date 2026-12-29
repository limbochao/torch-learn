"""Isolate the dynamic Softmax traversal in cm3leon_generate."""
import csv
import os
import sys
from pathlib import Path

import torch
from torch._inductor import config
from torch_npu.utils._dynamo import register_inductor_npu

from cm3_positive import attention, mark_seq, measure, symbolic_attention
from l20_probe import allow_online


def online_attention(x, mask):
    return attention(x, mask)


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
    allow_online()
    dyn = torch.compile(symbolic_attention, fullgraph=True)
    online = torch.compile(online_attention, fullgraph=True)
    if len(sys.argv) > 1:
        first = int(sys.argv[1])
        assert 25 <= first <= 1560
        sample = mark_seq(torch.zeros(16, 1, first, device="npu"), 2, 25, 1560)
        mask = torch.zeros((2048, 2048), device="npu")
        for fn, enable in ((dyn, False), (online, True)):
            with config.patch(online_softmax=enable):
                fn(sample, mask)
    cases = []
    for length in (25, 385, 769, 1153, 1537, 1560):
        x = torch.randn(16, 1, length, device="npu")
        x[0, 0, 0] = float("nan")
        x[1, 0, 0] = float("-inf")
        x[2, 0, 0] = float("inf")
        mask = torch.zeros((2048, 2048), device="npu")
        expected = attention(x, mask)
        mark_seq(x, 2, 25, 1560)
        for name, fn, enable in [("regular", dyn, False), ("online", online, True)]:
            with config.patch(online_softmax=enable):
                actual = fn(x, mask)
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
                cases.append((f"{name}_{length}", fn, (x, mask), enable))
        print("CORRECT", length, flush=True)
    rows = []
    for name, fn, args, enable in cases:
        with config.patch(online_softmax=enable):
            for _ in range(5):
                fn(*args)
            rows.append(measure(name, lambda: fn(*args)))
    with Path('comparison.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(["variant", "kv_len", "invocations", "kernels_per_call", "median_us", "kernel_sequence"])
        w.writerows(rows)


if __name__ == '__main__':
    main()
