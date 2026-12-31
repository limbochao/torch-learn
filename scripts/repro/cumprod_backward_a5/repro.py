"""Run one Ascend950 zero-count prefix scan without Inductor or autotuning."""

import argparse
from importlib.metadata import version

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def add(a, b):
    return a + b


@triton.jit
def count_zeros(x, out, YBLOCK, XBLOCK, Y: tl.constexpr, X: tl.constexpr, SCAN: tl.constexpr):
    row = tl.program_id(0) * YBLOCK
    col = tl.program_id(1) * XBLOCK
    for i in range(tl.cdiv(YBLOCK, Y)):
        y = row + i * Y + tl.arange(0, Y)[:, None, None]
        for k in range(tl.cdiv(XBLOCK, X)):
            z = col + k * X + tl.arange(0, X)[None, None, :]
            r = tl.arange(0, 8)[None, :, None]
            idx = y * 512 + r * 64 + z
            mask = (y < tl.minimum(row + YBLOCK, 4)) & (z < tl.minimum(col + XBLOCK, 64))
            vals = tl.load(x + idx, mask, other=0.0)
            zeros = (vals == 0.0).to(tl.int32)
            if SCAN:
                zeros, = tl.associative_scan((zeros,), 1, add)
            tl.store(out + idx, zeros, mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(1, 2), default=1, help="first dimension of the scan tile")
    parser.add_argument("--width", type=int, choices=(4, 8), default=4, help="last dimension of the scan tile")
    parser.add_argument("--no-scan", action="store_true", help="store the zero indicators without scanning")
    parser.add_argument("--no-flatten", action="store_true", help="pass enable_flatten=False to Triton")
    args = parser.parse_args()

    torch.npu.set_device(0)
    print(
        f"torch={torch.__version__} torch_npu={torch_npu.__version__} "
        f"triton-ascend={version('triton-ascend')} device={torch.npu.get_device_name(0)}"
    )
    y, x, scan = args.rows, args.width, not args.no_scan
    # Omit the option on the default path so the backend chooses its own default.
    options = {"enable_flatten": False} if args.no_flatten else {}
    a = torch.ones((4, 8, 64), dtype=torch.float32, device="cpu")
    a[:, 4] = 0
    indicators = (a == 0).int()
    ref = indicators.cumsum(1, dtype=torch.int32) if scan else indicators
    inp = a.npu()
    out = torch.empty_like(inp, dtype=torch.int32)
    print(f"tile={(y, 8, x)} scan={scan} options={options} expected={ref[0, :, 0].tolist()}", flush=True)
    count_zeros[(2, 64 // x)](
        inp, out, 2, x, y, x, scan,
        num_warps=1, num_stages=2, compile_mode="simd_simt_template", multibuffer=False, **options
    )
    torch.npu.synchronize()
    actual = out.cpu()
    mismatches = (actual != ref).sum().item()
    print(f"actual={actual[0, :, 0].tolist()} mismatches={mismatches}/{ref.numel()}", flush=True)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    print("PASS")


if __name__ == "__main__":
    main()
