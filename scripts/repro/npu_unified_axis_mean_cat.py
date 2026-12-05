"""Run the FP16 mean + cat forward from Ascend/pytorch PR !51001.

    python npu_unified_axis_mean_cat.py
    python npu_unified_axis_mean_cat.py --device npu --compile
    python npu_unified_axis_mean_cat.py --device npu --compile --no-combo
"""

import argparse

import torch


def eager_forward(x, y, pad):
    aten = torch.ops.aten
    a = aten.reshape.default(aten.mean.dim(x, [2]), [199, 640])
    b = aten.reshape.default(aten.mean.dim(y, [2]), [199, 640])
    return a, b, aten.cat.default([pad, a, b, pad, pad], 1)


def make_inputs(device):
    generator = torch.Generator().manual_seed(0)
    shapes = ((199, 10, 6, 64), (199, 10, 10, 64), (199, 640))
    return tuple(torch.randn(shape, dtype=torch.float16, generator=generator).to(device) for shape in shapes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "npu"), default="cpu")
    parser.add_argument("--compile", action="store_true", help="compare NPU Inductor output with eager")
    parser.add_argument("--no-combo", action="store_true", help="turn off ComboKernel for NPU compilation")
    args = parser.parse_args()
    if args.compile and args.device != "npu":
        parser.error("--compile requires --device npu")
    if args.no_combo and not args.compile:
        parser.error("--no-combo requires --compile")
    if args.device == "npu":
        import torch_npu  # noqa: F401  Registers the NPU device and backend.

    inputs = make_inputs(args.device)
    for name, tensor in zip(("x", "y", "pad"), inputs):
        print(f"{name}: shape={tuple(tensor.shape)} stride={tensor.stride()} dtype={tensor.dtype}")
    expected = eager_forward(*inputs)
    print(f"eager output shapes: {[tuple(tensor.shape) for tensor in expected]}")

    if args.compile:
        from torch._inductor import config

        combo = not args.no_combo
        print(f"compile with fullgraph=True dynamic=False combo_kernels={combo} max_autotune=True", flush=True)
        with config.patch(
            combo_kernels=combo,
            combo_kernel_per_subkernel_blocks=True,
            max_autotune=True,
            cpp_wrapper=False,
            compile_threads=1,
            force_disable_caches=True,
        ):
            actual = torch.compile(eager_forward, fullgraph=True, dynamic=False)(*inputs)
        torch.npu.synchronize()
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
        print("PASS: all three outputs match eager")


if __name__ == "__main__":
    main()
