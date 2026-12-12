"""Swin LayerNorm parameter gradients from kernel triton_per_fused__unsafe_view_clone_native_lay_51.

The ATen operations and layouts come from the kernel's Graph fragment.
Inputs are seeded synthetic values with the captured shapes, strides, and dtypes.
"""

import argparse

import torch


def eager_forward(mm_37, view_547, getitem_190, getitem_191):
    view_809 = torch.ops.aten.reshape.default(mm_37, [8, 2, 2, 7, 7, 512])
    permute_359 = torch.ops.aten.permute.default(view_809, [0, 1, 3, 2, 4, 5])
    clone_292 = torch.ops.aten.clone.default(permute_359, memory_format=torch.contiguous_format)
    view_810 = torch.ops.aten.reshape.default(clone_292, [8, 14, 14, 512])
    sub_51 = torch.ops.aten.sub.Tensor(view_547, getitem_190)
    mul_177 = torch.ops.aten.mul.Tensor(sub_51, getitem_191)
    mul_183 = torch.ops.aten.mul.Tensor(view_810, mul_177)
    sum_88 = torch.ops.aten.sum.dim_IntList(mul_183, [0, 1, 2])
    sum_89 = torch.ops.aten.sum.dim_IntList(view_810, [0, 1, 2])
    return sum_88, sum_89


def make_inputs(device):
    generator = torch.Generator(device="cpu").manual_seed(0)
    layouts = (
        ((1568, 512), (512, 1)),
        ((8, 14, 14, 512), (100352, 7168, 512, 1)),
        ((8, 14, 14, 1), (196, 14, 1, 1)),
        ((8, 14, 14, 1), (196, 14, 1, 1)),
    )
    inputs = []
    for index, (shape, stride) in enumerate(layouts):
        tensor = torch.empty_strided(shape, stride, dtype=torch.float32, device=device)
        if index == 3:
            values = torch.rand(shape, generator=generator, dtype=torch.float32) + 0.5
        else:
            values = torch.randn(shape, generator=generator, dtype=torch.float32)
        inputs.append(tensor.copy_(values))
    return tuple(inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="Tensor device, for example cpu, cuda:0, or npu:0")
    parser.add_argument("--compile", action="store_true", help="Compile the ATen graph and check both outputs")
    args = parser.parse_args()
    if args.device.split(":")[0] == "npu":
        import torch_npu

        torch_npu.npu.set_device(args.device)

    inputs = make_inputs(args.device)
    print(f"torch={torch.__version__}, device={args.device}, dynamic=False, seed=0, synthetic_inputs=True", flush=True)
    for name, tensor in zip(("mm_37", "view_547", "getitem_190", "getitem_191"), inputs):
        print(f"{name} shape={tuple(tensor.shape)} stride={tensor.stride()} dtype={tensor.dtype}", flush=True)

    expected = eager_forward(*inputs)
    names = ("dweight", "dbias")
    for name, tensor in zip(names, expected):
        assert tuple(tensor.shape) == (512,) and tensor.stride() == (1,) and tensor.dtype == torch.float32
        print(f"eager {name} shape={tuple(tensor.shape)} stride={tensor.stride()} dtype={tensor.dtype}", flush=True)

    if args.compile:
        compiled = torch.compile(eager_forward, backend="inductor", dynamic=False, fullgraph=True)
        actual = compiled(*inputs)
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-5)
        for name, result, reference in zip(names, actual, expected):
            print(f"compiled {name} max_abs_error={(result - reference).abs().max().item():.6g}", flush=True)


if __name__ == "__main__":
    main()
