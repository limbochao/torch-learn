"""Standalone ATen forward for a fused reshape, add and LayerNorm subgraph."""

import argparse

import torch


INPUT_LAYOUTS = (
    ((32, 99, 870), (86130, 870, 1)),
    ((99, 58, 480), (27840, 480, 1)),
    ((480,), (1,)),
    ((480,), (1,)),
)
SEED = 20261209


def eager_forward(values, residual, weight, bias):
    aten = torch.ops.aten
    permuted = aten.permute.default(values, [1, 0, 2])
    contiguous = aten.clone.default(permuted, memory_format=torch.contiguous_format)
    reshaped = aten.reshape.default(contiguous, [99, 58, 480])
    summed = aten.add.Tensor(reshaped, residual)
    normalized = aten.native_layer_norm.default(summed, [480], weight, bias, 1e-6)[0]
    return (normalized,)


def make_inputs(device="cpu", seed=SEED):
    """Build synthetic FP16 values with the wrapper benchmark's shape and stride."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    inputs = []
    for shape, stride in INPUT_LAYOUTS:
        tensor = torch.empty_strided(shape, stride, dtype=torch.float16, device="cpu")
        tensor.normal_(generator=generator)
        inputs.append(tensor.to(device))
    return tuple(inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    if args.device.startswith("npu"):
        import torch_npu

        torch_npu.npu.set_device(args.device)
    inputs = make_inputs(args.device)
    for index, tensor in enumerate(inputs):
        print(f"input {index}: shape={tuple(tensor.shape)}, stride={tensor.stride()}, dtype={tensor.dtype}")
    with torch.inference_mode():
        (output,) = eager_forward(*inputs)
        assert (tuple(output.shape), output.stride()) == INPUT_LAYOUTS[1]
        assert output.dtype == torch.float16 and torch.isfinite(output).all().item()
        print(f"eager: shape={tuple(output.shape)}, stride={output.stride()}, dtype={output.dtype}")
        if args.compile:
            compiled = torch.compile(eager_forward, fullgraph=True, dynamic=False)
            torch.testing.assert_close(compiled(*inputs), (output,), rtol=5e-3, atol=5e-3)
            print("compile/eager check passed")


if __name__ == "__main__":
    main()
