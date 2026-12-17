"""复现 reshape -> permute -> clone -> reshape -> sum 反向 Triton kernel。

根据用户提供的 AOT backward graph fragment 还原原始 eager forward：

    flat:  bf16[76800, 128]
    bias:  bf16[1, 128]
    z = flat + bias
    z = z.reshape(200, 2, 192, 128)
    z = z.permute(0, 2, 1, 3)
    z = z.clone(memory_format=torch.contiguous_format)
    out = z.reshape(200, 192, 256)

对 out 使用 bf16[200, 192, 256] 的 grad_out 执行 autograd.grad 时，Inductor
反向应生成如下图片段：

    reshape(grad_out, [200, 192, 2, 128])
    permute(..., [0, 2, 1, 3])
    clone(..., contiguous)
    reshape(..., [76800, 128])
    sum(..., dim=0, keepdim=True)

输入为固定 seed 的合成数据，不依赖模型、数据集或原始缓存。

运行（默认 NPU）：
    python permute_clone_sum_backward_repro.py
    python permute_clone_sum_backward_repro.py --device cuda
    python permute_clone_sum_backward_repro.py --device cpu

查看编译生成的 Triton 代码：
    TORCH_LOGS=output_code python permute_clone_sum_backward_repro.py
"""

import argparse
import os

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "default")

import torch


FLAT_SHAPE = (76800, 128)
BIAS_SHAPE = (1, 128)
OUTPUT_SHAPE = (200, 192, 256)


def eager_forward(flat, bias):
    hidden = flat + bias
    hidden = hidden.reshape(200, 2, 192, 128)
    hidden = hidden.permute(0, 2, 1, 3)
    hidden = hidden.clone(memory_format=torch.contiguous_format)
    return hidden.reshape(200, 192, 256)


def make_inputs(device, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    flat = torch.randn(FLAT_SHAPE, generator=generator, dtype=torch.float32).to(torch.bfloat16)
    bias = torch.randn(BIAS_SHAPE, generator=generator, dtype=torch.float32).to(torch.bfloat16)
    grad_out = torch.randn(
        OUTPUT_SHAPE, generator=generator, dtype=torch.float32
    ).to(torch.bfloat16)
    return flat.to(device), bias.to(device), grad_out.to(device)


def run_autograd(forward, flat, bias, grad_out):
    flat = flat.detach().clone().requires_grad_(True)
    bias = bias.detach().clone().requires_grad_(True)
    output = forward(flat, bias)
    grad_flat, grad_bias = torch.autograd.grad(
        output, (flat, bias), grad_outputs=grad_out
    )
    return output.detach(), grad_flat.detach(), grad_bias.detach()


def compare(name, actual, expected):
    assert actual.shape == expected.shape, f"{name}: {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{name}: {actual.dtype} != {expected.dtype}"
    assert torch.isfinite(actual).all().item(), f"{name}: non-finite value in compiled output"

    max_abs_diff = (actual.float() - expected.float()).abs().max().item()
    print(
        f"{name}: shape={tuple(actual.shape)}, dtype={actual.dtype}, "
        f"max_abs_diff={max_abs_diff:.6g}",
        flush=True,
    )
    torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=1e-2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu", help="npu[:index], cuda[:index], or cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.device.split(":", 1)[0] == "npu":
        import torch_npu

        print(f"torch_npu={torch_npu.__version__}", flush=True)

    flat, bias, grad_out = make_inputs(args.device, args.seed)
    print(
        f"torch={torch.__version__}, device={flat.device}, seed={args.seed}, "
        "inputs=synthetic",
        flush=True,
    )
    print(
        f"flat={tuple(flat.shape)}, bias={tuple(bias.shape)}, "
        f"grad_out={tuple(grad_out.shape)}, dtype={flat.dtype}",
        flush=True,
    )
    print("backend=inductor, fullgraph=True, dynamic=False", flush=True)

    expected = run_autograd(eager_forward, flat, bias, grad_out)
    print(
        f"eager forward: shape={tuple(expected[0].shape)}, stride={expected[0].stride()}",
        flush=True,
    )

    compiled_forward = torch.compile(
        eager_forward, backend="inductor", fullgraph=True, dynamic=False
    )
    actual = run_autograd(compiled_forward, flat, bias, grad_out)

    compare("forward", actual[0], expected[0])
    compare("grad_flat", actual[1], expected[1])
    compare("grad_bias", actual[2], expected[2])
    print("PASS compiled vs eager", flush=True)


if __name__ == "__main__":
    main()
