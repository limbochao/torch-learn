"""Compare eager and Inductor LayerNorm on A5. Run with --artifacts DIR to save the failing kernel."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch


INPUT_INDICES = (1, 2, 3, 4)
OUTPUT_NAMES = ("residual", "mean", "normalized", "rstd")
ATOL = 1e-5
RTOL = 1.3e-6
FIXED_CONFIG = {
    "X0BLOCK": 16,
    "X0BLOCK_SUB": 16,
    "R1BLOCK_SUB": 768,
    "compile_mode": "simd_simt_template",
    "multibuffer": False,
}


def load_inputs(data):
    if data is not None:
        captured = torch.load(data, map_location="cpu", weights_only=True)
        return tuple(captured[index].detach() for index in INPUT_INDICES)

    generator = torch.Generator(device="cpu").manual_seed(0)
    lhs, rhs = (torch.randn((1, 512, 768), dtype=torch.float32, generator=generator) for _ in range(2))
    return lhs, rhs, torch.ones(768, dtype=torch.float32), torch.zeros(768, dtype=torch.float32)


def fixed_launch_config():
    from torch_npu._inductor.runtime import triton_heuristics

    get_configs = triton_heuristics.triton_config_npu_index

    def select_config(*args, **kwargs):
        configs = get_configs(*args, **kwargs)
        matches = [
            config for config in configs
            if all(config.kwargs.get(key) == value for key, value in FIXED_CONFIG.items())
            and config.num_warps == 1 and config.num_stages == 2
        ]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one LayerNorm launch config matching {FIXED_CONFIG}, got {matches}")
        return matches

    return patch.object(triton_heuristics, "triton_config_npu_index", new=select_config)


def layernorm(lhs, rhs, weight, bias):
    # Preserve the dumped FX graph's two-pass LayerNorm and four outputs.
    residual = (lhs + rhs).clone()
    mean = residual.sum(dim=2, keepdim=True) / 768.0
    centered = residual - mean.expand(1, 512, 768)
    variance = centered.square().sum(dim=2, keepdim=True) / 768.0
    rstd = (variance + 1e-12).rsqrt()
    normalized = centered * rstd.expand(1, 512, 768)
    normalized = normalized * weight.expand(1, 512, 768) + bias.expand(1, 512, 768)
    return residual, mean, normalized, rstd.clone()


def compare_outputs(actual, eager):
    passed = []
    for name, got, expected in zip(OUTPUT_NAMES, actual, eager, strict=True):
        max_abs = (got.double() - expected.double()).abs().max().item()
        try:
            torch.testing.assert_close(got, expected, atol=ATOL, rtol=RTOL, equal_nan=True)
        except AssertionError as error:
            print(f"{name}: FAIL max_abs={max_abs:.8g}")
            print(error)
            passed.append(False)
        else:
            print(f"{name}: PASS max_abs={max_abs:.8g}")
            passed.append(True)
    return all(passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Original data.pth. The default uses seeded synthetic FP32 inputs.")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--artifacts", type=Path, help="Save generated code and outputs outside the repository.")
    args = parser.parse_args()

    import torch_npu
    from torch._inductor import config
    from torch._inductor.utils import run_and_get_code

    torch.use_deterministic_algorithms(True)
    inputs = tuple(value.to(args.device) for value in load_inputs(args.data))
    print(f"torch={torch.__version__}, torch_npu={torch_npu.__version__}, device={args.device}")
    print("input source", "synthetic seed=0" if args.data is None else "captured data.pth")
    print("fixed launch config", FIXED_CONFIG, "num_warps=1 num_stages=2")

    # The original accuracy dump was captured with split reductions disabled.
    with torch.no_grad(), config.patch(split_reductions=False), fixed_launch_config():
        eager = tuple(value.cpu() for value in layernorm(*inputs))
        compiled = torch.compile(layernorm, fullgraph=True, dynamic=False)
        if args.artifacts is None:
            actual = compiled(*inputs)
        else:
            actual, sources = run_and_get_code(compiled, *inputs)
        actual = tuple(value.cpu() for value in actual)

    if args.artifacts is not None:
        args.artifacts.mkdir(parents=True, exist_ok=True)
        for index, source in enumerate(sources):
            (args.artifacts / f"output_code_{index}.py").write_text(source, encoding="utf-8")
        torch.save({"eager": eager, "compiled": actual}, args.artifacts / "outputs.pth")

    return 0 if compare_outputs(actual, eager) else 1


if __name__ == "__main__":
    raise SystemExit(main())
