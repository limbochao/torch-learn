"""Replay the captured LayerNorm kernel on A5 with each combination of reduction masks."""

import argparse
import importlib.util
import sys
from pathlib import Path

import torch

from compare_eager_compile import compare_outputs, fixed_launch_config, load_inputs


CONDITION = (
    "tl.broadcast_to(((tl.ravel(triton_helpers.promote_to_tensor(x0_mask)) & "
    "tl.full([X0BLOCK_SUB], True, tl.int1)).reshape([X0BLOCK_SUB, 1])), [X0BLOCK_SUB, R1BLOCK_SUB])"
)


def unmasked_sum_line(source, result, operand):
    sum_line = f"        {result} = tl.sum({operand}, 1).reshape(X0BLOCK_SUB, 1)"
    if source.count(sum_line) != 1:
        raise ValueError(f"Expected a single unmasked sum in the captured DSL: {sum_line.strip()}")
    return sum_line


def restore_mask(source, result, operand):
    sum_line = unmasked_sum_line(source, result, operand)
    guarded = f"{operand}_masked"
    return source.replace(
        sum_line,
        f"        {guarded} = tl.where({CONDITION}, {operand}, 0)\n"
        f"        {result} = tl.sum({guarded}, 1).reshape(X0BLOCK_SUB, 1)",
    )


def add_sum_print(source, result, operand, label):
    sum_line = unmasked_sum_line(source, result, operand)
    return source.replace(sum_line, f'{sum_line}\n        tl.device_print("{label}", {result})')


def run_variant(directory, source, inputs):
    directory.mkdir(parents=True, exist_ok=True)
    module_path = directory / "output_code.py"
    module_path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(directory.name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    outputs = tuple(value.cpu() for value in module.call(list(inputs)))
    torch.save(outputs, directory / "outputs.pth")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Artifacts directory from compare_eager_compile.py.")
    parser.add_argument("--data", type=Path, help="Use the same captured data.pth as the baseline, if provided.")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument(
        "--print-sums", nargs="?", const="both", choices=("both", "residual", "centered-squared"),
        help="Insert tl.device_print after both sums or after the selected sum.",
    )
    args = parser.parse_args()

    import torch_npu  # noqa: F401 - registers the NPU device.

    torch.use_deterministic_algorithms(True)
    inputs = [value.to(args.device) for value in load_inputs(args.data)]
    baseline = torch.load(args.baseline / "outputs.pth", map_location="cpu", weights_only=True)
    source = (args.baseline / "output_code_0.py").read_text(encoding="utf-8")
    if args.print_sums in ("both", "residual"):
        source = add_sum_print(source, "tmp5", "tmp3", "layernorm sum residual")
    if args.print_sums in ("both", "centered-squared"):
        source = add_sum_print(source, "tmp12", "tmp10", "layernorm sum centered squared")
    if args.print_sums:
        replay_dir = args.baseline / "sum-print-replay" / args.print_sums
    else:
        replay_dir = args.baseline / "mask-replay"
    mean_mask = restore_mask(source, "tmp5", "tmp3")
    variance_mask = restore_mask(source, "tmp12", "tmp10")
    both_masks = restore_mask(mean_mask, "tmp12", "tmp10")
    variants = {"unmasked": source, "mean_mask": mean_mask, "variance_mask": variance_mask, "both_masks": both_masks}

    passed = {}
    with torch.no_grad(), fixed_launch_config():
        for label, variant in variants.items():
            print(label, flush=True)
            outputs = run_variant(replay_dir / label, variant, inputs)
            passed[label] = compare_outputs(outputs, baseline["eager"])
            if label == "unmasked":
                pairs = zip(outputs, baseline["compiled"], strict=True)
                if args.print_sums:
                    matches = all(torch.equal(got, expected) for got, expected in pairs)
                    print(f"unmasked outputs match original baseline: {matches}")
                else:
                    for got, expected in pairs:
                        torch.testing.assert_close(got, expected, atol=0, rtol=0)

    return 0 if all(passed[label] for label in ("mean_mask", "variance_mask", "both_masks")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
