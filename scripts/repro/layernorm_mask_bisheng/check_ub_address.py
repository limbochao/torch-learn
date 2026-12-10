"""Reconstruct the failing LayerNorm outputs from the wrong UB address using CPU tensors."""

import argparse
from pathlib import Path

import torch

from compare_eager_compile import load_inputs


ROWS_PER_BLOCK = 16
COLUMNS = 768
FP32_LANES = 64
RESIDUAL_STORE_BASE = 0x19840
FIRST_VECTOR_LOAD_BASE = 0x9840


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Artifacts directory from compare_eager_compile.py.")
    parser.add_argument("--data", type=Path, help="Use the same captured data.pth as the baseline, if provided.")
    args = parser.parse_args()

    torch.set_num_threads(1)
    lhs, rhs, weight, bias = load_inputs(args.data)
    outputs = torch.load(args.baseline / "outputs.pth", map_location="cpu", weights_only=True)
    residual, mean, normalized, rstd = outputs["compiled"]

    # In the failing binary, the two residual inputs occupy consecutive UB buffers.
    elements_per_block = ROWS_PER_BLOCK * COLUMNS
    ub_inputs = torch.cat((lhs.reshape(-1, elements_per_block), rhs.reshape(-1, elements_per_block)), dim=1)
    row_offsets = torch.arange(ROWS_PER_BLOCK)[:, None] * COLUMNS
    first_vector_offsets = FIRST_VECTOR_LOAD_BASE // residual.element_size() + row_offsets + torch.arange(FP32_LANES)
    wrong_residual = ub_inputs[:, first_vector_offsets].reshape_as(residual[..., :FP32_LANES])

    centered = residual - mean
    centered[..., :FP32_LANES] = wrong_residual - mean
    predicted_normalized = centered * rstd * weight + bias
    predicted_rstd = (centered.double().square().mean(-1, keepdim=True) + 1e-12).rsqrt()
    normalized_equal = torch.equal(predicted_normalized.view(torch.int32), normalized.view(torch.int32))
    rstd_max_abs = (predicted_rstd - rstd).abs().max().item()

    print(f"residual store UB base {RESIDUAL_STORE_BASE:#x}, first vector load UB base {FIRST_VECTOR_LOAD_BASE:#x}")
    print(f"normalized bitwise equal {normalized_equal}, rstd max abs error {rstd_max_abs:.8g}")
    assert normalized_equal
    torch.testing.assert_close(predicted_rstd.float(), rstd, atol=1e-6, rtol=1.3e-6)


if __name__ == "__main__":
    main()
