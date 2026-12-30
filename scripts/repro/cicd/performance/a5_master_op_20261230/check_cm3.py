"""Check every dynamic key length from the CM3 workload against Eager."""
import csv

import torch
from torch._inductor import config
from torch._inductor.utils import run_and_get_code
from torch_npu.utils._dynamo import register_inductor_npu


def probabilities(x, mask):
    return torch.softmax(torch.nan_to_num(x) + mask[:1, :1].unsqueeze(0), dim=-1)


@torch.no_grad()
def main():
    register_inductor_npu()
    assert config.online_softmax
    torch.manual_seed(20261230)
    torch.npu.manual_seed(20261230)
    compiled = torch.compile(probabilities, fullgraph=True)
    mask = torch.zeros((2048, 2048), device="npu")
    total = 0
    values = []
    for length in range(25, 1561):
        x = torch.randn(16, 1, length, device="npu")
        x[0, 0, 0] = float("nan")
        x[1, 0, 0] = float("inf")
        x[2, 0, 0] = float("-inf")
        ref = probabilities(x, mask)
        if length == 25:
            torch._dynamo.mark_dynamic(x, 2, min=25, max=1560)
            actual, code = run_and_get_code(compiled, x, mask)
            assert "triton_helpers.online_softmax_reduce(" in "".join(code)
        else:
            actual = compiled(x, mask)
        diff = (actual - ref).abs()
        total += x.numel()
        values.append(torch.stack([diff.max(), (diff / (1e-6 + 1e-4 * ref.abs())).max()]))
    absolute, ratio = torch.stack(values).amax(dim=0).cpu().tolist()
    assert ratio <= 1.0, (absolute, ratio)
    with open("precision.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["min_length", "max_length", "cases", "elements", "rtol", "atol", "max_abs", "max_error_ratio"])
        out.writerow([25, 1560, len(values), total, 1e-4, 1e-6, absolute, ratio])
    print("CHECK", total, absolute, ratio, flush=True)


if __name__ == "__main__":
    main()
