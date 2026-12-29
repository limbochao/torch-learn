"""Check FP32 SDPA at the Electra shape, including dropout probabilities and dV."""
import csv

import torch
from torch.nn import functional as F
from torch_npu.utils._dynamo import register_inductor_npu


def attention(q, k, v, p):
    return F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=False, scale=0.125)


def plain(q, k, v):
    return torch.softmax((q @ k.transpose(-1, -2)) / 8.0, dim=-1) @ v


def plain_dropout(q, k, v):
    weights = torch.softmax((q @ k.transpose(-1, -2)) / 8.0, dim=-1)
    return F.dropout(weights, p=0.1, training=True) @ v


def main():
    register_inductor_npu()
    torch.manual_seed(20261229)
    torch.npu.manual_seed(20261229)
    compiled = torch.compile(attention, dynamic=False, fullgraph=True)
    shape = (32, 512, 4, 64)

    def parameter(init):
        return init(shape, device="npu", dtype=torch.float32).transpose(1, 2).requires_grad_()

    q, k, v = [parameter(torch.randn) for _ in range(3)]
    dy = torch.randn_like(v)
    expected = plain(q, k, v)
    actual = compiled(q, k, v, 0.0)
    reference = torch.autograd.grad(expected, (q, k, v), dy)
    grads = torch.autograd.grad(actual, (q, k, v), dy)
    rows = []
    for key, a, b in zip(("out", "dq", "dk", "dv"), (expected, *reference), (actual, *grads)):
        delta = (a - b).abs()
        ratio = delta.norm() / a.norm()
        row = [0.0, key, a.numel(), delta.max().item(), ratio.item(), ""]
        print("CHECK", *row, flush=True)
        rows.append(row)

    # With zero scores, the first 64 value rows expose 64 columns of the scaled keep mask.
    q, k, v = [parameter(torch.zeros) for _ in range(3)]
    with torch.no_grad():
        v[:, :, :64, :].copy_(torch.eye(64, device="npu").expand(32, 4, 64, 64))
    scale = 1.0 / (512 * 0.9)
    for trial in range(5):
        result = compiled(q, k, v, 0.1)
        dq, dk, dv = torch.autograd.grad(result, (q, k, v), torch.ones_like(result))
        zero = result == 0
        dropped = zero.float().mean().item()
        target = (~zero).float() * scale
        torch.testing.assert_close(result, target, rtol=1e-5, atol=1e-8)
        torch.testing.assert_close(dq, torch.zeros_like(dq), rtol=0, atol=0)
        torch.testing.assert_close(dk, torch.zeros_like(dk), rtol=0, atol=0)
        # dV for these 64 keys must sum the same masked probabilities across queries.
        target_grad = target.sum(dim=2, keepdim=False).unsqueeze(-1).expand(32, 4, 64, 64)
        visible = dv[:, :, :64, :]
        torch.testing.assert_close(visible, target_grad, rtol=1e-4, atol=1e-5)
        row = [0.1, f"dv_visible_{trial}", visible.numel(), (visible - target_grad).abs().max().item(), "", dropped]
        print("CHECK", *row, flush=True)
        rows.append(row)
    baseline = torch.compile(plain_dropout, dynamic=False, fullgraph=True)
    for key, fn in (("eager", plain_dropout), ("triton", baseline)):
        for trial in range(5):
            result = fn(q, k, v)
            zero = result == 0
            err = (result - (~zero).float() * scale).abs().max().item()
            row = [0.1, f"{key}_{trial}", result.numel(), err, "", zero.float().mean().item()]
            print("CHECK", *row, flush=True)
            rows.append(row)
    with open("precision.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dropout", "output", "elements", "max_abs", "relative_l2", "observed_drop_rate"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
