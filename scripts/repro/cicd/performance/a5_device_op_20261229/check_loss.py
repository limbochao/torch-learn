"""Check Electra-sized FP32 cross-entropy with a second gradient on returned logits."""
import csv

import torch
from torch.nn import functional as F
from torch_npu.utils._dynamo import register_inductor_npu

from l20_probe import electra_loss


def loss_and_logits(x, bias, labels):
    logits = x + bias
    target = F.pad(labels, (0, 1), value=-100)[:, 1:].contiguous()
    loss = F.cross_entropy(logits.view(-1, 30522), target.view(-1), ignore_index=-100)
    return loss, logits


def results(fn, x, bias, labels, tangent):
    loss, logits = fn(x, bias, labels)
    dx, db = torch.autograd.grad((loss, logits), (x, bias), (torch.ones_like(loss), tangent))
    return loss.detach(), logits.detach(), dx, db


def compare(ref, actual, rtol, atol):
    error = 0.0
    for a, b in zip(ref.reshape(-1).split(8_000_000), actual.reshape(-1).split(8_000_000)):
        torch.testing.assert_close(b, a, rtol=rtol, atol=atol)
        error = max(error, (a - b).abs().max().item())
    return error


def main():
    register_inductor_npu()
    electra_loss()
    torch.manual_seed(20261229)
    torch.npu.manual_seed(20261229)
    x = torch.randn((32, 512, 30522), device="npu", dtype=torch.float32, requires_grad=True)
    bias = torch.randn(30522, device="npu", dtype=x.dtype, requires_grad=True)
    labels = torch.randint(30522, (32, 512), device="npu")
    labels[0, 16:48] = -100
    compiled = torch.compile(loss_and_logits, dynamic=False, fullgraph=True)
    with open("precision.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["tangent", "output", "elements", "rtol", "atol", "max_abs"])
        for case in ("zeros", "nonzero"):
            tangent = torch.zeros_like(x)
            if case == "nonzero":
                tangent.normal_(std=1e-5)
            ref = results(loss_and_logits, x, bias, labels, tangent)
            actual = results(compiled, x, bias, labels, tangent)
            checks = [("loss", 1e-4, 1e-5), ("logits", 0, 0), ("dx", 1e-4, 1e-8), ("db", 1e-4, 1e-7)]
            for (name, rtol, atol), a, b in zip(checks, ref, actual):
                error = compare(a, b, rtol, atol)
                row = [case, name, a.numel(), rtol, atol, error]
                print("CHECK", *row, flush=True)
                w.writerow(row)
            del ref, actual, tangent


if __name__ == "__main__":
    main()
