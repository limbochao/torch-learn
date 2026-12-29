"""Check full-graph GraphSAGE output against the same A5 FP32 model in eager mode."""
import csv
import sys

import torch
from torch_npu.utils._dynamo import register_inductor_npu

from l20_probe import gnn_scatter


@torch.no_grad()
def main():
    from npu_support import _patch_basic_gnn_batch, _patch_environment_variables

    register_inductor_npu()
    _patch_environment_variables()
    _patch_basic_gnn_batch()
    from torchbenchmark.models.basic_gnn_sage import Model

    mode = sys.argv[1]
    assert mode in ("agg", "both", "combined")
    gnn_scatter(True, mode != "agg", mode == "combined")
    assert not torch.are_deterministic_algorithms_enabled()
    torch.manual_seed(20261229)
    torch.npu.manual_seed(20261229)
    model, args = Model(test="eval", device="npu").get_module()
    model.eval()
    compiled = torch.compile(model, fullgraph=True)
    with open("precision.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["mode", "seed", "run", "elements", "max_abs", "mean_abs"])
        for seed in range(20261229, 20261232):
            if seed != 20261229:
                torch.manual_seed(seed)
                torch.npu.manual_seed(seed)
                _, args = Model(test="eval", device="npu").get_module()
            x, edges = args
            assert x.shape == (100000, 64) and edges.shape == (2, 2000000)
            assert x.dtype == torch.float32 and edges.dtype == torch.int64
            ref = model(*args)
            for repeat in range(3):
                result = compiled(*args)
                torch.testing.assert_close(result, ref, rtol=1e-4, atol=1e-5)
                err = (result.double().cpu() - ref.double().cpu()).abs()
                record = [mode, seed, repeat, ref.numel(), err.max().item(), err.mean().item()]
                print("CHECK", *record, flush=True)
                out.writerow(record)


if __name__ == "__main__":
    main()
