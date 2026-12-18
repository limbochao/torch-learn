"""Controlled two-stage outer-reduction microbenchmark for [76800, 128] -> [128].

Evaluates the ceiling benefit of splitting the reduction axis R=76800 across
Vector cores while reading full contiguous rows (dim=128, 256B BF16) and
accumulating both dweight and dbias in one partial pass + tiny combine pass.

Note:
- `raw`: recomputes SiLU inside the partial kernel and computes dweight+dbias
  together on contiguous [76800, 128] inputs.
- `materialized`: consumes pre-materialized FP32 grad_main and BF16 x.
- Intended as a geometry / upper-bound reference for split-reduction design;
  not a drop-in replacement for full Inductor codegen.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path


def _preparse() -> None:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--device-id", type=int, default=0)
    args, _ = parser.parse_known_args()
    os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", str(args.device_id))


_preparse()

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def _two_stage_raw_partial(
    up_ptr,
    z_ptr,
    x_ptr,
    mean_ptr,
    rstd_ptr,
    pw_ptr,
    pb_ptr,
    rows,
    DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    RBLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows_per_split = (rows + SPLITS - 1) // SPLITS
    start = pid * rows_per_split
    end = tl.minimum(start + rows_per_split, rows)
    cols = tl.arange(0, DIM)[None, :]
    acc_w = tl.zeros([DIM], dtype=tl.float32)
    acc_b = tl.zeros([DIM], dtype=tl.float32)
    for r0 in range(start, end, RBLOCK):
        r = r0 + tl.arange(0, RBLOCK)[:, None]
        rmask = r < end
        offs = r * DIM + cols
        up = tl.load(up_ptr + offs, mask=rmask, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + offs, mask=rmask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=rmask, other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + r, mask=rmask, other=0.0)
        rstd = tl.load(rstd_ptr + r, mask=rmask, other=0.0)
        silu = z * tl.sigmoid(z)
        grad = up * silu
        norm = (x - mean) * rstd
        acc_b += tl.sum(grad, axis=0)
        acc_w += tl.sum(grad * norm, axis=0)
    out_offs = pid * DIM + tl.arange(0, DIM)
    tl.store(pw_ptr + out_offs, acc_w)
    tl.store(pb_ptr + out_offs, acc_b)


@triton.jit
def _two_stage_materialized_partial(
    grad_ptr,
    x_ptr,
    mean_ptr,
    rstd_ptr,
    pw_ptr,
    pb_ptr,
    rows,
    DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    RBLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows_per_split = (rows + SPLITS - 1) // SPLITS
    start = pid * rows_per_split
    end = tl.minimum(start + rows_per_split, rows)
    cols = tl.arange(0, DIM)[None, :]
    acc_w = tl.zeros([DIM], dtype=tl.float32)
    acc_b = tl.zeros([DIM], dtype=tl.float32)
    for r0 in range(start, end, RBLOCK):
        r = r0 + tl.arange(0, RBLOCK)[:, None]
        rmask = r < end
        offs = r * DIM + cols
        grad = tl.load(grad_ptr + offs, mask=rmask, other=0.0)
        x = tl.load(x_ptr + offs, mask=rmask, other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + r, mask=rmask, other=0.0)
        rstd = tl.load(rstd_ptr + r, mask=rmask, other=0.0)
        norm = (x - mean) * rstd
        acc_b += tl.sum(grad, axis=0)
        acc_w += tl.sum(grad * norm, axis=0)
    out_offs = pid * DIM + tl.arange(0, DIM)
    tl.store(pw_ptr + out_offs, acc_w)
    tl.store(pb_ptr + out_offs, acc_b)


@triton.jit
def _two_stage_combine(
    pw_ptr,
    pb_ptr,
    dw_ptr,
    db_ptr,
    SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    DIM: tl.constexpr,
):
    s = tl.arange(0, SPLITS_POW2)[:, None]
    c = tl.arange(0, DIM)[None, :]
    smask = s < SPLITS
    offs = s * DIM + c
    pw = tl.load(pw_ptr + offs, mask=smask, other=0.0)
    pb = tl.load(pb_ptr + offs, mask=smask, other=0.0)
    tl.store(dw_ptr + tl.arange(0, DIM), tl.sum(pw, axis=0).to(tl.bfloat16))
    tl.store(db_ptr + tl.arange(0, DIM), tl.sum(pb, axis=0).to(tl.bfloat16))


def bench_fn(fn, warmup: int, repeat: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) * 1000.0 / repeat


def rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.float()
    r = ref.float()
    denom = float(r.norm().item())
    return float((g - r).norm().item()) / denom if denom else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--rows", type=int, default=76800)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--splits", default="14,28,32,48,56,64")
    parser.add_argument("--rblock", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--summary-json", type=Path, default=None)
    args = parser.parse_args()

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    gen = torch.Generator(device="cpu").manual_seed(0)
    up = torch.randn((args.rows, args.dim), generator=gen, dtype=torch.bfloat16).to(device)
    z = torch.randn((args.rows, args.dim), generator=gen, dtype=torch.bfloat16).to(device)
    x = torch.randn((args.rows, args.dim), generator=gen, dtype=torch.bfloat16).to(device)
    mean = x.float().mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(x.float().var(dim=-1, unbiased=False, keepdim=True) + 1e-6)
    grad = up.float() * (z.float() * torch.sigmoid(z.float()))
    norm = (x.float() - mean) * rstd
    ref_dw = (grad * norm).sum(dim=0).to(torch.bfloat16)
    ref_db = grad.sum(dim=0).to(torch.bfloat16)

    split_list = [int(s.strip()) for s in args.splits.split(",") if s.strip()]
    max_splits = max(split_list)
    pw = torch.empty((max_splits, args.dim), dtype=torch.float32, device=device)
    pb = torch.empty((max_splits, args.dim), dtype=torch.float32, device=device)
    dw = torch.empty((args.dim,), dtype=torch.bfloat16, device=device)
    db = torch.empty((args.dim,), dtype=torch.bfloat16, device=device)

    results = []
    for s in split_list:
        s_pow2 = 1 << math.ceil(math.log2(max(s, 1)))
        for suite in ("raw", "materialized"):
            def run_once(suite_name=suite, sp=s, sp2=s_pow2):
                if suite_name == "raw":
                    _two_stage_raw_partial[(sp,)](
                        up, z, x, mean, rstd, pw, pb, args.rows,
                        DIM=args.dim, SPLITS=sp, RBLOCK=args.rblock,
                    )
                else:
                    _two_stage_materialized_partial[(sp,)](
                        grad, x, mean, rstd, pw, pb, args.rows,
                        DIM=args.dim, SPLITS=sp, RBLOCK=args.rblock,
                    )
                _two_stage_combine[(1,)](
                    pw, pb, dw, db, SPLITS=sp, SPLITS_POW2=sp2, DIM=args.dim,
                )

            run_once()
            torch.npu.synchronize()
            dw_err = rel_l2(dw, ref_dw)
            db_err = rel_l2(db, ref_db)
            us = bench_fn(run_once, args.warmup, args.repeat)
            rec = {
                "suite": suite,
                "splits": s,
                "rblock": args.rblock,
                "total_us": us,
                "dw_rel_l2": dw_err,
                "db_rel_l2": db_err,
                "valid": dw_err < 2e-3 and db_err < 2e-3,
            }
            results.append(rec)
            print(
                f"suite={suite:12s} splits={s:2d} rblock={args.rblock:2d} "
                f"total_us={us:7.2f} dw_rel_l2={dw_err:.5f} db_rel_l2={db_err:.5f} "
                f"valid={rec['valid']}",
                flush=True,
            )

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps(
                {
                    "rows": args.rows,
                    "dim": args.dim,
                    "torch": torch.__version__,
                    "torch_npu": torch_npu.__version__,
                    "results": results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0 if all(r["valid"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
