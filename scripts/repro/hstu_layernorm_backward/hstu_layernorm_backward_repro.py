"""Minimal HSTU LayerNorm backward reproducer for Ascend NPU Inductor (v2.10.0).

Extracts the exact backward pattern from MT HSTU (`model__1_backward_6.2`):
    proj_out (bf16[B*L, 4*H*D]) -> silu -> view(B, L, H, 4*D)
    -> transpose(1, 2).contiguous() -> chunk(4, dim=-1)[3] (u)
    -> out = layer_norm(attn_out) * u

Without materializing the shared `silu + transpose` producer, Inductor inlines
the transposed `addmm` view into `dweight` and `dbias` outer reductions,
preventing `(200, 2, 192)` loop merging into `76800`, splitting `dweight` and
`dbias` into two 4D kernels (`ba_1`, `ba_2`), and recomputing SiLU 4 times.

By default this script runs the unmodified native backend without any
`triton_config_npu_index` monkey-patch so real correctness and hardware counter
behavior (`Block Num`, `aiv_mte2_ratio`, `aiv_vec_ratio`) are preserved.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Callable, Sequence


def _preparse_runtime_args() -> None:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--device", default="npu")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dump-code", type=Path, default=None)
    args, _ = parser.parse_known_args()
    if args.device_id < 0:
        raise ValueError("--device-id must be non-negative")
    os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", str(args.device_id))
    if args.dump_code is not None:
        os.environ["TORCH_COMPILE_DEBUG"] = "1"
        os.environ["TORCH_COMPILE_DEBUG_DIR"] = str(args.dump_code.resolve())


_preparse_runtime_args()

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu
    from torch_npu.utils._dynamo import register_inductor_npu
except ImportError:
    torch_npu = None
    register_inductor_npu = None


class MinimalHSTULayerNorm(nn.Module):
    """Minimal subgraph matching MT HSTU LayerNorm + gated SiLU projection u."""

    def __init__(
        self,
        head_num: int,
        head_dim: int,
        split_num: int,
        eps: float,
        mode: str,
    ) -> None:
        super().__init__()
        self.head_num = head_num
        self.head_dim = head_dim
        self.split_num = split_num
        self.mode = mode
        self.layer_norm = nn.LayerNorm(
            head_dim,
            eps=eps,
            elementwise_affine=True,
            bias=True,
        )

    def forward(
        self,
        attn_out: torch.Tensor,
        proj_or_u: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, head_num, seq_len, head_dim = attn_out.shape
        if self.mode == "fused_silu_u":
            mlp_out = F.silu(proj_or_u)
            multi_head = mlp_out.view(
                batch_size,
                seq_len,
                head_num,
                self.split_num * head_dim,
            )
            multi_head = multi_head.transpose(1, 2).contiguous()
            u = multi_head.chunk(self.split_num, dim=-1)[-1]
        elif self.mode == "contiguous_u":
            u = proj_or_u
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")
        return self.layer_norm(attn_out) * u


def install_heavy_reuse_patch(heavy_ops: tuple[str, ...]) -> None:
    from torch._inductor import ir as inductor_ir

    original = inductor_ir.StorageBox.should_realize_on_reuse

    def should_realize_on_reuse(self, users: int, *args, **kwargs) -> bool:
        if users > 1 and isinstance(
            self.data, (inductor_ir.Pointwise, inductor_ir.Reduction)
        ):
            used_ops = self.data.inner_fn_opcount().used_ops
            if any(op in used_ops for op in heavy_ops):
                return True
        return original(self, users, *args, **kwargs)

    inductor_ir.StorageBox.should_realize_on_reuse = should_realize_on_reuse


def synchronize(device: torch.device) -> None:
    if device.type == "npu":
        torch.npu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def initialize_device(device_name: str) -> torch.device:
    if device_name == "npu":
        if torch_npu is None or register_inductor_npu is None:
            raise RuntimeError("--device npu requires torch_npu")
        register_inductor_npu()
        torch.npu.set_device(0)
    elif device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.cuda.set_device(0)
    return torch.device(f"{device_name}:0")


def audit_npu_perf_env() -> dict[str, object]:
    aggressive_autotune = False
    if torch_npu is not None:
        from torch_npu._inductor import config as npu_config

        aggressive_autotune = bool(getattr(npu_config, "aggresive_autotune", False))
    maps_path = Path("/proc/self/maps")
    mspti_loaded = False
    if maps_path.exists():
        mspti_loaded = "libmspti.so" in maps_path.read_text(
            encoding="utf-8", errors="replace"
        )
    return {
        "aggressive_autotune": aggressive_autotune,
        "mspti_loaded": mspti_loaded,
    }


def make_inputs(
    batch_size: int,
    seq_len: int,
    head_num: int,
    head_dim: int,
    split_num: int,
    mode: str,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    attn_out = torch.randn(
        (batch_size, head_num, seq_len, head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    ).to(device)
    if mode == "fused_silu_u":
        proj_or_u = torch.randn(
            (batch_size * seq_len, head_num * split_num * head_dim),
            generator=generator,
            dtype=torch.bfloat16,
        ).to(device)
    else:
        proj_or_u = torch.randn(
            (batch_size, head_num, seq_len, head_dim),
            generator=generator,
            dtype=torch.bfloat16,
        ).to(device)
    grad_out = torch.randn(
        (batch_size, head_num, seq_len, head_dim),
        generator=generator,
        dtype=torch.bfloat16,
    ).to(device)
    attn_out.requires_grad_(True)
    proj_or_u.requires_grad_(True)
    return attn_out, proj_or_u, grad_out


def make_step(
    model: nn.Module,
    attn_out: torch.Tensor,
    proj_or_u: torch.Tensor,
    grad_out: torch.Tensor,
) -> Callable[[], tuple[torch.Tensor, ...]]:
    params = tuple(model.parameters())

    def step() -> tuple[torch.Tensor, ...]:
        out = model(attn_out, proj_or_u)
        grads = torch.autograd.grad(
            out,
            (attn_out, proj_or_u, *params),
            grad_outputs=grad_out,
            create_graph=False,
            retain_graph=False,
        )
        return (out, *grads)

    return step


def summarize_accuracy(
    actual: Sequence[torch.Tensor],
    expected: Sequence[torch.Tensor],
    names: Sequence[str],
    relative_l2_tol: float,
    error_rms_ratio_tol: float,
) -> tuple[bool, list[dict[str, object]]]:
    all_ok = True
    records: list[dict[str, object]] = []
    for name, got, ref in zip(names, actual, expected, strict=True):
        got_f = got.detach().float()
        ref_f = ref.detach().float()
        finite = bool(torch.isfinite(got_f).all().item())
        diff = (got_f - ref_f).abs()
        max_abs = float(diff.max().item()) if diff.numel() else 0.0
        ref_rms = float(ref_f.square().mean().sqrt().item()) if ref_f.numel() else 0.0
        ref_norm = float(ref_f.norm().item())
        rel_l2 = float((got_f - ref_f).norm().item()) / ref_norm if ref_norm else 0.0
        err_rms_ratio = max_abs / ref_rms if ref_rms else max_abs
        ok = finite and rel_l2 <= relative_l2_tol and err_rms_ratio <= error_rms_ratio_tol
        all_ok = all_ok and ok
        records.append(
            {
                "name": name,
                "shape": list(got.shape),
                "dtype": str(got.dtype),
                "max_abs": max_abs,
                "relative_l2": rel_l2,
                "error_rms_ratio": err_rms_ratio,
                "pass": ok,
            }
        )
    return all_ok, records


def _parse_float(value: str | None) -> float | None:
    if value is None or value == "" or value == "N/A":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def summarize_npu_profile(profile_dir: Path, repeat: int) -> dict[str, object]:
    rows: list[dict[str, str]] = []
    for csv_path in profile_dir.rglob("kernel_details.csv"):
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No kernel_details.csv found under {profile_dir}")

    total_us = 0.0
    total_calls = 0
    grouped: dict[str, dict[str, object]] = {}
    for row in rows:
        dur = _parse_float(row.get("Duration(us)") or row.get("Task Duration(us)"))
        if dur is None:
            continue
        name = row.get("Name") or row.get("Type") or "<unknown>"
        total_us += dur
        total_calls += 1
        entry = grouped.setdefault(
            name,
            {
                "dur_us": 0.0,
                "count": 0,
                "blocks": set(),
                "mte2": [],
                "vec": [],
            },
        )
        entry["dur_us"] = float(entry["dur_us"]) + dur
        entry["count"] = int(entry["count"]) + 1
        block_val = (row.get("Block Num") or row.get("Block Dim") or "").strip()
        if block_val:
            entry["blocks"].add(block_val)
        mte2 = _parse_float(row.get("aiv_mte2_ratio"))
        vec = _parse_float(row.get("aiv_vec_ratio"))
        if mte2 is not None:
            entry["mte2"].append(mte2)
        if vec is not None:
            entry["vec"].append(vec)

    kernels = []
    for name, entry in sorted(
        grouped.items(),
        key=lambda item: float(item[1]["dur_us"]),
        reverse=True,
    ):
        mte2_vals = entry["mte2"]
        vec_vals = entry["vec"]
        kernels.append(
            {
                "name": name,
                "calls_per_step": int(entry["count"]) / repeat,
                "duration_us_per_step": float(entry["dur_us"]) / repeat,
                "block_num": sorted(entry["blocks"]),
                "aiv_mte2_ratio": (
                    sum(mte2_vals) / len(mte2_vals) if mte2_vals else None
                ),
                "aiv_vec_ratio": (
                    sum(vec_vals) / len(vec_vals) if vec_vals else None
                ),
            }
        )
    return {
        "duration_us_per_step": total_us / repeat,
        "calls_per_step": total_calls / repeat,
        "kernels": kernels,
    }


def profile_npu(
    step: Callable[[], tuple[torch.Tensor, ...]],
    device: torch.device,
    warmup: int,
    repeat: int,
    profile_dir: Path,
) -> dict[str, object]:
    profile_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(warmup):
        out = step()
        del out
    synchronize(device)

    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=repeat, repeat=1),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profile_dir)),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        ),
    ) as profiler:
        for _ in range(repeat):
            out = step()
            del out
            synchronize(device)
            profiler.step()
    return summarize_npu_profile(profile_dir, repeat)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("npu", "cuda", "cpu"), default="npu")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument(
        "--mode",
        choices=("fused_silu_u", "contiguous_u"),
        default="fused_silu_u",
        help="fused_silu_u reproduces the transposed addmm+silu inline; contiguous_u uses contiguous u",
    )
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--seq-len", type=int, default=192)
    parser.add_argument("--head-num", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--split-num", type=int, default=4, help="4 for self-attn, 2 for cross-attn")
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--relative-l2-tol", type=float, default=1e-2)
    parser.add_argument("--error-rms-ratio-tol", type=float, default=2.5e-1)
    parser.add_argument("--realize-heavy-reuse", action="store_true")
    parser.add_argument("--heavy-ops", default="exp,sigmoid")
    parser.add_argument("--coalesce-tiling-analysis", type=int, choices=(0, 1), default=None)
    parser.add_argument("--mix-order-reduction", type=int, choices=(0, 1), default=None)
    parser.add_argument("--profile-dir", type=Path, default=None)
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument("--dump-code", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = initialize_device(args.device)
    if args.coalesce_tiling_analysis is not None:
        torch._inductor.config.triton.coalesce_tiling_analysis = bool(
            args.coalesce_tiling_analysis
        )
    if args.mix_order_reduction is not None:
        torch._inductor.config.triton.mix_order_reduction = bool(
            args.mix_order_reduction
        )
    if args.realize_heavy_reuse:
        heavy_ops = tuple(op.strip() for op in args.heavy_ops.split(",") if op.strip())
        install_heavy_reuse_patch(heavy_ops)

    torch.manual_seed(args.seed)
    model = MinimalHSTULayerNorm(
        head_num=args.head_num,
        head_dim=args.head_dim,
        split_num=args.split_num,
        eps=args.eps,
        mode=args.mode,
    ).to(device=device, dtype=torch.bfloat16)
    attn_out, proj_or_u, grad_out = make_inputs(
        args.batch_size,
        args.seq_len,
        args.head_num,
        args.head_dim,
        args.split_num,
        args.mode,
        args.seed,
        device,
    )

    eager_step = make_step(model, attn_out, proj_or_u, grad_out)
    expected = eager_step()
    synchronize(device)
    expected_cpu = tuple(t.detach().cpu() for t in expected)
    del expected

    compiled = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)
    compiled_step = make_step(compiled, attn_out, proj_or_u, grad_out)
    t0 = time.perf_counter()
    actual = compiled_step()
    synchronize(device)
    compile_s = time.perf_counter() - t0
    actual_cpu = tuple(t.detach().cpu() for t in actual)
    del actual

    names = [
        "output",
        "grad_attn_out",
        "grad_proj_or_u",
        *(f"grad_{name}" for name, _ in model.named_parameters()),
    ]
    acc_ok, acc_records = summarize_accuracy(
        actual_cpu,
        expected_cpu,
        names,
        args.relative_l2_tol,
        args.error_rms_ratio_tol,
    )
    print(
        f"mode={args.mode} realize_heavy_reuse={args.realize_heavy_reuse} "
        f"compile_s={compile_s:.3f} correctness={'PASS' if acc_ok else 'FAIL'}",
        flush=True,
    )
    for rec in acc_records:
        print(
            f"  acc {rec['name']:24s} max_abs={rec['max_abs']:.6g} "
            f"rel_l2={rec['relative_l2']:.6g} pass={rec['pass']}",
            flush=True,
        )

    summary: dict[str, object] = {
        "environment": {
            "torch": torch.__version__,
            "torch_npu": getattr(torch_npu, "__version__", None),
            "device": str(device),
            "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "npu_perf_env": audit_npu_perf_env() if device.type == "npu" else {},
        },
        "args": {
            "mode": args.mode,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "head_num": args.head_num,
            "head_dim": args.head_dim,
            "split_num": args.split_num,
            "realize_heavy_reuse": args.realize_heavy_reuse,
            "coalesce_tiling_analysis": torch._inductor.config.triton.coalesce_tiling_analysis,
            "mix_order_reduction": torch._inductor.config.triton.mix_order_reduction,
        },
        "compile_and_first_step_s": compile_s,
        "correctness": {"pass": acc_ok, "tensors": acc_records},
        "profiles": {},
    }

    if not args.skip_profile and device.type == "npu":
        perf_env = audit_npu_perf_env()
        if not perf_env["aggressive_autotune"]:
            raise RuntimeError("NPU profiling requires INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1")
        if not perf_env["mspti_loaded"]:
            raise RuntimeError("NPU profiling requires libmspti.so in LD_PRELOAD")
        prof_root = (args.profile_dir or Path("profile_min_ln_bwd")).resolve()
        eager_prof = profile_npu(eager_step, device, args.warmup, args.repeat, prof_root / "eager")
        ind_prof = profile_npu(compiled_step, device, args.warmup, args.repeat, prof_root / "inductor")
        summary["profiles"] = {"eager": eager_prof, "inductor": ind_prof}
        print(
            f"eager_us={eager_prof['duration_us_per_step']:.2f} "
            f"inductor_us={ind_prof['duration_us_per_step']:.2f} "
            f"delta_us={ind_prof['duration_us_per_step'] - eager_prof['duration_us_per_step']:+.2f}",
            flush=True,
        )
        for k in ind_prof["kernels"]:
            mte2_s = "N/A" if k["aiv_mte2_ratio"] is None else f"{k['aiv_mte2_ratio']:.3f}"
            vec_s = "N/A" if k["aiv_vec_ratio"] is None else f"{k['aiv_vec_ratio']:.3f}"
            print(
                f"  ind_kernel dur={k['duration_us_per_step']:8.2f}us calls={k['calls_per_step']:4.1f} "
                f"blk={k['block_num']} mte2={mte2_s} vec={vec_s} name={k['name']}",
                flush=True,
            )

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0 if acc_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
