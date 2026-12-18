"""Single-block HSTU Eager-vs-Inductor reproducer (rectified from MT trace).

Reconstructs one self-attention (`model_1`, Q=KV=192) or cross-attention
(`model_0`, Q=192, KV=300) HSTU block in BF16 with `torch.autograd.grad`.

Key rectifications over the initial draft script:
1. Runs unmodified native `torch_npu` autotuning by default (no hidden
   `triton_config_npu_index` monkey-patch), exposing real correctness and
   hardware behavior (`Block Num`, `aiv_mte2_ratio`, `aiv_vec_ratio`).
2. Keeps default Inductor settings unless `--match-trace-config` is passed.
3. Integrates optional `--realize-heavy-reuse` A/B to decouple the transposed
   `addmm -> silu -> permute -> split` producer without external wrapper files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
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
    if args.device == "npu":
        os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", str(args.device_id))
    if args.dump_code is not None:
        os.environ["TORCH_COMPILE_DEBUG"] = "1"
        os.environ["TORCH_COMPILE_DEBUG_DIR"] = str(args.dump_code.resolve())


_preparse_runtime_args()

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class BlockConfig:
    kind: str
    batch_size: int
    query_len: int
    kv_len: int
    dim: int
    head_num: int
    head_dim: int
    eps: float


class HSTUBlock(nn.Module):
    def __init__(self, config: BlockConfig) -> None:
        super().__init__()
        if config.dim != config.head_num * config.head_dim:
            raise ValueError("dim must equal head_num * head_dim")
        self.config = config
        self.kind = config.kind
        self.rcp_scale = 1.0 / math.sqrt(config.head_dim)
        split_num = 4 if config.kind == "self" else 2

        self.q_proj = nn.Linear(
            config.dim,
            config.head_num * split_num * config.head_dim,
            bias=True,
        )
        if config.kind == "cross":
            self.kv_proj = nn.Linear(
                config.dim,
                config.head_num * 2 * config.head_dim,
                bias=True,
            )
        self.layer_norm = nn.LayerNorm(
            config.head_dim,
            eps=config.eps,
            elementwise_affine=True,
            bias=True,
        )
        self.out_proj = nn.Linear(config.head_dim, config.head_dim, bias=True)

    def _project(
        self,
        linear: nn.Module,
        inputs: torch.Tensor,
        split_num: int,
    ) -> tuple[torch.Tensor, ...]:
        batch_size, seq_len, _ = inputs.shape
        output = F.silu(linear(inputs))
        output = output.view(
            batch_size,
            seq_len,
            self.config.head_num,
            split_num * self.config.head_dim,
        )
        output = output.transpose(1, 2).contiguous()
        return output.chunk(split_num, dim=-1)

    def forward(
        self,
        inputs: torch.Tensor,
        kv_inputs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, query_len, _ = inputs.shape
        if self.kind == "self":
            query, key, value, update = self._project(self.q_proj, inputs, 4)
        else:
            if kv_inputs is None:
                raise ValueError("cross-attention requires kv_inputs")
            query, update = self._project(self.q_proj, inputs, 2)
            key, value = self._project(self.kv_proj, kv_inputs, 2)

        scores = torch.matmul(query, key.transpose(-2, -1))
        scores = F.silu(scores) * self.rcp_scale
        attn = torch.matmul(scores, value)
        attn = self.layer_norm(attn) * update
        out = self.out_proj(attn)
        out = out.transpose(1, 2).contiguous().view(batch_size, query_len, self.config.dim)
        return out + inputs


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


def initialize_device(device_name: str, device_id: int) -> tuple[torch.device, object | None]:
    if device_name == "npu":
        import torch_npu
        from torch_npu.utils._dynamo import register_inductor_npu

        register_inductor_npu()
        torch.npu.set_device(0)
        return torch.device("npu:0"), torch_npu
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.cuda.set_device(device_id)
        return torch.device(f"cuda:{device_id}"), None
    return torch.device("cpu"), None


def audit_npu_perf_env(torch_npu_mod: object) -> dict[str, object]:
    from torch_npu._inductor import config as npu_config

    aggressive = bool(getattr(npu_config, "aggresive_autotune", False))
    maps_path = Path("/proc/self/maps")
    mspti = False
    if maps_path.exists():
        mspti = "libmspti.so" in maps_path.read_text(encoding="utf-8", errors="replace")
    return {
        "torch_npu": getattr(torch_npu_mod, "__version__", None),
        "aggressive_autotune": aggressive,
        "mspti_loaded": mspti,
    }


def make_inputs(
    config: BlockConfig,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    inputs = torch.randn(
        (config.batch_size, config.query_len, config.dim),
        generator=gen,
        dtype=torch.bfloat16,
    ).to(device).requires_grad_(True)
    kv_inputs = None
    if config.kind == "cross":
        kv_inputs = torch.randn(
            (config.batch_size, config.kv_len, config.dim),
            generator=gen,
            dtype=torch.bfloat16,
        ).to(device).requires_grad_(True)
    grad_out = torch.randn(
        (config.batch_size, config.query_len, config.dim),
        generator=gen,
        dtype=torch.bfloat16,
    ).to(device)
    return inputs, kv_inputs, grad_out


def make_step(
    model: HSTUBlock,
    inputs: torch.Tensor,
    kv_inputs: torch.Tensor | None,
    grad_out: torch.Tensor,
) -> Callable[[], tuple[torch.Tensor, ...]]:
    params = tuple(model.parameters())
    diff_inputs = (inputs,) if kv_inputs is None else (inputs, kv_inputs)

    def step() -> tuple[torch.Tensor, ...]:
        out = model(inputs, kv_inputs)
        grads = torch.autograd.grad(
            out,
            (*diff_inputs, *params),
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
                "max_abs": max_abs,
                "relative_l2": rel_l2,
                "error_rms_ratio": err_rms_ratio,
                "pass": ok,
            }
        )
    return all_ok, records


def _parse_float(val: str | None) -> float | None:
    if val is None or val == "" or val == "N/A":
        return None
    try:
        return float(val)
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
            {"dur_us": 0.0, "count": 0, "blocks": set(), "mte2": [], "vec": []},
        )
        entry["dur_us"] = float(entry["dur_us"]) + dur
        entry["count"] = int(entry["count"]) + 1
        blk = (row.get("Block Num") or row.get("Block Dim") or "").strip()
        if blk:
            entry["blocks"].add(blk)
        mte2 = _parse_float(row.get("aiv_mte2_ratio"))
        vec = _parse_float(row.get("aiv_vec_ratio"))
        if mte2 is not None:
            entry["mte2"].append(mte2)
        if vec is not None:
            entry["vec"].append(vec)

    top_kernels = []
    ba_us = 0.0
    ba_calls = 0
    for name, entry in sorted(
        grouped.items(),
        key=lambda item: float(item[1]["dur_us"]),
        reverse=True,
    ):
        is_ba = name.startswith("triton_red_") and (
            re.search(r"native_layer_norm_(?:ba?|backward)_\d+$", name) is not None
        )
        if is_ba:
            ba_us += float(entry["dur_us"])
            ba_calls += int(entry["count"])
        mte2_vals = entry["mte2"]
        vec_vals = entry["vec"]
        top_kernels.append(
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
        "layer_norm_param_grad_us_per_step": ba_us / repeat,
        "layer_norm_param_grad_calls_per_step": ba_calls / repeat,
        "top_kernels": top_kernels[:15],
    }


def profile_npu(
    torch_npu_mod: object,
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

    with torch_npu_mod.profiler.profile(
        activities=[
            torch_npu_mod.profiler.ProfilerActivity.CPU,
            torch_npu_mod.profiler.ProfilerActivity.NPU,
        ],
        schedule=torch_npu_mod.profiler.schedule(wait=0, warmup=0, active=repeat, repeat=1),
        on_trace_ready=torch_npu_mod.profiler.tensorboard_trace_handler(str(profile_dir)),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        experimental_config=torch_npu_mod.profiler._ExperimentalConfig(
            profiler_level=torch_npu_mod.profiler.ProfilerLevel.Level1,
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
    parser.add_argument("--kind", choices=("self", "cross"), default="self")
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--query-len", type=int, default=192)
    parser.add_argument("--kv-len", type=int, default=300)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--head-num", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--relative-l2-tol", type=float, default=1e-2)
    parser.add_argument("--error-rms-ratio-tol", type=float, default=5e-2)
    parser.add_argument("--match-trace-config", action="store_true")
    parser.add_argument("--realize-heavy-reuse", action="store_true")
    parser.add_argument("--heavy-ops", default="exp,sigmoid")
    parser.add_argument("--profile-dir", type=Path, default=None)
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument("--dump-code", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device, torch_npu_mod = initialize_device(args.device, args.device_id)
    if args.match_trace_config:
        torch._inductor.config.allow_buffer_reuse = False
        torch._inductor.config.triton.coalesce_tiling_analysis = False
        torch._inductor.config.triton.mix_order_reduction = False
    if args.realize_heavy_reuse:
        heavy_ops = tuple(op.strip() for op in args.heavy_ops.split(",") if op.strip())
        install_heavy_reuse_patch(heavy_ops)

    config = BlockConfig(
        kind=args.kind,
        batch_size=args.batch_size,
        query_len=args.query_len,
        kv_len=args.query_len if args.kind == "self" else args.kv_len,
        dim=args.dim,
        head_num=args.head_num,
        head_dim=args.head_dim,
        eps=args.eps,
    )
    torch.manual_seed(args.seed)
    model = HSTUBlock(config).to(device=device, dtype=torch.bfloat16)
    inputs, kv_inputs, grad_out = make_inputs(config, args.seed, device)

    eager_step = make_step(model, inputs, kv_inputs, grad_out)
    expected = eager_step()
    synchronize(device)
    expected_cpu = tuple(t.detach().cpu() for t in expected)
    del expected

    compiled = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)
    compiled_step = make_step(compiled, inputs, kv_inputs, grad_out)
    t0 = time.perf_counter()
    actual = compiled_step()
    synchronize(device)
    compile_s = time.perf_counter() - t0
    actual_cpu = tuple(t.detach().cpu() for t in actual)
    del actual

    names = [
        "output",
        "grad_input",
        *(("grad_kv_inputs",) if config.kind == "cross" else ()),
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
        f"kind={config.kind} realize_heavy_reuse={args.realize_heavy_reuse} "
        f"compile_s={compile_s:.3f} correctness={'PASS' if acc_ok else 'FAIL'}",
        flush=True,
    )
    for rec in acc_records:
        if not rec["pass"] or "layer_norm" in str(rec["name"]):
            print(
                f"  acc {rec['name']:24s} max_abs={rec['max_abs']:.6g} "
                f"rel_l2={rec['relative_l2']:.6g} pass={rec['pass']}",
                flush=True,
            )

    summary: dict[str, object] = {
        "environment": {
            "torch": torch.__version__,
            "device": str(device),
            "npu_perf_env": audit_npu_perf_env(torch_npu_mod) if torch_npu_mod else {},
        },
        "config": asdict(config),
        "realize_heavy_reuse": args.realize_heavy_reuse,
        "match_trace_config": args.match_trace_config,
        "compile_and_first_step_s": compile_s,
        "correctness": {"pass": acc_ok, "tensors": acc_records},
        "profiles": {},
    }

    if not args.skip_profile and torch_npu_mod is not None:
        perf_env = audit_npu_perf_env(torch_npu_mod)
        if not perf_env["aggressive_autotune"]:
            raise RuntimeError("NPU profiling requires INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1")
        if not perf_env["mspti_loaded"]:
            raise RuntimeError("NPU profiling requires libmspti.so in LD_PRELOAD")
        prof_root = (args.profile_dir or Path(f"profile_hstu_{config.kind}")).resolve()
        eager_prof = profile_npu(torch_npu_mod, eager_step, device, args.warmup, args.repeat, prof_root / "eager")
        ind_prof = profile_npu(torch_npu_mod, compiled_step, device, args.warmup, args.repeat, prof_root / "inductor")
        summary["profiles"] = {"eager": eager_prof, "inductor": ind_prof}
        print(
            f"eager_ms={eager_prof['duration_us_per_step']/1000:.3f} "
            f"inductor_ms={ind_prof['duration_us_per_step']/1000:.3f} "
            f"delta_ms={(ind_prof['duration_us_per_step']-eager_prof['duration_us_per_step'])/1000:+.3f}",
            flush=True,
        )
        for k in ind_prof["top_kernels"][:8]:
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
