"""Reproduce MT non-LayerNorm cast and sparse-indexing hotspots.

The cast case converts a BF16 tensor with 279,936 elements to FP32. MT issues
17 such casts per step. The sparse case combines unique(sorted=True) with
embedding-style index_add_ on int32 indices.

Defaults use a reduced sparse workload. Pass --sparse-rows 15808200
--sparse-vocab 193359 to match the MT index length and vocabulary. At that
size, FP32 updates alone require about 1 GiB of device memory.

To collect NPU profiles from the repository root, run the archived wrapper with this script:
    ./scripts/repro/hstu_layernorm_backward/run_npu_perf.sh \
      scripts/repro/mt_non_layernorm_hotspots_repro.py --case all

For a small CPU functional check, use reduced sparse dimensions:
    python mt_non_layernorm_hotspots_repro.py --device cpu --case all \
      --sparse-rows 4096 --sparse-vocab 1024 --warmup 1 --repeat 2

The sparse case preserves unique(sorted=True, return_inverse=True) and
index_add_ semantics. On A5 both appear as native operators in the MT
trace, so the Inductor comparison measures the surrounding graph and may
include graph breaks. CPU measurements report wall time, not device time.

This synthetic sparse workload matches the MT index and vocabulary sizes but
does not model its 263 jagged segments or per-step unique output length.
Use the original MT trace analysis when interpreting sparse-path results.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def configure_torch_environment() -> None:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--device", choices=("npu", "cpu"), default="npu")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--dump-code", type=Path, default=None)
    args, _ = parser.parse_known_args()
    if args.device_id < 0:
        raise ValueError("--device-id must be non-negative")
    os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "default")
    if args.device == "npu":
        os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", str(args.device_id))
    if args.dump_code is not None:
        os.environ["TORCH_COMPILE_DEBUG"] = "1"
        os.environ["TORCH_COMPILE_DEBUG_DIR"] = str(args.dump_code.resolve())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("npu", "cpu"), default="npu")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--case", choices=("all", "cast", "sparse"), default="all")
    parser.add_argument("--cast-copies", type=int, default=17)
    parser.add_argument("--sparse-rows", type=int, default=262_144)
    parser.add_argument("--sparse-vocab", type=int, default=32_768)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--profile-dir", type=Path, default=None)
    parser.add_argument("--dump-code", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    args = parser.parse_args()

    if args.device_id < 0:
        parser.error("--device-id must be non-negative")
    if args.cast_copies <= 0:
        parser.error("--cast-copies must be positive")
    if args.sparse_rows <= 0 or args.sparse_vocab <= 0 or args.embedding_dim <= 0:
        parser.error("sparse dimensions must be positive")
    if args.repeat <= 0 or args.warmup < 0:
        parser.error("--repeat must be positive and --warmup non-negative")
    if args.profile_dir is None:
        run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.profile_dir = Path("profile_mt_non_layernorm_hotspots") / run_stamp
    return args


def synchronize(torch, device) -> None:
    if device.type == "npu":
        torch.npu.synchronize()


def initialize_device(torch, device_name: str, device_id: int):
    if device_name == "npu":
        import torch_npu
        from torch_npu.utils._dynamo import register_inductor_npu

        register_inductor_npu()
        torch.npu.set_device(0)
        return torch.device("npu:0"), torch_npu
    return torch.device("cpu"), None


def cast_bf16_to_fp32(torch, value):
    return value.to(torch.float32)


def sparse_unique_index_add(torch, ids, updates):
    unique_ids, inverse = torch.unique(ids, sorted=True, return_inverse=True)
    output = torch.zeros(
        (unique_ids.shape[0], updates.shape[1]),
        device=updates.device,
        dtype=updates.dtype,
    )
    output.index_add_(0, inverse.to(torch.int32), updates)
    return unique_ids, output


def make_generator(torch, seed: int):
    return torch.Generator(device="cpu").manual_seed(seed)


def make_cast_inputs(torch, device, seed: int, copies: int):
    generator = make_generator(torch, seed)
    value = torch.randn(279_936, generator=generator, dtype=torch.float32)
    value = value.to(torch.bfloat16).to(device)
    return tuple(value.clone() for _ in range(copies))


def make_sparse_inputs(torch, device, args: argparse.Namespace):
    generator = make_generator(torch, args.seed + 1)
    ids = torch.randint(
        args.sparse_vocab,
        (args.sparse_rows,),
        generator=generator,
        dtype=torch.int64,
    ).to(device)
    updates = torch.randn(
        (args.sparse_rows, args.embedding_dim),
        generator=generator,
        dtype=torch.float32,
    ).to(device)
    return ids, updates


def compare_outputs(torch, actual, expected, label: str) -> None:
    if len(actual) != len(expected):
        raise RuntimeError(f"{label}: output count differs")
    for index, (got, ref) in enumerate(zip(actual, expected, strict=True)):
        if got.shape != ref.shape or got.dtype != ref.dtype:
            raise RuntimeError(
                f"{label}[{index}]: got {tuple(got.shape)} {got.dtype}, "
                f"expected {tuple(ref.shape)} {ref.dtype}"
            )
        if not bool(torch.isfinite(got.float()).all().item()):
            raise RuntimeError(f"{label}[{index}]: output contains non-finite values")
        torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)


def summarize_npu_profile(profile_dir: Path, repeat: int) -> dict[str, object]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for csv_path in profile_dir.rglob("kernel_details.csv"):
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                duration = row.get("Duration(us)") or row.get("Task Duration(us)")
                if not duration:
                    continue
                name = row.get("Name") or row.get("Type") or "<unknown>"
                grouped[name].append(float(duration))
    if not grouped:
        raise RuntimeError(f"No kernel_details.csv data found under {profile_dir}")

    kernels = sorted(
        (
            {
                "name": name,
                "calls_per_step": len(durations) / repeat,
                "duration_us_per_step": sum(durations) / repeat,
            }
            for name, durations in grouped.items()
        ),
        key=lambda item: item["duration_us_per_step"],
        reverse=True,
    )
    return {
        "metric": "device_us_per_step",
        "duration_us_per_step": sum(sum(values) for values in grouped.values()) / repeat,
        "top_kernels": kernels[:10],
    }


def profile_npu(torch, torch_npu, function, inputs, warmup: int, repeat: int, path: Path):
    path.mkdir(parents=True, exist_ok=True)
    for _ in range(warmup):
        result = function(*inputs)
        del result
    torch.npu.synchronize()

    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=repeat, repeat=1),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(path)),
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        ),
    ) as profiler:
        for _ in range(repeat):
            result = function(*inputs)
            torch.npu.synchronize()
            del result
            profiler.step()
    return summarize_npu_profile(path, repeat)


def time_cpu(function, inputs, warmup: int, repeat: int):
    for _ in range(warmup):
        result = function(*inputs)
        del result
    start = time.perf_counter()
    for _ in range(repeat):
        result = function(*inputs)
        del result
    elapsed = (time.perf_counter() - start) * 1e6 / repeat
    return {"metric": "wall_us_per_step", "duration_us_per_step": elapsed}


def measure(torch, torch_npu, function, inputs, device, args, path):
    if device.type == "npu":
        return profile_npu(
            torch, torch_npu, function, inputs, args.warmup, args.repeat, path
        )
    return time_cpu(function, inputs, args.warmup, args.repeat)


def run_case(
    torch,
    torch_npu,
    device,
    args,
    name,
    function,
    inputs,
    fullgraph,
    repeat_each_input: bool = False,
):
    if repeat_each_input:
        expected = tuple(function(value) for value in inputs)
    else:
        expected = function(*inputs)
    synchronize(torch, device)
    compiled = torch.compile(
        function,
        backend="inductor",
        fullgraph=fullgraph,
        dynamic=False,
    )
    compile_start = time.perf_counter()
    if repeat_each_input:
        actual = tuple(compiled(value) for value in inputs)
    else:
        actual = compiled(*inputs)
    synchronize(torch, device)
    compile_and_first_step_s = time.perf_counter() - compile_start
    compare_outputs(torch, actual, expected, name)
    del actual, expected

    if repeat_each_input:
        def eager_runner():
            return tuple(function(value) for value in inputs)

        def compiled_runner():
            return tuple(compiled(value) for value in inputs)

        run_inputs = ()
    else:
        eager_runner = function
        compiled_runner = compiled
        run_inputs = inputs

    profiles = {}
    for backend, step in (("eager", eager_runner), ("inductor", compiled_runner)):
        profiles[backend] = measure(
            torch,
            torch_npu,
            step,
            run_inputs,
            device,
            args,
            args.profile_dir / name / backend,
        )

    return {
        "compile_and_first_step_s": compile_and_first_step_s,
        "profiles": profiles,
    }


def main() -> int:
    configure_torch_environment()
    args = parse_args()

    import torch

    device, torch_npu = initialize_device(torch, args.device, args.device_id)
    torch.manual_seed(args.seed)
    torch_npu_version = (
        getattr(torch_npu, "__version__", None) if torch_npu is not None else None
    )
    device_name = torch.npu.get_device_name(0) if device.type == "npu" else None
    print(
        f"torch={torch.__version__} torch_npu={torch_npu_version} "
        f"device={device} device_name={device_name} "
        f"visible_devices={os.environ.get('ASCEND_RT_VISIBLE_DEVICES')} seed={args.seed} "
        f"warmup={args.warmup} repeat={args.repeat}",
        flush=True,
    )

    results = {}
    if args.case in ("all", "cast"):
        cast_inputs = make_cast_inputs(torch, device, args.seed, args.cast_copies)

        def cast_function(value):
            return cast_bf16_to_fp32(torch, value)

        results["cast"] = run_case(
            torch,
            torch_npu,
            device,
            args,
            f"cast_bf16_fp32_279936_x{args.cast_copies}",
            cast_function,
            cast_inputs,
            fullgraph=True,
            repeat_each_input=True,
        )

    if args.case in ("all", "sparse"):
        sparse_inputs = make_sparse_inputs(torch, device, args)

        def sparse_function(ids, updates):
            return sparse_unique_index_add(torch, ids, updates)

        results["sparse"] = run_case(
            torch,
            torch_npu,
            device,
            args,
            "sparse_unique_index_add",
            sparse_function,
            sparse_inputs,
            fullgraph=False,
        )

    for name, result in results.items():
        print(f"{name}: compile_and_first_step_s={result['compile_and_first_step_s']:.3f}")
        for backend, profile in result["profiles"].items():
            unit = "device_us_per_step" if device.type == "npu" else "wall_us_per_step"
            print(f"  {backend}: {unit}={profile['duration_us_per_step']:.2f}")
            for kernel in profile.get("top_kernels", [])[:5]:
                print(
                    f"    {kernel['name']}: {kernel['duration_us_per_step']:.2f} us/step "
                    f"({kernel['calls_per_step']:.1f} calls/step)"
                )

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps(
                {
                    "environment": {"torch": torch.__version__, "device": str(device)},
                    "torch_npu": torch_npu_version,
                    "device_name": device_name,
                    "ascend_rt_visible_devices": os.environ.get(
                        "ASCEND_RT_VISIBLE_DEVICES"
                    ),
                    "args": vars(args) | {"profile_dir": str(args.profile_dir)},
                    "results": results,
                },
                indent=2,
                ensure_ascii=False,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
