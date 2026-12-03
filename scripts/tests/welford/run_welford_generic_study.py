"""Measure original Welford cases with an isolated torch_npu compiler overlay.

Run inside the authorized container and conda environment. Raw outputs must be
outside the repository. The original case constructors and forwards are reused.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import traceback


CASES = {
    "groupnorm": "test_TC_GN_PERF_001_groupnorm_perf",
    "groupnorm_large": "test_TC_GN_PERF_002_groupnorm_large_reduction_perf",
    "instancenorm": "test_TC_IN_PERF_001_instancenorm_perf",
    "full_reduction": "test_TC_FULL_PERF_001_full_reduction_perf",
    "tail_block": "test_TC_TAIL_PERF_001_tail_block_perf",
}
COMPONENTS = (
    "_inductor", "_compat", "dynamo", "utils/_dynamo.py", "utils/_triton.py",
    "utils/_graph_tree.py", "utils/_inductor.py", "utils/_dynamo_device.py", "npu/_graph_tree_state.py",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def overlay(source, output):
    installed = Path(sysconfig.get_paths()["purelib"]) / "torch_npu"
    target = output / "overlay" / "torch_npu"
    shutil.copytree(
        installed, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        copy_function=lambda src, dst: os.symlink(os.path.abspath(src), dst),
    )
    hashes = {}
    for component in COMPONENTS:
        src, dst = source / "torch_npu" / component, target / component
        if not src.exists():
            continue
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            paths = src.rglob("*.py")
        else:
            shutil.copyfile(src, dst)
            paths = [src]
        for path in paths:
            hashes[str(path.relative_to(source))] = digest(path)
    save(output / "source.json", {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
        "diff": subprocess.check_output(["git", "diff", "--stat"], cwd=source, text=True),
        "files": hashes,
    })
    sys.path.insert(0, str(target.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tree", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, default=Path(__file__).with_name("test_welford_norm_ori.py"))
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--device", type=int, required=True)
    args = parser.parse_args()
    source, output, test_file = (p.resolve() for p in (args.source_tree, args.output_dir, args.test_file))
    if not Path("/.dockerenv").exists() or os.environ.get("CONDA_DEFAULT_ENV") != "pta_213_case":
        parser.error("Run inside the authorized Docker with pta_213_case activated")
    repo = Path(__file__).resolve().parents[3]
    if output == repo or repo in output.parents or args.rounds < 1:
        parser.error("Use a fresh output directory outside the repository and positive rounds")
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(output)
    os.environ.update({
        "ASCEND_RT_VISIBLE_DEVICES": str(args.device), "TORCHINDUCTOR_ENABLE_WELFORD": "1",
        "TORCHINDUCTOR_ENABLE_LAYERNORM_V4": "0", "TORCHINDUCTOR_NPU_BACKEND": "default",
        "TORCHINDUCTOR_SPLIT_REDUCTIONS": "1", "TORCH_COMPILE_DEBUG": "1",
        "TORCH_COMPILE_DEBUG_DIR": str(output), "TORCHINDUCTOR_CACHE_DIR": str(output / "inductor_cache"),
        "TRITON_CACHE_DIR": str(output / "triton_cache"),
    })
    overlay(source, output)
    import torch
    import torch_npu
    import triton

    torch.set_num_threads(8)
    torch.npu.set_device(0)
    spec = importlib.util.spec_from_file_location("original_cases", test_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = {
        "torch": torch.__version__, "torch_npu": torch_npu.__version__, "triton": triton.__version__,
        "test_sha256": digest(test_file), "device": args.device, "rounds": args.rounds,
        "torch_npu_path": torch_npu.__file__, "results": [],
    }
    profile = torch_npu.profiler

    def measure(fn, values, directory):
        for _ in range(3):
            fn(*values)
        torch.npu.synchronize()
        with profile.profile(
            activities=[profile.ProfilerActivity.NPU],
            on_trace_ready=profile.tensorboard_trace_handler(str(directory)),
            experimental_config=profile._ExperimentalConfig(
                aic_metrics=profile.AiCMetrics.PipeUtilization,
                profiler_level=profile.ProfilerLevel.Level1, l2_cache=False, data_simplification=False,
            ),
        ):
            for _ in range(10):
                fn(*values)
            torch.npu.synchronize()
        stats = list(directory.rglob("op_statistic.csv"))
        if len(stats) != 1:
            raise RuntimeError(f"Expected one op_statistic.csv: {directory}")
        with stats[0].open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if not rows or any(int(row["Count"]) <= 0 or int(row["Count"]) % 10 for row in rows):
            raise RuntimeError(f"Incomplete sampling: {rows}")
        totals = [float(row["Total Time(us)"]) for row in rows]
        if any(not math.isfinite(value) or value <= 0 for value in totals):
            raise RuntimeError(f"Invalid device duration: {rows}")
        if any(int(row["Device_id"]) != args.device for row in rows):
            raise RuntimeError("Profiler physical device does not match selected device")
        details = list(directory.rglob("kernel_details.csv"))
        if len(details) != 1:
            raise RuntimeError("Expected one kernel details file")
        with details[0].open(encoding="utf-8-sig") as stream:
            kernels = list(csv.DictReader(stream))
        if (len(kernels) != sum(int(row["Count"]) for row in rows)
                or abs(sum(float(row["Duration(us)"]) for row in kernels) - sum(totals)) > 0.05):
            raise RuntimeError("Kernel details and operator statistics disagree")
        return {"us": sum(totals) / 10, "ops": rows}

    def compare_values(actual, expected, atol=1e-5, rtol=1e-4):
        pairs = zip(actual, expected, strict=True) if isinstance(actual, (tuple, list)) else [(actual, expected)]
        details = []
        for value, ref in pairs:
            value, ref = value.detach().cpu(), ref.detach().cpu()
            details.append({
                "mismatched": int((~torch.isclose(value, ref, atol=atol, rtol=rtol)).sum()),
                "nonfinite": int((~torch.isfinite(value)).sum()), "max_abs": float((value - ref).abs().max()),
                "atol": atol, "rtol": rtol,
            })
        return {"passed": all(x["mismatched"] == x["nonfinite"] == 0 for x in details), "outputs": details}

    def compare(tag, forward, values, dtype, shape, rnumel=None):
        row = {"case": tag, "shape": shape, "rnumel": rnumel or shape[-1], "rounds": []}
        report["results"].append(row)
        torch._dynamo.reset()
        compiled = torch.compile(forward, backend="inductor", fullgraph=True)
        compiled(*values)
        torch.npu.synchronize()
        for index in range(args.rounds):
            timings = {}
            order = [("eager", forward), ("inductor", compiled)]
            for name, fn in order if index % 2 == 0 else reversed(order):
                timings[name] = measure(fn, values, output / f"{tag}-{index}-{name}")
            timings["ratio_pct"] = timings["eager"]["us"] / timings["inductor"]["us"] * 100
            row["rounds"].append(timings)
            save(output / "report.json", report)
            print(tag, index, {k: v["us"] for k, v in timings.items() if isinstance(v, dict)}, flush=True)
        actual, expected = compiled(*values), forward(*values)
        torch.npu.synchronize()
        row["accuracy"] = compare_values(actual, expected, **({"atol": 5e-3, "rtol": 1e-3}
                                                             if tag == "tail_block" else {}))
        if tag == "tail_block":
            x, weight, bias = [x.detach().cpu() for x in values]
            rows = x.reshape(-1, x.shape[-1])
            reference = torch.empty_like(rows)
            for start in range(0, len(rows), 128):
                chunk = rows[start:start + 128].double()
                centered = chunk - chunk.mean(-1, keepdim=True)
                variance = centered.square().mean(-1, keepdim=True)
                reference[start:start + 128] = centered * torch.rsqrt(variance + module.EPSILON) * weight + bias
            row["fp64"] = {
                name: compare_values(value.reshape_as(reference), reference, atol=5e-3, rtol=1e-3)
                for name, value in (("inductor", actual), ("eager", expected))
            }
        print(tag, "accuracy", row["accuracy"], flush=True)
        save(output / "report.json", report)

    module.run_perf_compare = compare
    for case in args.cases:
        torch.manual_seed(0)
        try:
            getattr(module, CASES[case])()
        except Exception:
            report.setdefault("errors", {})[case] = traceback.format_exc()
            traceback.print_exc()
            save(output / "report.json", report)
    report["completed"] = True
    save(output / "report.json", report)
    if report.get("errors"):
        raise SystemExit(2)
    if any(not row["accuracy"]["passed"] or any(not x["passed"] for x in row.get("fp64", {}).values())
           for row in report["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
