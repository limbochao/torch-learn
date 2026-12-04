"""Compare candidate policies on identical generated Welford wrappers.

Each worker uses fresh Inductor/Triton caches and the installed compiler overlay.
Generated DSL is copied verbatim; only the legacy candidate-generation function
is selected from a Git revision. This measures backend compilation and tuning,
excluding Dynamo/AOT graph tracing and Python/NPU startup.
"""

import argparse
import ast
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch


CASES = ("groupnorm", "groupnorm_large", "instancenorm", "full_reduction", "tail_block")
HEURISTICS = "torch_npu/_inductor/runtime/triton_heuristics.py"


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def worker(args):
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update({
        "ASCEND_RT_VISIBLE_DEVICES": str(args.device),
        "TORCHINDUCTOR_CACHE_DIR": str(output / "inductor_cache"),
        "TRITON_CACHE_DIR": str(output / "triton_cache"),
        "TORCHINDUCTOR_ENABLE_WELFORD": "1",
        "TORCHINDUCTOR_ENABLE_LAYERNORM_V4": "0",
        "TORCHINDUCTOR_NPU_BACKEND": "default",
    })
    sys.path.insert(0, str(args.overlay.resolve()))
    import torch
    import torch_npu
    import triton
    from torch._inductor.async_compile import AsyncCompile
    from torch_npu._inductor import config as npu_config
    from torch_npu._inductor.runtime import triton_heuristics as heuristics

    if not args.count_only and not args.compile_only:
        torch.npu.set_device(0)
    revision = subprocess.check_output(
        ["git", "rev-parse", args.policy_revision], cwd=args.source_tree, text=True,
    ).strip()
    source = subprocess.check_output(
        ["git", "show", f"{revision}:{HEURISTICS}"], cwd=args.source_tree, text=True,
    )
    name = "_triton_config_npu_index_legacy"
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[function], type_ignores=[]), f"{revision}:{HEURISTICS}", "exec"),
         heuristics.__dict__)

    tuners = []
    dsl_hashes = []
    recorded_vector_cores = []

    def capture_kernel(_compiler, kernel_name, kernel_source, **_kwargs):
        # Preserve the exact generated DSL, including constexpr declarations.
        path = output / f"kernel_{len(tuners)}.py"
        path.write_text(kernel_source)
        if args.count_only or args.compile_only:
            devices = [node for node in ast.walk(ast.parse(kernel_source))
                       if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                       and node.func.id == "DeviceProperties"]
            if len(devices) != 1:
                raise RuntimeError("Expected one recorded DeviceProperties in kernel DSL")
            properties = {kw.arg: ast.literal_eval(kw.value) for kw in devices[0].keywords}
            if properties["type"] != "npu" or properties["multi_processor_count"] <= 0:
                raise RuntimeError("Expected NPU vector-core count in recorded DeviceProperties")
            # NPUDeviceProperties.create records props.vector_core_num in this
            # field. Reuse it to avoid initializing a device just for tiling.
            cores = properties["multi_processor_count"]
            npu_config.__dict__["num_vector_core"] = cores
            recorded_vector_cores.append(cores)
        module = load_module(path, f"audit_kernel_{len(tuners)}")
        tuner = getattr(module, kernel_name)
        tuners.append(tuner)
        dsl_hashes.append(hashlib.sha256(kernel_source.encode()).hexdigest())
        return tuner

    with patch.object(AsyncCompile, "triton", capture_kernel), patch.object(AsyncCompile, "wait"):
        module = load_module(args.wrapper.resolve(), "audit_wrapper")
    report = {
        "policy_revision": revision, "wrapper_sha256": hashlib.sha256(args.wrapper.read_bytes()).hexdigest(),
        "device": args.device, "precompile_threads": npu_config.precompile_thread_num,
        "torch": torch.__version__, "torch_npu": torch_npu.__version__, "triton": triton.__version__,
        "torch_npu_path": torch_npu.__file__, "kernels": [],
        "recorded_vector_cores": recorded_vector_cores,
    }
    for index, tuner in enumerate(tuners):
        plan = heuristics.build_candidate_plan(tuner.configs, tuner.runtime_block_arg_names)
        report["kernels"].append({
            "name": tuner.fn.__name__, "dsl_sha256": dsl_hashes[index],
            "candidate_count": len(plan["candidate_entries"]), "variant_count": len(plan["variant_order"]),
            "variants": [plan["variants"][key]["config"] for key in plan["variant_order"]],
        })
    save(output / "report.json", report)
    if args.count_only:
        return

    device_cores = None
    if args.device_info:
        info = json.loads(args.device_info.read_text())["DeviceInfo"]
        if len(info) != 1:
            raise RuntimeError("Expected one device in the recorded profiler info")
        device_cores = (int(info[0]["ai_core_num"]), int(info[0]["aiv_num"]))
        if min(device_cores) <= 0 or any(cores != device_cores[1] for cores in recorded_vector_cores):
            raise RuntimeError("Recorded profiler core counts disagree with kernel DSL")
        report["backend_device_cores"] = device_cores
        report["device_info_sha256"] = hashlib.sha256(args.device_info.read_bytes()).hexdigest()

    for tuner, row in zip(tuners, report["kernels"]):
        events = []
        original = tuner._precompile_config

        def timed_compile(config):
            event = {"config": heuristics.config_to_dict(config), "success": False}
            started = time.perf_counter()
            try:
                result = original(config)
                event["success"] = True
                return result
            except Exception as error:
                event["error"] = f"{type(error).__name__}: {error}"[:500]
                raise
            finally:
                event["seconds"] = time.perf_counter() - started
                events.append(event)

        from triton.backends.ascend.driver import NPUUtils
        core_query = (patch.object(NPUUtils, "get_device_core", return_value=device_cores)
                      if device_cores else nullcontext())
        started = time.perf_counter()
        with core_query, patch.object(tuner, "_precompile_config", timed_compile):
            tuner.precompile(warm_cache_only=True)
        row["compile_wall_s"] = time.perf_counter() - started
        row["compile_work_s"] = sum(event["seconds"] for event in events)
        row["compile_attempts"] = len(events)
        row["compile_successes"] = sum(event["success"] for event in events)
        row["compile_events"] = events
        save(output / "report.json", report)

    if args.compile_only:
        report["completed"] = True
        save(output / "report.json", report)
        return

    values = module.get_args()
    torch.npu.synchronize()
    started = time.perf_counter()
    for tuner in tuners:
        tuner.precompile()
    report["launcher_setup_s"] = time.perf_counter() - started
    started = time.perf_counter()
    module.call(list(values))
    torch.npu.synchronize()
    report["first_call_after_precompile_s"] = time.perf_counter() - started
    report["completed"] = True
    save(output / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "kernels"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tree", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--debug-root", type=Path)
    parser.add_argument("--baseline-revision", default="48d81c5666cf2da2c4c9af5dd0bb129f42e4e0b6")
    parser.add_argument("--candidate-revision", default="384733b6bedf8fd99ea92951b597f4b4565f362c")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--count-only", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--device-info", type=Path, help="Recorded profiler info.json for backend core queries")
    parser.add_argument("--wrapper", type=Path)
    parser.add_argument("--policy-revision")
    args = parser.parse_args()
    if not Path("/.dockerenv").exists() or os.environ.get("CONDA_DEFAULT_ENV") != "pta_213_case":
        parser.error("Run inside the authorized Docker with pta_213_case activated")
    repo = Path(__file__).resolve().parents[3]
    if args.output_dir.resolve().is_relative_to(repo) or args.rounds < 1:
        parser.error("Use an output directory outside torch-learn and positive rounds")
    if args.device_info and not args.compile_only:
        parser.error("--device-info is supported only with --compile-only")
    if args.wrapper:
        worker(args)
        return
    if not args.debug_root:
        parser.error("--debug-root is required for a comparison")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    policies = (("before", args.baseline_revision), ("after", args.candidate_revision))
    jobs = []
    for index in range(args.rounds):
        for case in args.cases:
            wrappers = list(args.debug_root.glob(f"**/model__{CASES.index(case)}_inference_*/output_code.py"))
            if len(wrappers) != 1:
                raise RuntimeError(f"Expected one wrapper for {case}: {wrappers}")
            for label, revision in policies if index % 2 == 0 else reversed(policies):
                job = args.output_dir / f"{case}-{index}-{label}"
                command = [
                    sys.executable, str(Path(__file__).resolve()), "--source-tree", str(args.source_tree),
                    "--overlay", str(args.overlay), "--output-dir", str(job), "--device", str(args.device),
                    "--wrapper", str(wrappers[0]), "--policy-revision", revision,
                ]
                if args.count_only:
                    command.append("--count-only")
                if args.compile_only:
                    command.append("--compile-only")
                if args.device_info:
                    command.extend(("--device-info", str(args.device_info)))
                with job.with_suffix(".log").open("w") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                result = json.loads((job / "report.json").read_text())
                jobs.append({"case": case, "round": index, "policy": label, "result": result})
                save(args.output_dir / "comparison.json", jobs)
                print(case, index, label, [(r["candidate_count"], r["variant_count"],
                                          r.get("compile_wall_s")) for r in result["kernels"]], flush=True)


if __name__ == "__main__":
    main()
