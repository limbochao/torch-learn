"""校验逐 kernel 文件，并在指定设备独立执行 eager 或 compile。"""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def inspect_case(path):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    assignments = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        assignments[target.id] = ast.literal_eval(node.value)
                    except (TypeError, ValueError):
                        pass
    artifact = assignments.get("ARTIFACT")
    dsl = assignments.get("ORIGINAL_DSL")
    if not isinstance(artifact, dict) or not isinstance(dsl, str):
        raise ValueError("ARTIFACT 和 ORIGINAL_DSL 必须是可独立读取的字面量")
    required_metadata = {"kernel_name", "model", "scenario", "variant", "source_wrapper", "wrapper_sha256", "dsl_sha256"}
    if not required_metadata.issubset(artifact):
        raise ValueError(f"缺少来源字段: {sorted(required_metadata - artifact.keys())}")
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    required = {"eager_forward", "make_inputs", "main"}
    if not required.issubset(functions):
        raise ValueError(f"缺少入口: {sorted(required - functions)}")
    dsl_tree = ast.parse(dsl, filename=artifact["kernel_name"] + ".dsl.py")
    kernels = [node for node in dsl_tree.body if isinstance(node, ast.FunctionDef)]
    if len(kernels) != 1 or kernels[0].name != artifact["kernel_name"]:
        raise ValueError("DSL 必须包含且只包含目标 kernel")
    digest = hashlib.sha256(dsl.encode("utf-8")).hexdigest()
    if digest != artifact["dsl_sha256"]:
        raise ValueError("嵌入 DSL 与来源 SHA256 不一致")
    compile_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "torch"
        and node.func.attr == "compile"
    ]
    if len(compile_calls) != 1:
        raise ValueError("必须有一个显式 torch.compile 调用")
    call = compile_calls[0]
    if not call.args or not isinstance(call.args[0], ast.Name) or call.args[0].id != "eager_forward":
        raise ValueError("torch.compile 必须编译 eager_forward")
    compile_keywords = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}
    if compile_keywords.get("backend") != "inductor" or compile_keywords.get("fullgraph") is not True or compile_keywords.get("dynamic") is not False:
        raise ValueError("compile 入口必须使用 inductor、fullgraph=True、dynamic=False")
    return artifact


def run_case(path, device, compile_enabled, timeout, log_directory, atol, rtol):
    command = [sys.executable, str(path), "--device", device, "--atol", str(atol), "--rtol", str(rtol)]
    if compile_enabled:
        command.append("--compile")
    environment = dict(os.environ)
    environment.setdefault("OMP_NUM_THREADS", "1")
    environment.setdefault("MKL_NUM_THREADS", "1")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    relative = path.relative_to(ROOT).as_posix()
    record = {"file": relative, "device": device, "mode": "compile" if compile_enabled else "eager"}
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, env=environment,
        )
        log = completed.stdout + "\n" + completed.stderr
        record["exit_code"] = completed.returncode
        record["status"] = "pass" if completed.returncode == 0 else "fail"
        for line in reversed(completed.stdout.splitlines()):
            try:
                summary = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(summary, dict) and summary.get("eager") == "pass":
                record["result"] = summary
                break
        if completed.returncode == 0 and "result" not in record:
            record["status"] = "fail"
            record["error"] = "未找到实际 eager 执行结果"
        if "result" in record:
            actual_device = record["result"].get("device")
            if actual_device != device and not (device in ("npu", "cuda") and actual_device == device + ":0"):
                record["status"] = "fail"
                record["error"] = f"设备不匹配: 请求 {device}，实际 {actual_device}"
            if compile_enabled and record["result"].get("compile") != "pass":
                record["status"] = "fail"
                record["error"] = "compile 模式缺少实际编译精度 PASS"
            if compile_enabled and record["result"].get("input_post_state") != "pass":
                record["status"] = "fail"
                record["error"] = "compile 模式缺少输入 post-state PASS"
        if completed.returncode != 0:
            record["error"] = log[-6000:]
    except subprocess.TimeoutExpired as error:
        def decode(value):
            return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else (value or "")

        log = decode(error.stdout) + "\n" + decode(error.stderr)
        record["status"] = "timeout"
        record["error"] = log[-6000:]
    if log_directory is not None:
        identifier = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:12]
        destination = log_directory / (identifier + "_" + path.stem + ".log")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(relative + "\n" + log, encoding="utf-8")
        record["log"] = str(destination)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--syntax-only", action="store_true")
    parser.add_argument("--case", default=".*", help="按相对路径或 kernel_name 的正则筛选")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--log-dir", type=Path)
    options = parser.parse_args()
    pattern = re.compile(options.case)
    cases = sorted(ROOT.glob("**/kernel_*.py"))
    results = []
    for path in cases:
        relative = path.relative_to(ROOT).as_posix()
        try:
            artifact = inspect_case(path)
        except (KeyError, OSError, SyntaxError, TypeError, ValueError) as error:
            record = {"file": relative, "status": "invalid", "error": str(error)}
            results.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            continue
        if not pattern.search(relative) and not pattern.search(artifact["kernel_name"]):
            continue
        if options.syntax_only:
            record = {"file": relative, "kernel_name": artifact["kernel_name"], "status": "pass", "mode": "syntax"}
        else:
            record = run_case(path, options.device, options.compile, options.timeout, options.log_dir, options.atol, options.rtol)
            record["kernel_name"] = artifact["kernel_name"]
        results.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    counts = {status: sum(record["status"] == status for record in results) for status in ("pass", "fail", "invalid", "timeout")}
    summary = {"device": options.device, "cases": len(results), "counts": counts, "results": results}
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(results), "counts": counts}, ensure_ascii=False), flush=True)
    if not results or any(record["status"] != "pass" for record in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
