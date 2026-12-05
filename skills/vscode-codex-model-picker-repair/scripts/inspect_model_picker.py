#!/usr/bin/env python3
"""Read Codex 26.51201.41126 model, auth, and speed requirement metadata.

Use --codex to select the VS Code extension's binary. --catalog overrides the
catalog only for the diagnostic child process. No conversation or config writes.
Requires Python 3.10 or later.
"""

import argparse
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


CONFIG_FIELDS = (
    "model", "model_provider", "profile", "model_catalog_json", "service_tier", "model_reasoning_effort"
)
MODEL_FIELDS = (
    "id", "model", "displayName", "serviceTiers", "defaultServiceTier",
    "supportedReasoningEfforts", "defaultReasoningEffort", "isDefault",
)
CATALOG_FIELDS = (
    "slug", "display_name", "service_tiers", "additional_speed_tiers",
    "default_service_tier", "supported_reasoning_levels", "default_reasoning_level",
)


def select_fields(record, fields):
    return {key: record[key] for key in fields if key in record}


class AppServer:
    def __init__(self, binary, cwd, timeout, catalog):
        command = [binary, "app-server", "--listen", "stdio://"]
        if catalog:
            command.extend(["--config", "model_catalog_json=" + json.dumps(str(catalog))])
        self.process = subprocess.Popen(
            command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        self.timeout = timeout
        self.next_id = 0
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self.read_stdout, daemon=True)
        self.reader.start()

    def read_stdout(self):
        try:
            for line in self.process.stdout:
                self.lines.put(line)
        finally:
            self.lines.put(None)

    def send(self, message):
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def request(self, method, params):
        self.next_id += 1
        request_id = self.next_id
        self.send({"id": request_id, "method": method, "params": params})
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                raise RuntimeError(f"Timed out waiting for {method}") from None
            if line is None:
                raise RuntimeError(f"app-server exited while waiting for {method}")
            try:
                message = json.loads(line)
            except ValueError:
                raise RuntimeError("app-server returned non-JSON output; inspect a redacted log") from None
            if message.get("id") != request_id:
                continue
            if "error" in message:
                code = message["error"].get("code")
                code = code if isinstance(code, int) else "unknown"
                raise RuntimeError(f"{method} failed (code {code}); inspect a redacted app-server log")
            return message["result"]

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=3)
        self.reader.join(timeout=3)
        self.process.stdin.close()
        self.process.stdout.close()


def catalog_summary(path, wanted):
    if not path:
        return None
    catalog_path = Path(path).expanduser()
    if not catalog_path.is_absolute():
        return {"path": str(path), "note": "Relative path; inspect its config origin before resolving it"}
    try:
        data = json.loads(catalog_path.read_text(encoding="utf-8"))
        models = [select_fields(m, CATALOG_FIELDS) for m in data["models"] if m.get("slug") in wanted]
    except (OSError, ValueError, KeyError, TypeError):
        return {"path": str(path), "note": "Could not read the catalog as a models object"}
    return {"path": str(path), "models": models}


def inspect(args):
    binary = shutil.which(args.codex)
    if not binary:
        raise RuntimeError("Codex binary not found; pass --codex with the active extension binary")
    binary = str(Path(binary).resolve())
    cwd = args.cwd.expanduser().resolve(strict=True)
    catalog = args.catalog.expanduser().resolve(strict=True) if args.catalog else None
    wanted = set(args.model)
    server = AppServer(binary, cwd, args.timeout, catalog)
    try:
        server.request("initialize", {
            "clientInfo": {"name": "codex_model_picker_inspect", "version": "1.0.0"},
            "capabilities": {"experimentalApi": True},
        })
        server.send({"method": "initialized", "params": {}})
        config = server.request("config/read", {"includeLayers": False, "cwd": str(cwd)})["config"]
        account = server.request("account/read", {})
        requirements = server.request("configRequirements/read", None)
        features = (requirements.get("requirements") or {}).get("featureRequirements") or {}
        provider = args.provider or config.get("model_provider") or "openai"
        matches = []
        found = set()
        seen_cursors = set()
        cursor = None
        while True:
            result = server.request("model/list", {
                "modelProvider": provider, "includeHidden": True, "cursor": cursor, "limit": 100,
            })
            for model in result["data"]:
                names = {model.get("model"), model.get("id")}
                if names & wanted:
                    matches.append(select_fields(model, MODEL_FIELDS))
                    found.update(names & wanted)
            cursor = result.get("nextCursor")
            if cursor is None:
                break
            if cursor in seen_cursors:
                raise RuntimeError("model/list returned a repeated pagination cursor")
            seen_cursors.add(cursor)
        missing = sorted(wanted - found)
        report = {
            "codex": binary,
            "cwd": str(cwd),
            "queried_provider": provider,
            "catalog_override": str(catalog) if catalog else None,
            "config": select_fields(config, CONFIG_FIELDS),
            "account": {
                "type": (account.get("account") or {}).get("type"),
                "requiresOpenaiAuth": account.get("requiresOpenaiAuth"),
            },
            "speed_requirements": {
                "supportsIndependentSpeedModes": requirements.get("supportsIndependentSpeedModes"),
                "featureRequirements": select_fields(features, ("fast_mode", "ultrafast_mode")),
            },
            "catalog": catalog_summary(config.get("model_catalog_json"), wanted),
            "models": matches,
            "missing_models": missing,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1 if missing else 0
    finally:
        server.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex", default="codex", help="Path to the active extension's Codex binary")
    parser.add_argument("--cwd", type=Path, default=Path.cwd(), help="Workspace used for config resolution")
    parser.add_argument("--model", action="append", required=True, help="Exact model slug or ID; repeatable")
    parser.add_argument("--provider", help="Provider for model/list; defaults to the effective config")
    parser.add_argument("--catalog", type=Path, help="Candidate catalog override for this child process only")
    parser.add_argument("--timeout", type=float, default=20, help="Timeout per RPC request in seconds")
    args = parser.parse_args()
    if not 0 < args.timeout <= 60:
        parser.error("--timeout must be greater than zero and at most 60 seconds")
    try:
        return inspect(args)
    except RuntimeError as exc:
        print(f"Inspection failed: {exc}", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError):
        print("Inspection failed: check binary, paths and protocol schema; raw details omitted", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
