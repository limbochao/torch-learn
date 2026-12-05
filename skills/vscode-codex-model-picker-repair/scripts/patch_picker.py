#!/usr/bin/env python3
"""Patch the Codex 26.51201.41126 picker. Preview by default; --apply backs up and writes.

Only the observed build is supported. This script edits extension resources, not
the model catalog, selected model, reasoning effort, or service tier.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


VERSION = "26.51201.41126"
ASSETS = Path("webview/assets")
HTML = Path("webview/index.html")
HOST = Path("out/extension.js")

SPEED_UI = (
    'C=h?.authMethod==="chatgpt"||h?.authMethod==="personalAccessToken"'
    '||h?.authMethod==="amazonBedrock"'
)
SPEED_QUERY = (
    'G4w3(e,t,n){var r=n("eWgO"),a=n("mGK9"),i=n("B81s");'
    'n.d(t,{},{q:async function(e,t){let n=await (0,a.s)(e,t);'
    'if("chatgpt"!==n&&"personalAccessToken"!==n&&"amazonBedrock"!==n)return null;'
)
SPEED_QUERY_FIXED = (
    'G4w3(e,t,n){var r=n("eWgO"),a=n("mGK9"),i=n("B81s"),c=n("Dgwo");'
    'n.d(t,{},{q:async function(e,t){let n=await (0,a.s)(e,t);'
    'if("chatgpt"!==n&&"personalAccessToken"!==n&&"amazonBedrock"!==n&&"apikey"!==n){'
    'if(n!=null)return null;let r=await (0,c.V)(e,t).sendRequest("account/read",{});'
    'if(r?.requiresOpenaiAuth!==!1)return null;}'
)
SPEED_HOST = 'return s.account?.type==="chatgpt"||s.account?.type==="amazonBedrock"'
LOCAL_EFFORTS = 'new Set((0,h.CN)(e,a.KYW.enabledReasoningEfforts))'
PATCHES = (
    (808178, "speed menu", SPEED_UI + ',g=',
     SPEED_UI + '||h?.authMethod==="apikey"||h?.requiresAuth===!1,g='),
    (620631, "speed query", SPEED_QUERY, SPEED_QUERY_FIXED),
    (868997, "local Max visibility", LOCAL_EFFORTS,
     'new Set([...(0,h.CN)(e,a.KYW.enabledReasoningEfforts),"max"])'),
    (None, "host speed read", SPEED_HOST + '},e.getThreadModelProvider(i))',
     SPEED_HOST + '||s.account?.type==="apiKey"||s.requiresOpenaiAuth===!1},e.getThreadModelProvider(i))'),
)


def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()[:10]


def replace_exact(source, before, after, label):
    if source.count(after) == 1 and source.count(before) == 0:
        return source
    if source.count(before) != 1 or source.count(after) != 0:
        raise RuntimeError(f"{label}: source does not match this build; no files written")
    return source.replace(before, after)


def one_match(pattern, source, label):
    matches = re.findall(pattern, source)
    if len(matches) != 1:
        raise RuntimeError(f"{label}: expected exactly one resource reference; no files written")
    return matches[0]


def plan(root):
    package = json.loads((root / "package.json").read_text(encoding="utf-8"))
    if (package.get("publisher"), package.get("name"), package.get("version")) != (
        "openai", "chatgpt", VERSION
    ):
        raise RuntimeError(f"Only openai.chatgpt {VERSION} is supported; no files written")
    html = (root / HTML).read_text(encoding="utf-8")
    runtime_name = one_match(r'assets/(348410\.[a-f0-9]+\.js)', html, "HTML runtime")
    runtime_path = ASSETS / runtime_name
    runtime = (root / runtime_path).read_text(encoding="utf-8")
    updated_runtime = runtime
    originals = {HTML: html, runtime_path: runtime}
    writes = {}
    modes = {}
    actions = []
    for chunk_id, label, before, after in PATCHES:
        if chunk_id is None:
            source_path = HOST
        else:
            old_hash = one_match(rf'(?<!\d){chunk_id}:"([a-f0-9]+)"', runtime, label)
            source_path = ASSETS / "async" / f"{chunk_id}.{old_hash}.js"
        source = (root / source_path).read_text(encoding="utf-8")
        patched = replace_exact(source, before, after, label)
        actions.append({"patch": label, "status": "already applied" if patched == source else "pending"})
        if patched == source:
            continue
        originals[source_path] = source
        target = source_path
        if chunk_id is not None:
            new_hash = digest(patched)
            target = ASSETS / "async" / f"{chunk_id}.{new_hash}.js"
            updated_runtime = updated_runtime.replace(f'{chunk_id}:"{old_hash}"', f'{chunk_id}:"{new_hash}"')
        writes[target] = patched
        modes[target] = (root / source_path).stat().st_mode & 0o777
    if updated_runtime != runtime:
        new_runtime = ASSETS / f"348410.{digest(updated_runtime)}.js"
        writes[new_runtime] = updated_runtime
        modes[new_runtime] = (root / runtime_path).stat().st_mode & 0o777
        # Write the entry point last, after all of its dependencies exist.
        writes[HTML] = html.replace(runtime_name, new_runtime.name)
        modes[HTML] = (root / HTML).stat().st_mode & 0o777
    for target, content in writes.items():
        destination = root / target
        if target not in (HOST, HTML) and destination.exists():
            if destination.read_text(encoding="utf-8") != content:
                raise RuntimeError(f"Generated resource already exists with different content: {target}")
    return originals, writes, modes, actions


def check_javascript(writes, node):
    binary = shutil.which(node)
    if not binary:
        raise RuntimeError("Node.js not found; pass --node with the VS Code server's node executable")
    for target, source in writes.items():
        if target.suffix != ".js":
            continue
        command = [binary, "--check"] if target == HOST else [binary, "--input-type=module", "--check"]
        result = subprocess.run(command, input=source, text=True, capture_output=True, timeout=60)
        if result.returncode:
            raise RuntimeError(f"JavaScript syntax check failed for {target}; no files written")


def apply(root, originals, writes, modes, backup_root):
    backup_root.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix=f"picker-{VERSION}-", dir=backup_root))
    for relative in originals:
        saved = backup / "original" / relative
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, saved)
    manifest = {
        "version": VERSION, "extension": str(root),
        "original_files": [str(p) for p in originals],
        "written_files": [str(p) for p in writes],
    }
    (backup / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # A different repair or extension update must not be overwritten from a stale read.
    for relative, source in originals.items():
        if (root / relative).read_text(encoding="utf-8") != source:
            raise RuntimeError(f"Extension changed during preparation; no files written. Backup: {backup}")
    try:
        for target, source in writes.items():
            destination = root / target
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(source.encode())
            try:
                temporary.chmod(modes[target])
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
    except OSError as exc:
        raise RuntimeError(f"Write failed; original resources are in {backup}") from exc
    return str(backup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, required=True, help="Active extension directory")
    parser.add_argument("--node", default="node", help="Node executable used to check JavaScript syntax")
    parser.add_argument("--apply", action="store_true", help="Back up and apply the planned patches")
    parser.add_argument("--backup-root", type=Path, default=Path(
        os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))
    ) / "backups")
    args = parser.parse_args()
    try:
        root = args.extension.expanduser().resolve(strict=True)
        originals, writes, modes, actions = plan(root)
        backup = None
        if writes:
            check_javascript(writes, args.node)
            if args.apply:
                backup = apply(root, originals, writes, modes, args.backup_root.expanduser())
        print(json.dumps({
            "version": VERSION, "extension": str(root), "applied": args.apply,
            "actions": actions, "write_count": len(writes), "backup": backup,
        }, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"Patch failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
