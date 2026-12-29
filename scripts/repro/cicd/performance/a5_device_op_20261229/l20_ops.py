"""Read only GPU kernels under expected/actual device ranges in the supplied L20 traces."""
from collections import Counter, defaultdict
import csv
import mmap
from pathlib import Path
import re
from statistics import median
import sys


# The parser targets the metadata field order in the supplied Kineto traces.
EVENT = re.compile(
    rb'"cat": "(kernel|gpu_user_annotation)",\s+"name": "([^\n]+)",\s+"pid": \d+,\s+"tid": \d+,'
    rb'\s+"ts": ([.0-9]+),\s+"dur": ([0-9.]+)'
)


def cm3_scans(root):
    glob = "perf_infer__base__*/run*/torchinductor/*__6_inference*/output_code.py"
    code, = (root / "torch_compile_debug").glob(glob)
    pattern = r"\ndef (triton_red_\w*prepare_softmax_online\w*)\((.*?)\n'''"
    kernels = re.findall(pattern, code.read_text(), re.S)
    scans = {}
    for name, body in kernels:
        online = "triton_helpers.online_softmax_reduce(" in body
        assert body.count("tl.range(") == (2 if online else 3)
        scans[name] = "dynamic_two_scans" if online else "dynamic_three_scans"
    assert len(scans) == 24
    return scans


def group(name, scans):
    if name.startswith("fmha_cutlass"):
        return "attention_backward" if name.startswith("fmha_cutlassB") else "attention_forward"
    if name.startswith("triton_") and "log_softmax" in name:
        return "loss_backward" if "nll_loss_backward" in name else "loss_forward"
    if "index_select" in name and "scatter_add" in name and name.endswith(("_1", "_6")):
        return "gather_and_aggregate"
    if "new_ones_new_zeros_scatter_add" in name and name.endswith("_3"):
        return "degree"
    return scans.get(name, "other")


def summarize(folder, mode, out):
    base = folder / f"perf_{mode}__base"
    scans = cm3_scans(folder) if folder.name == "cm3leon_generate" else {}
    labels, ranges, events = {}, [], []
    with base.with_suffix(".json").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for event in EVENT.finditer(data):
            category, name, ts, dur = event.groups()
            if category == b"kernel":
                if name not in labels:
                    labels[name] = group(name.decode(), scans)
                events.append((float(ts), round(float(dur) * 1000), labels[name]))
            elif name in (b"expected", b"actual"):
                ranges.append((float(ts), float(ts) + float(dur), name.decode()))
    with base.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
        totals = list(csv.DictReader(f))
    assert len(events) == sum(int(r["Count"]) for r in totals)
    total_ns = sum(round(float(r["Total Time(us)"]) * 1000) for r in totals)
    assert sum(event[1] for event in events) == total_ns
    assert Counter(tag for _, _, tag in ranges) == {"expected": 30, "actual": 30}
    events.sort()
    offset = 0
    steps = defaultdict(list)
    for start, end, tag in sorted(ranges):
        calls, ns = Counter(), Counter()
        while offset < len(events) and events[offset][0] < end - 0.0001:
            ts, duration, label = events[offset]
            assert ts >= start - 0.002 and ts + duration / 1000 <= end + 0.002
            calls[label] += 1
            ns[label] += duration
            offset += 1
        calls["total"] = sum(calls.values())
        ns["total"] = sum(ns.values())
        for label in sorted(ns):
            steps[tag, label].append((calls[label], ns[label]))
    assert offset == len(events)
    for (tag, label), rows in steps.items():
        counts, durations = zip(*rows)
        assert len(rows) == 30 and len(set(counts)) == 1
        phase = "eager" if tag == "expected" else "compile"
        out.writerow([folder.name, phase, label, len(rows), counts[0], f"{median(durations) / 1e6:.7f}"])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "phase", "group", "steps", "kernels_per_step", "median_ms"])
    summarize(root / "ElectraForCausalLM", "train", writer)
    summarize(root / "basic_gnn_sage", "infer", writer)
    summarize(root / "cm3leon_generate", "infer", writer)
