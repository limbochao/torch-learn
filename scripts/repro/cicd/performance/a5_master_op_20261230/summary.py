"""Read A5 device events and compute full-step and same-position statistics."""

import csv
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "a5_device_op_20261229"))
from a5_op_groups import steps


def iterations(folder, phase):
    # First validate every Step Id against the device Computing counter.
    # Short graphs can straddle step markers. Split only if the complete
    # sequence is exactly 25 copies of the very same kernel names.
    names, ns = [], []
    for sequence, times in steps(folder, phase):
        names.extend(sequence)
        ns.extend(times)
    count, remain = divmod(len(names), 25)
    order = names[:count]
    assert count and not remain and order * 25 == names, (folder, phase, count, remain)
    return order, [ns[i:i + count] for i in range(0, len(ns), count)]


def gnn_groups(names, code):
    # Match the atomic update by its kernel body. Some initialization
    # kernels share its fused operation name.
    atomic = set()
    for name, body in re.findall(r"def (triton_\w+)\(.*?\):(.*?)'''", code, re.S):
        if "tl.atomic_add(" in body:
            atomic.add(name)
    degree, edge = [], []
    for i, name in enumerate(names):
        if "ScatterElements" in name or (name in atomic and "new_ones" in name):
            degree.append(i)
        elif name.startswith("aclnnScatterAdd_") or "TensorMove" in name:
            edge.append(i)
        elif "index_select" in name and ("new_zeros" not in name or name in atomic):
            edge.append(i)
    assert len(degree) in (1, 3) and len(edge) in (3, 9), (atomic, degree, edge)
    return {"edge": edge, "degree": degree}


def loss_groups(names, phase):
    start = next(i for i, name in enumerate(names)
                 if name.startswith(("aclnnLogSoftmax_", "triton_red_fused__log_softmax")))
    fill, = [i for i, name in enumerate(names) if name.startswith("aclnnInplaceFillScalar_")]
    end = next(i for i, name in enumerate(names) if i > fill and name.startswith("aclnnLayerNormBackward_"))
    begin = fill + 1
    if phase == "compile":
        assert names[begin].startswith("aclnnInplaceZero_")
        begin += 1
    grad = [i for i in range(begin, end) if not names[i].startswith("aclnnMm_")]
    assert start < fill < begin < end and len(grad) + (1 if phase == "compile" else 2) == end - begin
    return {"loss_forward": range(start, fill), "fill_zero": range(fill, begin),
            "loss_grad_add_db": grad, "loss": [*range(start, begin), *grad]}


def cm3_groups(names, phase):
    if phase == "eager":
        starts = [i for i, n in enumerate(names) if n.startswith("aclnnNanToNum_")]
        assert len(starts) == 65 * 24
        assert all(names[i + 1].startswith("aclnnAdd_") and names[i + 2].startswith("aclnnSoftmax_") for i in starts)
        ids = [i + j for i in starts[24:] for j in range(3)]
    else:
        ids = [i for i, n in enumerate(names) if n.startswith("triton_red_fused__softmax")
               or "prepare_softmax_online" in n]
        assert len(ids) == 64 * 24
        assert [names[i] for i in ids[:24]] * 64 == [names[i] for i in ids]
    return {"dynamic_softmax": ids}


def summarize(folder, label, phase):
    names, samples = iterations(folder, phase)
    if folder.name == "ElectraForCausalLM":
        groups = loss_groups(names, phase)
    elif folder.name == "cm3leon_generate":
        groups = cm3_groups(names, phase)
    elif folder.name == "basic_gnn_sage" and phase == "compile":
        source, = (folder.parents[1] / "debug").rglob("output_code.py")
        groups = gnn_groups(names, source.read_text())
    else:
        groups = {}
    groups["step"] = range(len(names))
    by_position = [median(items) for items in zip(*samples)]
    for key, ids in groups.items():
        ordered = sorted(sum(step[i] for i in ids) for step in samples)
        stats = (ordered[6], ordered[12], ordered[18], sum(by_position[i] for i in ids))
        yield [label, phase, key, len(ids), *(f"{t / 1e6:.6f}" for t in stats)]


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "phase", "group", "ops", "p25_ms", "median_ms", "p75_ms", "position_sum_ms"])
    for pair in sys.argv[1:]:
        label, directory = pair.split("=", 1)
        folder = Path(directory)
        for phase in ("eager", "compile"):
            writer.writerows(summarize(folder, label, phase))


if __name__ == "__main__":
    main()
