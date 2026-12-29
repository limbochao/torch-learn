"""Rebuild the A5 device intervals for the specific compiler variants in this experiment."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys


def electra(names):
    def positions(*prefixes):
        return [i for i, name in enumerate(names) if name.startswith(prefixes)]

    groups = {}
    # The last projection's input gradient MM lies between the loss gradient and bias reduction.
    start = positions("aclnnLogSoftmax_", "triton_red_fused__log_softmax_")[0]
    fill, = positions("aclnnInplaceFillScalar_")
    zero, = positions("aclnnInplaceZero_")
    end, = positions("triton_red_fused_add_sum_view_1", "triton_red_fused__log_softmax__log_softmax_back_1")
    assert start < fill < zero < end and names[end - 1].startswith("aclnnMm_")
    groups["loss_forward"] = list(range(start, fill))
    groups["fill_and_logits_zero"] = list(range(fill, zero + 1))
    groups["loss_backward_add_biasgrad"] = [*range(zero + 1, end - 1), end]
    groups["loss_path"] = [*range(start, end - 1), end]

    direct = any("FlashAttention" in name for name in names)
    fwd, bwd = [], []
    for i, name in enumerate(names):
        if "_softmax_all_amax" in name or "_FlashAttentionScore_" in name:
            # Include Q/K/V projections, their layout conversions and the output permutation.
            a, b = (i - 6, i + 2) if direct else (i - 10, i + 3)
            assert all(s.startswith("aclnnAddmm_" if direct else "aclnnMm_") for s in names[a:a + 3])
            assert "clone" in names[b - 1] and "permute" in names[b - 1]
            assert sum("BatchMatMul" in x for x in names[a:b]) == (0 if direct else 2)
            fwd.extend(range(a, b))
        if "_softmax__softmax_backward" in name or "_FlashAttentionScoreGrad_" in name:
            a, b = (i - 4, i + 10) if direct else (i - 3, i + 12)
            assert sum(s.startswith("aclnnMm_") for s in names[a:b]) == 6
            assert sum("BatchMatMul" in x for x in names[a:b]) == (0 if direct else 4)
            bwd.extend(range(a, b))
    assert len(fwd) == 12 * (8 if direct else 13) and len(bwd) == 12 * (14 if direct else 15)
    assert len(set(fwd + bwd)) == len(fwd + bwd) and not set(fwd + bwd).intersection(groups["loss_path"])
    groups.update(attention_forward=fwd, attention_backward=bwd, attention_total=fwd + bwd)
    if direct:
        groups["flash_forward"] = [i for i in fwd if "_FlashAttentionScore_" in names[i]]
        groups["flash_backward"] = [i for i in bwd if "_FlashAttentionScoreGrad_" in names[i]]
        groups["flash_transpose"] = [i for i in fwd + bwd if "FlashAttention" in names[i] and "Transpose" in names[i]]
    else:
        groups["softmax_dropout"] = [i for i in fwd if "_softmax_all_amax" in names[i]]
    return groups


def group_indices(model, names):
    if model == "ElectraForCausalLM":
        return electra(names)
    groups = defaultdict(list)
    if model == "basic_gnn_sage":
        for i, name in enumerate(names):
            if "ScatterElements" in name or name.endswith("new_ones_new_zeros_scatter_add_3"):
                groups["degree"].append(i)
            elif "index_select" in name and not name.endswith("new_zeros__0"):
                groups["gather_or_fused"].append(i)
            elif name.startswith("aclnnScatterAdd_"):
                groups["aggregate"].append(i)
            elif "TensorMove" in name:
                groups["copy"].append(i)
        groups["edge_path"] = [i for key, ids in groups.items() if key != "degree" for i in ids]
    elif model == "cm3leon_generate":
        for i, name in enumerate(names):
            if name.startswith("aclnnBatchMatMul_Slice"):
                groups["slice"].append(i)
            elif name.startswith("triton_red_fused__softmax") or "prepare_softmax_online" in name:
                groups["dynamic_softmax"].append(i)
            elif name.startswith("triton_") and "_softmax" in name and "log_softmax" not in name:
                groups["initial_softmax"].append(i)
        assert len(groups["dynamic_softmax"]) == 1536
    else:
        raise ValueError(model)
    return groups


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def steps(folder, phase):
    path, = (folder / phase).rglob("kernel_details.csv")
    trace = {int(r["Step"]): float(r["Computing"]) * 1000 for r in read(path.with_name("step_trace_time.csv"))}
    assert sorted(trace) == list(range(5, 30))
    tasks = {}
    if phase == "compile":
        tasks = {r["task_start(us)"].strip(): r["kernel_name"] for r in read(path.with_name("task_time.csv"))
                 if r["kernel_name"].startswith("triton")}
    by_step = defaultdict(list)
    for row in read(path):
        name = tasks.get(row["Start Time(us)"].strip(), row["Name"])
        by_step[int(row["Step Id"])].append((name, round(float(row["Duration(us)"]) * 1000)))
    assert by_step.keys() == trace.keys()
    for step, events in sorted(by_step.items()):
        names, ns = zip(*events)
        assert abs(sum(ns) - trace[step]) < 1
        yield names, ns


def cm3_layers(folder):
    assert folder.name == "cm3leon_generate"
    eager = []
    for names, ns in steps(folder, "eager"):
        starts = [i for i, name in enumerate(names) if name.startswith("aclnnNanToNum_")]
        assert len(starts) == 65 * 24
        assert all(names[i + 1].startswith("aclnnAdd_") and names[i + 2].startswith("aclnnSoftmax_") for i in starts)
        # Skip the initial static 24 layers. Each remaining position has three Eager kernels.
        eager.append([ns[i + offset] for i in starts[24:] for offset in range(3)])
    reference = [median(samples) for samples in zip(*eager)]
    timings = []
    sequence = None
    for names, ns in steps(folder, "compile"):
        ids = group_indices(folder.name, names)["dynamic_softmax"]
        kernels = [names[i] for i in ids]
        if sequence is None:
            sequence = kernels[:24]
        assert kernels == sequence * 64
        timings.append([ns[i] for i in ids])
    by_position = [median(samples) for samples in zip(*timings)]
    for i, name in enumerate(sequence):
        layer = by_position[i::24]
        ref = sum(sum(reference[j:j + 3]) for j in range(3 * i, len(reference), 3 * 24))
        yield i + 1, name, f"{sum(layer) / 1e6:.6f}", f"{layer[-1] / 1000:.3f}", f"{ref / 1e6:.6f}"


def profile(folder, phase):
    series = defaultdict(list)
    for names, ns in steps(folder, phase):
        groups = group_indices(folder.name, names) if phase == "compile" else {}
        groups["total"] = range(len(names))
        for label, ids in groups.items():
            series[label].append((len(ids), sum(ns[i] for i in ids)))
    for label in sorted(series):
        count, times = zip(*series[label])
        assert len(times) == 25
        yield phase, label, median(count), f"{median(times) / 1e6:.6f}"


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if sys.argv[2:] == ["--cm3-layers"]:
        writer.writerow(["layer", "profile_name", "sum_position_medians_ms", "final_call_us", "eager_position_ms"])
        writer.writerows(cm3_layers(Path(sys.argv[1])))
    else:
        writer.writerow(["phase", "group", "median_kernels_per_step", "median_ms"])
        for phase in ("eager", "compile"):
            writer.writerows(profile(Path(sys.argv[1]), phase))
