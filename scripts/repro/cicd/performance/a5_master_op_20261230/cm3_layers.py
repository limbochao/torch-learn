"""Join dynamic CM3 layer timings with actual device cache winners."""
import csv
import json
from pathlib import Path
import re
from statistics import median
import sys

from summary import cm3_groups, iterations


def layers(folder, phase):
    names, samples = iterations(folder, phase)
    ids = cm3_groups(names, phase)["dynamic_softmax"]
    width = 3 if phase == "eager" else 1
    position = [median(samples_at_position) for samples_at_position in zip(*samples)]
    durations = [sum(position[i] for i in ids[j:j + width]) for j in range(0, len(ids), width)]
    assert len(durations) == 64 * 24
    for layer in range(24):
        times = durations[layer::24]
        yield names[ids[layer * width]], sum(times) / 1e6, times[-1] / 1000


def configs(root):
    winners = {}
    for f in (root / "snapshot").rglob("*.best_config"):
        record = json.loads(f.read_text())
        key = record.get("triton_cache_hash")
        if key:
            winners[key] = record
    code, = (root / "debug").rglob("*__6_inference*/output_code.py")
    for name, body in re.findall(r"def (triton_red_fused__softmax\w+)\(.*?\):(.*?)'''", code.read_text(), re.S):
        suffix = int(name.split("_")[-1])
        matches = [winners[f.parent.name] for f in (root / "snapshot" / "triton").glob(f"*/{name}.json")
                   if f.parent.name in winners]
        cfg, = matches
        block, = [v for k, v in cfg.items() if k.startswith("R0") and "BLOCK" in k]
        yield suffix, ("triton_helpers.online_softmax_reduce(" in body, block, cfg["compile_mode"])


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "layer", "kernel_id", "online", "tile_cols", "mode", "eager_ms", "inductor_ms", "last_us"])
    for item in sys.argv[1:]:
        label, directory = item.split("=", 1)
        folder = Path(directory)
        options = dict(configs(folder.parents[1]))
        assert len(options) == 24
        for i, (eager, compiled) in enumerate(zip(layers(folder, "eager"), layers(folder, "compile")), 1):
            name, duration, last = compiled
            suffix = int(name.split("_")[-1])
            winner = options[suffix]
            writer.writerow([label, i, suffix, *winner, f"{eager[1]:.6f}", f"{duration:.6f}", f"{last:.3f}"])


if __name__ == "__main__":
    main()
