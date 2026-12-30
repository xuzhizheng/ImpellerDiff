"""Recompute Table 3 from archived post-warm-up design generation times.

The CPU file pairs CPU joint search with CPU ImpellerDiff. The GPU file
pairs GPU tree inference for both methods with GPU sampling for ImpellerDiff.
Both files use elapsed nanoseconds, including transfers and synchronization.
The batch sentinel -1 denotes all seeds or targets. Repeated requests reuse
the same seeds. The script performs no new benchmarks.
"""

import csv
from itertools import product
from pathlib import Path
from statistics import median

SEEDS = (103, 227, 397, 761, 1009, 1301, 1601, 1901, 2203, 2503)
TASKS = {
    "batch": (10240, "s", 1_000_000_000, 3),
    "single": (32, "ms", 1_000_000, 2),
}


def _measurements(path):
    """Check the complete request grid before taking either median."""
    groups = {"batch": {}, "single": {}}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), start=2):
            task = row["task"]
            if task not in TASKS or int(row["designs"]) != TASKS[task][0]:
                raise ValueError(f"{path.name}:{line}: invalid task or design count")
            key = tuple(int(row[k]) for k in ("rep", "seed", "target_index"))
            pair = int(row["joint_search_ns"]), int(row["impellerdiff_ns"])
            if key in groups[task] or min(pair) <= 0:
                raise ValueError(f"{path.name}:{line}: duplicate request or invalid time")
            groups[task][key] = pair
    expected = {
        "batch": {(rep, -1, -1) for rep in range(3)},
        "single": set(product(range(3), SEEDS, range(32))),
    }
    for task, grid in expected.items():
        if groups[task].keys() != grid:
            raise ValueError(f"{path.name}: expected {len(grid)} distinct {task} requests")
    return groups


def run(data: Path, out: Path):
    """Write T3_timing.csv in manuscript order, with request counts per method."""
    configurations = {
        "CPU only": _measurements(data / "measurements_cpu.csv"),
        "GPU assisted": _measurements(data / "measurements_gpu.csv"),
    }
    rows = []
    for task, (designs, unit, scale, places) in TASKS.items():
        for label, groups in configurations.items():
            joint, impeller = zip(*groups[task].values())
            joint_ns, impeller_ns = median(joint), median(impeller)
            # Compute the reduction from the two unrounded pooled medians.
            saving = 100 * (joint_ns - impeller_ns) / joint_ns
            rows.append(
                dict(
                    task=task,
                    configuration=label,
                    designs_per_request=designs,
                    requests_per_method=len(joint),
                    unit=unit,
                    joint_search_median=f"{joint_ns / scale:.{places}f}",
                    impellerdiff_median=f"{impeller_ns / scale:.{places}f}",
                    time_saved_pct=f"{saving:.2f}",
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "T3_timing.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
