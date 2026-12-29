"""Verify the distributed study material using only the Python standard library."""

import ast
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import check_data
from .paths import CAD, FLUENT, FOLDS, MODELS, RAW, ROOT, SPLITS, get, require, sha

FIGURES = {
    "1": "figures/architecture.png",
    "2": "figures/mechanisms.png",
    "3": "figures/mechanism_fluent.png",
    "4": "figures/cases_fluent.png",
    "S1": "figures/supplement/SI_targets.pdf",
    "S2": "figures/supplement/SI_convergence.pdf",
}


def _compare_table(actual, reference):
    def equal(left, right):
        if left == right:
            return True
        try:
            return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-10)
        except ValueError:
            return False

    a = csv.reader(actual.read_text(encoding="utf-8-sig").splitlines())
    b = csv.reader(reference.read_text(encoding="utf-8-sig").splitlines())
    for line, (row, expected) in enumerate(zip(a, b, strict=True), 1):
        require(
            len(row) == len(expected) and all(equal(x, y) for x, y in zip(row, expected)),
            f"Reproduction mismatch in {actual.name} at line {line}",
        )


def verify():
    entries = get(ROOT / "checksums.json")
    figures = {path for path in entries if path.startswith("figures/")}
    require(figures == set(FIGURES.values()), "Expected Figures 1–4 and S1–S2 in checksums.json")
    for key, digest in entries.items():
        path = (ROOT / key).resolve()
        require(
            path.is_relative_to(ROOT) and path.is_file() and sha(path) == digest,
            f"Changed or missing file {key}",
        )
    for folder in ["impellerdiff", "experiments", "tests"]:
        for path in (ROOT / folder).rglob("*.py"):
            ast.parse(path.read_text(encoding="utf8"), filename=str(path))
    split = get(SPLITS / "manifest.json")
    require(sha(SPLITS / "split.npz") == split["split_sha256"], "Invalid geometry split")
    for name, digest in split["outputs"].items():
        require(sha(SPLITS / name) == digest, name)
    if RAW.exists():
        check_data()
    for fold in FOLDS:
        for file in [
            "predictor.json",
            "xgboost.ubj",
            "calibration.json",
            "geometry.pt",
            "joint.pt",
            "unweighted.pt",
            "cVAE.pt",
            "MDN.pt",
            "cINN.pt",
        ]:
            require((MODELS / fold / file).is_file(), f"Missing {fold}/{file}")
    evidence = get(FLUENT / "evidence.json")
    for name, digest in evidence["plot_input_sha256"].items():
        require(sha(FLUENT / name) == digest, name)
    with (FLUENT / "power_15.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    pairs = {(f"S{i}", s) for i in range(1, 6) for s in ("minus", "nominal", "plus")}
    require(
        len(rows) == 15 and {(r["case"], r["speed"]) for r in rows} == pairs,
        "CFD case and speed grid",
    )
    for row in rows:
        record = evidence["qualified_sources"][row["case"] + "_" + row["speed"]]
        require(
            record["state"] == "qualified"
            and all(record["native_checks"].values())
            and record["files_verified_against_review"],
            record["slot"],
        )
        ratio = float(row["Fluent_W"]) / float(row["target_W"])
        require(
            record["inside_5pct"] == (0.95 <= ratio <= 1.05)
            and record["inside_10pct"] == (0.90 <= ratio <= 1.10)
            and record["inside_10pct"] == (row["inside_10pct"] == "True"),
            record["slot"],
        )
        require(
            float(row["Fluent_W"]) == record["power"]
            and int(row["native_exit"]) == record["native_exit"],
            record["slot"],
        )
    for name in evidence["selected"]:
        mesh = get(ROOT / "validation/mesh" / (name + ".json"))
        require(
            mesh["orthogonality"]["static_qualified"]
            and mesh["orthogonality"]["cells"] == mesh["mesh"]["tetrahedra"],
            name,
        )
        for kind in ("fluid", "rotor"):
            require((CAD / f"{name}_{kind}_mm.step").is_file(), name)

    from experiments.analysis.runtime import run as timing
    from experiments.controlled.steady import run as steady
    from experiments.controlled.transport import run as transport
    from impellerdiff.paths import CONTROLLED, RESULTS

    with TemporaryDirectory() as folder:
        dest = Path(folder)
        steady(CONTROLLED, dest)
        transport(CONTROLLED, dest)
        timing(RESULTS / "timing", dest)
        for path in dest.glob("*.csv"):
            ref = RESULTS / ("tables" if path.name == "T3_timing.csv" else "controlled") / path.name
            _compare_table(path, ref)
    print(f"Verified {len(entries)} research files, six model sets and 15 CFD records.")
    print("Recomputed Table 3 and Tables S10–S14 for the six controlled experiments.")
    print(
        "Database verified."
        if RAW.exists()
        else "Optional database absent. Use fetch-data for training and benchmark replay."
    )
