"""Verify the distributed study material using only the Python standard library."""

import ast
import csv

from .data import check_data
from .paths import CAD, FLUENT, FOLDS, MODELS, RAW, ROOT, SPLITS, get, require, sha

FIGURES = {
    "1": "figures/architecture.png",
    "2": "figures/mechanisms.png",
    "3": "figures/cases_fluent.png",
    "S1": "figures/supplement/SI_targets.pdf",
    "S2": "figures/supplement/SI_convergence.pdf",
}


def verify():
    entries = get(ROOT / "checksums.json")
    figures = {path for path in entries if path.startswith("figures/")}
    require(figures == set(FIGURES.values()), "Expected Figures 1–3 and S1–S2 in checksums.json")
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
    print(f"Verified {len(entries)} research files, six model sets and 15 CFD records.")
    print(
        "Database verified."
        if RAW.exists()
        else "Optional database absent. Use fetch-data for training and benchmark replay."
    )
