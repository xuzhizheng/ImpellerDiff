"""Train and evaluate the four factorial variants on the frozen geometry splits."""

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import r2_score

from impellerdiff.diffusion import fit_diffusion, sample_diffusion
from impellerdiff.forward import (
    DEFAULT_DATA,
    FEATURES,
    Predictor,
    as_features,
    load_data,
    new_tree,
    save_predictor,
    trend_basis,
)
from impellerdiff.inverse import decode, encode
from impellerdiff.paths import SEEDS
from impellerdiff.paths import SPLITS as SPLIT
from impellerdiff.physics import SEED, PhysicsGenerator, log_pi, train_data

SLOTS = 32
W_PER_PI = 1 / 300000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(name, roles, frame, results, models):
    checkpoint = models / name
    checkpoint.mkdir(parents=True, exist_ok=True)
    dest = results / name
    dest.mkdir(parents=True, exist_ok=True)
    parts = {r: np.flatnonzero(roles == r) for r in ("train", "val", "cal", "test")}
    tr, va, te = (parts[r] for r in ("train", "val", "test"))
    raw = frame[FEATURES].to_numpy()
    y = frame.Np.to_numpy()
    c = log_pi(raw, y)
    x = as_features(raw)
    z = encode(raw)
    edges = np.linspace(*np.quantile(c[tr], [0.01, 0.99]), 33)
    targets = (edges[1:] + edges[:-1]) / 2
    pd.DataFrame({"target_W": np.exp(targets) * W_PER_PI}).to_csv(dest / "targets.csv", index=False)
    basis = trend_basis(x[tr])
    response = np.log(y[tr] * x[tr, -1])
    beta = np.linalg.lstsq(basis, response, rcond=None)[0]
    # Estimate the trend and residuals independently in each fold.
    model = Predictor(new_tree(7, 4), "smooth_residual", beta)
    model.tree.fit(x[tr], response - basis @ beta)
    save_predictor(model, checkpoint)
    gx, gc, gv, gcv, weights, meta = train_data(frame, parts, model)
    physics = PhysicsGenerator(model, meta)
    (checkpoint / "calibration.json").write_text(json.dumps(meta, indent=2))
    for filename, arrays, w in (
        ("joint", (z[tr], c[tr], z[va], c[va]), None),
        ("geometry", (gx, gc, gv, gcv), weights),
    ):
        path = checkpoint / (filename + ".pt")
        if not path.with_suffix(".training.json").exists():
            fit_diffusion(*arrays, path, weights=w, max_epochs=100, patience=6, seed=SEED)
    pred = model.predict(raw[te])
    power = np.exp(c[te]) * W_PER_PI
    diff = power * (pred / y[te] - 1)
    forward = dict(n=len(te), MAE_W=abs(diff).mean(), R2_W=r2_score(power, power + diff))
    (dest / "forward_test.json").write_text(json.dumps(forward))
    archive = cKDTree(z[te])
    cond = np.repeat(targets, SLOTS)
    target = np.exp(cond)
    records = []
    for seed in SEEDS:
        j = sample_diffusion(checkpoint / "joint.pt", cond, len(cond), seed)
        g = sample_diffusion(checkpoint / "geometry.pt", cond, len(cond), seed)
        designs = {
            "DDOM": decode(j),
            "DDOM+A": decode(np.column_stack([g, j[:, -1]])),
            "DDOM+B": physics.solve_geometry(j[:, :6], cond, seed + 1)["raw"],
            "DDOM+A+B": physics.solve_geometry(g, cond, seed + 1)["raw"],
        }
        for method, a in designs.items():
            ratios = []
            for speed in [1, 0.99, 1.01]:
                v = a.copy()
                v[:, -1] *= speed
                valid = (v[:, -1] >= 1 - 1e-10) & (v[:, -1] <= 100 + 1e-10)
                r = np.exp(log_pi(v, model.predict(v))) / target
                ratios.append(np.where(valid, r, np.nan))
            ratios = np.array(ratios).T
            ok = (ratios >= 0.95) & (ratios <= 1.05)
            robust = ok.all(axis=1)
            gangle = encode(a)[:, 5]
            in_angle = np.ones(len(a), bool)
            if name.startswith("angle"):
                fold = int(name[-1]) - 1
                in_angle = np.minimum((gangle * 5).astype(int), 4) == fold
            dist, idx = archive.query(encode(a))
            replay = np.exp(c[te[idx]]) / target
            res = pd.DataFrame(a, columns=FEATURES)
            res = res.assign(
                method=method,
                seed=seed,
                target_id=np.repeat(np.arange(32), SLOTS),
                slot=np.tile(np.arange(SLOTS), 32),
                target_W=target * W_PER_PI,
                nominal=ok[:, 0],
                robust=robust,
                abs_rel=np.abs(ratios[:, 0] - 1),
                strict=((ratios >= 0.98) & (ratios <= 1.02)).all(axis=1),
                in_angle=in_angle,
                angle_robust=in_angle & robust,
                nearest_id=frame.mixer_id.to_numpy()[te[idx]],
                nearest_distance=dist,
                archive_hit=(replay >= 0.95) & (replay <= 1.05),
            )
            for i, key in enumerate(["nom_ratio", "minus_ratio", "plus_ratio"]):
                res[key] = ratios[:, i]
            records.append(res)
    df = pd.concat(records, ignore_index=True)
    assert df.groupby(["method", "target_id", "seed"]).size().eq(SLOTS).all()
    df.to_csv(dest / "designs.csv.gz", index=False)
    metrics = ["nominal", "robust", "abs_rel", "strict", "in_angle", "angle_robust", "archive_hit"]
    by_target = df.groupby(["method", "target_id"])[metrics].mean()
    by_target.to_csv(dest / "by_target.csv")
    totals = by_target.groupby("method").mean()
    totals["p95_abs_rel"] = df.groupby("method").abs_rel.quantile(0.95)
    totals["robust_count"] = df.groupby("method").robust.sum()
    totals.to_csv(dest / "summary.csv")
    print(name, totals, flush=True)


def main(results, models):
    manifest = json.loads((SPLIT / "manifest.json").read_text())
    assert sha(DEFAULT_DATA) == manifest["raw_sha256"]
    assert sha(SPLIT / "assignments.csv") == manifest["outputs"]["assignments.csv"]
    f = load_data()
    a = pd.read_csv(SPLIT / "assignments.csv")
    np.testing.assert_array_equal(f.mixer_id, a.mixer_id)
    for k in ["primary", *a.filter(like="angle_fold").columns]:
        if not (results / k / "summary.csv").exists():
            run(k, a[k].to_numpy(), f, results, models)
