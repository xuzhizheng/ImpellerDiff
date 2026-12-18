"""Evaluate the feasible-mass identity for the training geometries."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from impellerdiff import physics as ph
from impellerdiff.forward import load_data
from impellerdiff.paths import ABLATION, MODELS, RAW, ROOT, sha
from impellerdiff.paths import SPLITS as sp

r = MODELS / "primary"


def verify(folder):
    meta = json.loads((sp / "manifest.json").read_text("utf8"))
    assert sha(RAW) == meta["raw_sha256"]
    assert sha(sp / "assignments.csv") == meta["outputs"]["assignments.csv"]
    data = load_data()
    a = pd.read_csv(sp / "assignments.csv")
    np.testing.assert_array_equal(data.mixer_id, a.mixer_id)
    tr = data.loc[a.primary.to_numpy() == "train"]
    assert len(tr) == 69791
    raw = tr[ph.FEATURES].to_numpy(float)
    x = ph.encode(raw)[:, :6]
    cal = json.loads((r / "calibration.json").read_text())
    q = cal["proxy_calibration_log_error_q90"]
    trend = ph.Trend(json.loads((r / "predictor.json").read_text())["coefficients"])
    grid = np.vstack([trend.grid(x[k : k + 1024]) for k in range(0, len(x), 1024)])
    targets = pd.read_csv(
        ABLATION / "primary/targets.csv", float_precision="round_trip"
    ).target_W.to_numpy()
    edges = np.linspace(*np.quantile(ph.log_pi(raw, tr.Np.to_numpy()), [0.01, 0.99]), 33)
    cs = (edges[:-1] + edges[1:]) / 2
    np.testing.assert_allclose(targets, np.exp(cs) / 300000, rtol=1e-12, atol=0)

    def masses(grid, c):
        return np.concatenate(
            [
                ph.band_segments(grid[j : j + 1024], c[j : j + 1024], q)[2].sum(1)
                for j in range(0, len(c), 1024)
            ]
        )

    rows = []
    for j, (c, t) in enumerate(zip(cs, targets)):
        M = masses(grid, np.full(len(grid), c))
        M = M[M > 0]
        assert len(M) > 0 and M.max() <= 1 + 1e-12
        U = M.mean()
        W = (M / M.sum() * M).sum()
        gain = M.var() / U
        assert abs((W - U) - gain) < 1e-13
        rows.append(
            [j + 1, 1 + j // 8, t, len(M), 99 * U, 99 * W, 100 * (W / U - 1), abs(W - U - gain)]
        )
    df = pd.DataFrame(
        rows,
        columns=[
            "target_index",
            "group",
            "target_W",
            "n_positive",
            "width_U",
            "width_W",
            "relative_gain_percent",
            "mass_identity_abs_error",
        ],
    )
    df.to_csv(folder / "theory_check_32.csv", index=False)
    print(df.groupby("group")[["width_U", "width_W", "relative_gain_percent"]].mean().to_string())
    print(
        df[["n_positive", "relative_gain_percent", "mass_identity_abs_error"]]
        .agg(["min", "max"])
        .to_string()
    )
    lo, hi = cal["log_pi_training_range"]
    C = np.random.default_rng(ph.SEED).uniform(lo, hi, 2 * len(grid))
    M = masses(np.repeat(grid, 2, axis=0), C)
    mask = M > 0
    C, M = C[mask], M[mask]
    assert len(M) == cal["retained_pairs"]
    bins = np.minimum(63, ((C - lo) / (hi - lo) * 64).astype(int))
    C32 = C.astype(np.float32)
    k = np.clip(
        np.searchsorted(np.linspace(float(C32.min()), float(C32.max()), 33), C32, side="right") - 1,
        0,
        31,
    )
    we = M / (np.bincount(bins, weights=M) / np.maximum(1, np.bincount(bins)))[bins]
    for ar, key in [(M, "training_mass_quantiles"), (we, "normalized_weight_quantiles")]:
        np.testing.assert_allclose(
            np.quantile(ar, [0, 0.1, 0.5, 0.9, 1]), cal[key], rtol=1e-8, atol=1e-12
        )
    summary = df.groupby("group")[["width_U", "width_W"]].mean()
    summary["gain_percent"] = 100 * (summary.width_W / summary.width_U - 1)
    summary.to_csv(folder / "theory_check_groups.csv")
    print(summary)
    cells = np.unique(np.c_[bins, k], axis=0, return_inverse=True)[1].reshape(-1)
    err = []
    for j in np.unique(cells):
        m = M[cells == j]
        w = we[cells == j] / np.bincount(k)[k[cells == j]]
        err.append(abs(np.average(m, weights=w) - m.mean() - m.var() / m.mean()))
    assert max(err) < 1e-13
    print(len(M), len(err), max(err))
    audit = {
        "input_sha256": {
            p.name: sha(p)
            for p in [
                RAW,
                sp / "assignments.csv",
                r / "calibration.json",
                r / "predictor.json",
                ABLATION / "primary/targets.csv",
                Path(ph.__file__),
                ROOT / "impellerdiff/diffusion.py",
            ]
        },
        "training_geometries": len(grid),
        "targets": len(cs),
        "retained_pairs": len(M),
        "nonempty_bin_intersections": len(err),
        "max_mass_identity_error": float(df.mass_identity_abs_error.max()),
        "max_cell_error": float(max(err)),
    }
    (folder / "verification.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
