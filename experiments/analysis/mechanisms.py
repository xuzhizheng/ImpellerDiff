import json
import math

import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

from impellerdiff.diffusion import sample_diffusion
from impellerdiff.forward import DEFAULT_DATA, FEATURES, load_data, load_predictor
from impellerdiff.inverse import encode
from impellerdiff.paths import SEEDS, sha
from impellerdiff.paths import SPLITS as SPLIT
from impellerdiff.physics import PhysicsGenerator, log_pi

matplotlib.use("Agg")


def analyze(output, models, ablation):
    rng = np.random.default_rng(61207)
    a = pd.read_csv(SPLIT / "assignments.csv")
    m = json.loads((SPLIT / "manifest.json").read_text())
    assert (
        sha(DEFAULT_DATA) == m["raw_sha256"]
        and sha(SPLIT / "assignments.csv") == m["outputs"]["assignments.csv"]
    )
    f = load_data()
    np.testing.assert_array_equal(f.mixer_id, a.mixer_id)
    X = f[FEATURES].to_numpy()
    y = f.Np.to_numpy()
    groups = [[0], [1], [2], [3, 4], [5], [6], [7]]
    names = ["T/D", "H/T", "T/C", "D/W", "E/W", "θ", "Re"]
    imp = []
    angular = []
    stages = []
    masses = []
    distributions = []
    attribution = []
    ale = []
    elastic = []
    failures = []

    def save(rows, cols, name):
        t = pd.DataFrame(rows, columns=cols.split())
        t.to_csv(output / (name + ".csv"), index=False)
        return t

    def bands(re):
        return np.digitize(re, [10, 50])

    for fold in ["primary", *[f"angle_fold_{i}" for i in range(1, 6)]]:
        folder = models / fold
        model = load_predictor(folder)
        te = np.flatnonzero(a[fold] == "test")
        tr = np.flatnonzero(a[fold] == "train")
        u = X[te]
        base = model.predict(u)
        b = bands(u[:, -1])
        tree = cKDTree(encode(X[tr])[:, :6])
        for bi in range(3):
            ids = np.where(b == bi)[0]
            h = u[ids]
            truth = y[te[ids]]
            for j, cols in enumerate(groups):
                for rep in range(5):
                    w = h.copy()
                    w[:, cols] = h[rng.permutation(len(h))][:, cols]
                    imp.append(
                        [
                            fold,
                            bi,
                            names[j],
                            rep,
                            np.mean(abs(model.predict(w) - truth) - abs(base[ids] - truth)),
                        ]
                    )
        if fold == "primary":
            # Exact interventional Shapley over seven feature groups for a fixed empirical background.
            xx = u[rng.choice(len(u), 128, replace=False)]
            bg = X[rng.choice(tr, 32, replace=False)]
            vals = []
            for mask in range(128):
                hybrid = np.broadcast_to(bg, (len(xx), *bg.shape)).copy()
                for j, cols in enumerate(groups):
                    if mask >> j & 1:
                        hybrid[:, :, cols] = xx[:, None, cols]
                vals.append(model.predict(hybrid.reshape(-1, 8)).reshape(len(xx), -1).mean(1))
            phi = np.zeros((len(xx), 7))
            for j in range(7):
                for mask in range(128):
                    if not mask >> j & 1:
                        phi[:, j] += (vals[mask | 1 << j] - vals[mask]) / (
                            7 * math.comb(6, mask.bit_count())
                        )
                attribution.extend(
                    [[i, names[j], v, xx[i, groups[j][0]]] for i, v in enumerate(phi[:, j])]
                )
            np.testing.assert_allclose(phi.sum(1) + vals[0], model.predict(xx), rtol=1e-6)
            for bi in range(3):
                for j, cols in enumerate(groups[:-1]):
                    h = u[b == bi]
                    edges = np.unique(np.quantile(h[:, cols[0]], np.linspace(0, 1, 11)))
                    idx = np.clip(
                        np.searchsorted(edges, h[:, cols[0]], side="right") - 1, 0, len(edges) - 2
                    )
                    hi = h.copy()
                    lo = h.copy()
                    hi[:, cols] = edges[idx + 1, None]
                    lo[:, cols] = edges[idx, None]
                    delta = np.log(model.predict(hi) / model.predict(lo))
                    steps = np.bincount(idx, weights=delta) / np.bincount(idx)
                    mid = steps.cumsum() - steps / 2
                    mid -= np.average(mid, weights=np.bincount(idx))
                    ale.extend(
                        [[bi, names[j], v, w] for v, w in zip((edges[1:] + edges[:-1]) / 2, mid)]
                    )
            use = (u[:, -1] * 0.99 >= 1) & (u[:, -1] * 1.01 <= 100)
            h = u[use]
            lo = h.copy()
            hi = h.copy()
            lo[:, -1] *= 0.99
            hi[:, -1] *= 1.01
            s = 3 + np.log(model.predict(hi) / model.predict(lo)) / np.log(1.01 / 0.99)
            elastic.extend(zip(h[:, -1], s))
        rows = pd.read_csv(ablation / fold / "designs.csv.gz")
        full = rows[rows.method == "DDOM+A+B"]
        if fold != "primary":
            mask = full.in_angle
            ang = encode(full[FEATURES].to_numpy())[:, :6]
            dist = tree.query(ang)[0]
            p = y[te] * u[:, 0] * u[:, -1] ** 3 / 300000
            angular.append(
                [
                    fold,
                    len(full),
                    mask.sum(),
                    full.angle_robust.sum(),
                    dist[mask].mean(),
                    dist[~mask].mean(),
                    np.mean(abs(p * (base / y[te] - 1))),
                ]
            )
        cal = json.loads((folder / "calibration.json").read_text())
        gen = PhysicsGenerator(model, cal)

        # Record the speed before the local correction for Table S4.
        class Tap:
            def predict(self, raw):
                if self.first is None:
                    self.first = raw.copy()
                return model.predict(raw)

        tap = Tap()
        gen.model = tap
        cc = log_pi(X[tr], y[tr])
        edges = np.linspace(*np.quantile(cc, [0.01, 0.99]), 33)
        cond = np.repeat((edges[1:] + edges[:-1]) / 2, 32)
        for seed in SEEDS:
            rr = full[full.seed == seed].sort_values(["target_id", "slot"])
            for variant in ["weighted", "unweighted"]:
                g = (
                    encode(rr[FEATURES].to_numpy())[:, :6]
                    if variant == "weighted"
                    else sample_diffusion(folder / "unweighted.pt", cond, len(cond), seed)
                )
                tap.first = None
                out = gen.solve_geometry(g, cond, seed + 1)
                width = out["mass"] * 99
                for band in range(4):
                    sl = slice(band * 256, (band + 1) * 256)
                    masses.append(
                        [fold, seed, variant, band, width[sl].mean(), np.mean(width[sl] == 0)]
                    )
                if variant == "weighted":
                    np.testing.assert_allclose(out["raw"], rr[FEATURES], rtol=1e-7, atol=1e-8)
                    paired_g = g

                    def assess(h):
                        rs = []
                        for fac in [0.99, 1, 1.01]:
                            v = h.copy()
                            v[:, -1] *= fac
                            r = np.exp(log_pi(v, model.predict(v)) - cond)
                            rs.append(
                                np.where(
                                    (v[:, -1] >= 1 - 1e-10) & (v[:, -1] <= 100 + 1e-10), r, np.nan
                                )
                            )
                        rs = np.array(rs)
                        return ((rs >= 0.95) & (rs <= 1.05)).all(0), rs

                    bef, br = assess(tap.first)
                    aft, ar = assess(out["raw"])
                    np.testing.assert_array_equal(aft, rr.robust)
                    original = rows[(rows.method == "DDOM+A") & (rows.seed == seed)].sort_values(
                        ["target_id", "slot"]
                    )
                    stages.append(
                        [
                            fold,
                            seed,
                            len(aft),
                            original.robust.sum(),
                            bef.sum(),
                            aft.sum(),
                            (~bef & aft).sum(),
                            (bef & ~aft).sum(),
                            np.mean(abs(br[1] - 1)),
                            np.mean(abs(ar[1] - 1)),
                        ]
                    )
                    for i in np.where(~aft)[0]:
                        reason = (
                            "Re boundary"
                            if not np.isfinite(ar[:, i]).all()
                            else (
                                "nominal miss"
                                if not 0.95 <= ar[1, i] <= 1.05
                                else "perturbed speed miss"
                            )
                        )
                        failures.append([fold, seed, i // 32, i % 32, reason, *ar[:, i]])
                else:
                    for j in range(6):
                        for band in range(4):
                            sl = slice(band * 256, (band + 1) * 256)
                            distributions.append(
                                [
                                    fold,
                                    seed,
                                    band,
                                    names[j],
                                    wasserstein_distance(g[sl, j], paired_g[sl, j]),
                                    np.mean(paired_g[sl, j] - g[sl, j]),
                                ]
                            )
        print(fold, flush=True)
    save(imp, "fold band feature repeat delta_MAE", "importance")
    save(attribution, "row feature shap_Np input", "shap")
    save(ale, "band feature coordinate logNp_ALE", "ale")
    save(elastic, "Re elasticity", "elasticity")
    save(masses, "fold seed variant band mean_width empty_rate", "width")
    save(distributions, "fold seed band feature W1 mean_shift", "geometry_shift")
    save(
        stages,
        "fold seed n original sampled corrected rescued lost before_error after_error",
        "stages",
    )
    save(angular, "fold slots inside both inside_distance outside_distance MAE_W", "angles")
    save(failures, "fold seed target_id slot reason minus_ratio nominal_ratio plus_ratio", "misses")
