"""Rescore submitted slots with a direct Np model unavailable to generators."""

import numpy as np
import pandas as pd

from impellerdiff.forward import FEATURES, as_features, load_data, new_tree
from impellerdiff.inverse import encode
from impellerdiff.paths import SEEDS, SPLITS
from impellerdiff.physics import log_pi


def main(results, ablation):
    frame = load_data()
    split = pd.read_csv(SPLITS / "assignments.csv")
    np.testing.assert_array_equal(frame.mixer_id, split.mixer_id)
    x = as_features(frame[FEATURES])
    rows = []
    for fold in ["primary", *split.filter(like="angle_fold").columns]:
        tr = split[fold] == "train"
        te = split[fold] == "test"
        direct = new_tree(7, 4).fit(x[tr], frame.Np[tr])

        pred = direct.predict(x[te])
        check = pd.read_csv(results / fold / "forward.csv.gz")
        np.testing.assert_allclose(pred, check.direct_XGB, rtol=1e-6)
        metric_keys = ["nominal", "robust", "angle_robust"]
        for path in [ablation / fold / "designs.csv.gz"] + [
            results / fold / (m + ".csv.gz") for m in ["uniform", "search", "cVAE", "MDN", "cINN"]
        ]:
            d = pd.read_csv(path)
            for method, g in d.groupby("method"):
                if method in ("DDOM+A", "unweighted"):
                    continue
                a = g[FEATURES].to_numpy()
                ratios = []
                for rate in (1, 0.99, 1.01):
                    v = a.copy()
                    v[:, -1] *= rate
                    valid = (
                        np.isfinite(v).all(1) & (v[:, -1] >= 1 - 1e-10) & (v[:, -1] <= 100 + 1e-10)
                    )
                    r = np.full(len(v), np.nan)
                    r[valid] = np.exp(log_pi(v[valid], direct.predict(as_features(v[valid])))) / (
                        300000 * g.target_W.to_numpy()[valid]
                    )
                    ratios.append(r)
                ok = (np.asarray(ratios) >= 0.95) & (np.asarray(ratios) <= 1.05)
                angle = (
                    np.ones(len(a), bool)
                    if fold == "primary"
                    else np.minimum(encode(a)[:, 5] * 5, 4.99999) // 1 == int(fold[-1]) - 1
                )
                for seed in SEEDS:
                    ids = g.seed == seed
                    rows.append(
                        [
                            fold,
                            method,
                            seed,
                            ok[0, ids].mean(),
                            ok[:, ids].all(0).mean(),
                            (angle[ids] & ok[:, ids].all(0)).mean(),
                        ]
                    )
    s = pd.DataFrame(rows, columns=["fold", "method", "seed", *metric_keys])
    s.to_csv(results / "secondary_by_seed.csv", index=False)
    s["scheme"] = np.where(s.fold == "primary", "primary", "angle_5fold")
    s.groupby(["scheme", "method"])[metric_keys].mean().to_csv(results / "secondary_summary.csv")
