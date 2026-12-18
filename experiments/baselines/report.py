"""Aggregate the forward and inverse comparisons by fold and sampling seed."""

import hashlib
import json

import numpy as np
import pandas as pd

from impellerdiff.paths import SEEDS


def summarize(results, ablation):
    folds = ["primary"] + [f"angle_fold_{k}" for k in range(1, 6)]
    diffusion_methods = ["DDOM", "DDOM+B", "DDOM+A+B"]
    baselines = ["uniform", "search", "cVAE", "MDN", "cINN"]
    metrics = ["nominal", "robust", "abs_rel", "angle_robust"]
    rows = []
    seeds = []
    forward = []
    hashes = {}
    for fold in folds:
        fd = results / fold
        old = ablation / fold / "designs.csv.gz"
        hashes[str(old.relative_to(ablation))] = hashlib.sha256(old.read_bytes()).hexdigest()
        archived = pd.read_csv(old)
        allrows = pd.concat(
            [archived[archived.method.isin(diffusion_methods)]]
            + [pd.read_csv(fd / (m + ".csv.gz")) for m in baselines],
            ignore_index=True,
        )
        assert not allrows.duplicated(["method", "target_id", "seed", "slot"]).any()
        ref = allrows[allrows.method == "DDOM+A+B"].sort_values(["target_id", "seed", "slot"])
        for method, g in allrows.groupby("method"):
            assert len(g) == 10240 and set(g.seed) == set(SEEDS)
            np.testing.assert_allclose(
                g.sort_values(["target_id", "seed", "slot"]).target_W, ref.target_W, rtol=1e-13
            )
            s = g.groupby("seed")[metrics].mean().reset_index().assign(fold=fold, method=method)
            seeds.append(s)
            rows.append(
                dict(
                    fold=fold,
                    method=method,
                    slots=len(g),
                    submitted=g.Re.notna().sum(),
                    hits=g.robust.sum(),
                    angle_hits=g.angle_robust.sum(),
                    online_proxy_calls=g.calls.sum()
                    if method in baselines
                    else (0 if method == "DDOM" else 2 * len(g)),
                    **g[metrics].mean().to_dict(),
                )
            )
        fm = pd.read_csv(fd / "forward_metrics.csv")
        check = pd.read_csv(ablation / "forward_checks.csv").set_index("fold").loc[fold]
        np.testing.assert_allclose(fm[fm.model == "trend_XGB"].MAE_W, check.MAE_W)
        forward.append(fm.assign(fold=fold))
    frame = pd.DataFrame(rows)
    frame.to_csv(results / "inverse_by_fold.csv", index=False)
    s = pd.concat(seeds)
    s.to_csv(results / "inverse_by_seed.csv", index=False)
    s["scheme"] = np.where(s.fold == "primary", "primary", "angle_5fold")
    summary = (
        s.groupby(["scheme", "method", "seed"])[metrics]
        .mean()
        .groupby(level=[0, 1])
        .agg(["mean", "std"])
    )
    summary.to_csv(results / "inverse_summary.csv")
    f = pd.concat(forward)
    f.to_csv(results / "forward_by_fold.csv", index=False)
    f["scheme"] = np.where(f.fold == "primary", "primary", "angle_5fold")
    means = (
        f.groupby(["scheme", "model"])[["MAE_W", "R2_W", "MAE_Np", "R2_Np"]].mean().reset_index()
    )
    means.to_csv(results / "forward_summary.csv", index=False)
    (results / "design_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
