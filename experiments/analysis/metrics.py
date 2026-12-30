"""Recalculate benchmark metrics and measure generation latency."""

import json
import platform
import time

import numpy as np
import pandas as pd

from impellerdiff import forward as fw
from impellerdiff.paths import ABLATION as A
from impellerdiff.paths import BASELINES as X
from impellerdiff.paths import (
    CAD,
    FLUENT,
    FOLDS,
    MODELS,
    RAW,
    RESULTS,
    SPLITS,
    get,
    require,
)
from impellerdiff.paths import SEEDS as seeds


def read(q, **kw):
    return pd.read_csv(q, float_precision="round_trip", **kw)


def save(d, n, x):
    x.to_csv(d / (n + ".csv"), index=False, encoding="utf-8-sig", lineterminator="\n")


def tables(dest, *, check_source=True):
    """Aggregate archived predictions, with an optional audit against raw CFD labels."""
    from sklearn.metrics import r2_score

    from impellerdiff.integrity import check_tables

    raw = fw.load_data(RAW) if check_source else None
    split = read(SPLITS / "assignments.csv")
    require(len(split) == 99701 and len(read(SPLITS / "exclusions.csv")) == 299, "split sizes")
    require(split.mixer_id.is_unique and split.geometry_id.is_unique, "duplicate assignment")
    if raw is not None:
        np.testing.assert_array_equal(raw.mixer_id, split.mixer_id)
        require(
            not raw.duplicated(["T/D", "H/T", "T/C", "D/W", "E/W", "theta"]).any(),
            "duplicate geometry",
        )
    else:
        print("Using archived predictions. Run 'tables' to audit the source database as well.")
    np.testing.assert_array_equal(
        (split[FOLDS[1:]] == "test").sum(axis=1), split.primary.eq("train").astype(int)
    )
    counts = split[FOLDS].apply(pd.Series.value_counts).fillna(0).astype(int).T
    save(dest, "T1_splits", counts.rename_axis("fold").reset_index())
    scores = []
    forwards = []
    angles = []
    tests = 0
    for fold in FOLDS:
        test = split[fold].eq("test")
        if fold != "primary":
            require(split.loc[~split.primary.eq("train"), fold].eq("outside").all(), fold)
        if fold != "primary" and raw is not None:
            t = int(fold[-1]) - 1
            u = raw.theta * 3 / np.pi
            np.testing.assert_array_equal(
                split.primary.eq("train") & (np.minimum((5 * u).astype(int), 4) == t), test
            )
            idx = split[fold].isin(["train", "val", "cal"])
            require(
                ((u[idx] < (t / 5 - 0.02)) | (u[idx] > ((t + 1) / 5 + 0.02))).all(), "angle buffer"
            )
        z = read(X / fold / "forward.csv.gz")
        np.testing.assert_array_equal(z.id, split.mixer_id[test])
        if raw is not None:
            np.testing.assert_allclose(z.Np, raw.Np[test], rtol=1e-10)
            np.testing.assert_allclose(
                z.W, raw.Np[test] * raw.Re[test] ** 3 * raw["T/D"][test] / 300000, rtol=1e-10
            )
        for method in ["trend", "trend_XGB", "MLP", "direct_XGB"]:
            pw = z.W * z[method] / z.Np
            forwards.append(
                dict(
                    fold=fold,
                    model=method,
                    MAE_W=abs(z.W - pw).mean(),
                    R2_W=r2_score(z.W, pw),
                    MAE_Np=abs(z.Np - z[method]).mean(),
                    R2_Np=r2_score(z.Np, z[method]),
                )
            )
        targets = read(A / fold / "targets.csv").target_W.to_numpy()
        df = read(A / fold / "designs.csv.gz")
        parts = dict(list(df.groupby("method")))
        for method in ["uniform", "search", "MDN", "cINN", "cVAE"]:
            parts[method] = read(X / fold / (method + ".csv.gz"))
        parts["unweighted"] = read(A / fold / "unweighted_scores.csv.gz")
        require(
            set(parts)
            == {
                "DDOM",
                "DDOM+A",
                "DDOM+B",
                "DDOM+A+B",
                "uniform",
                "search",
                "MDN",
                "cINN",
                "cVAE",
                "unweighted",
            },
            f"{fold}: unexpected method set",
        )
        for method, g in parts.items():
            require(
                len(g) == 10240 and not g.duplicated(["target_id", "seed", "slot"]).any(), method
            )
            require(
                sorted(g.seed.unique()) == seeds
                and set(g.target_id) == set(range(32))
                and set(g.slot) == set(range(32)),
                method,
            )
            tests += len(g)
            if method != "unweighted":
                np.testing.assert_allclose(g.target_W, targets[g.target_id], rtol=1e-11)
                hit = g[["nom_ratio", "minus_ratio", "plus_ratio"]].apply(
                    lambda s: s.between(0.95, 1.05)
                )
                np.testing.assert_array_equal(hit.all(axis=1), g.robust)
                np.testing.assert_array_equal(hit.nom_ratio, g.nominal)
                np.testing.assert_allclose(abs(g.nom_ratio - 1), g.abs_rel, atol=1.0e-13)
                inband = (
                    (np.minimum((g.theta * 15 / np.pi).astype(int), 4) == int(fold[-1]) - 1)
                    if fold != "primary"
                    else True
                )
                np.testing.assert_array_equal(g.robust & inband, g.angle_robust)
                if method == "DDOM+A+B" and fold != "primary":
                    angles.append(
                        [
                            fold,
                            len(g),
                            100 * g.robust.mean(),
                            int(inband.sum()),
                            int(g.angle_robust.sum()),
                            forwards[-3]["MAE_W"],
                        ]
                    )
            for seed, row in g.groupby("seed"):
                scores.append(
                    [
                        fold,
                        method,
                        seed,
                        100 * row.nominal.mean(),
                        100 * row.robust.mean(),
                        100 * row.abs_rel.mean() if "abs_rel" in row else np.nan,
                        100 * row.angle_robust.mean()
                        if "angle_robust" in row and fold != "primary"
                        else np.nan,
                    ]
                )

    def scheme(frame):
        return np.where(frame.fold.eq("primary"), "primary", "angle_5fold")

    f = pd.DataFrame(forwards)
    f = f.groupby([scheme(f), "model"])[["MAE_W", "R2_W", "MAE_Np", "R2_Np"]].mean()
    ref = read(X / "forward_summary.csv").set_index(["scheme", "model"])
    np.testing.assert_allclose(f, ref.loc[f.index, f.columns], atol=1e-10)
    save(dest, "T2_forward", f.rename_axis(["scheme", "model"]).reset_index())
    z = pd.DataFrame(
        scores, columns=["fold", "method", "seed", "nominal", "robust", "abs_rel", "angle_robust"]
    )
    z["scheme"] = scheme(z)
    s = z.groupby(["scheme", "method", "seed"])[
        ["nominal", "robust", "abs_rel", "angle_robust"]
    ].mean()
    reported = read(X / "inverse_by_seed.csv")
    r = (
        reported.groupby([scheme(reported), "method", "seed"])[
            ["nominal", "robust", "abs_rel", "angle_robust"]
        ].mean()
        * 100
    )
    np.testing.assert_allclose(s.loc[r.index, r.columns[:3]], r.iloc[:, :3], atol=1e-9)
    np.testing.assert_allclose(
        s.loc["angle_5fold"].loc[r.loc["angle_5fold"].index], r.loc["angle_5fold"], atol=1e-9
    )
    ab = (
        read(A / "per_sampling_seed.csv")
        .replace({"scheme": {"angle_cv": "angle_5fold"}})
        .set_index(["scheme", "method", "seed"])
    )
    np.testing.assert_allclose(s.loc[ab.index, ab.columns], ab, atol=1e-9, equal_nan=True)
    save(dest, "by_seed_pct", s.reset_index())
    summary = s.groupby(level=[0, 1]).agg(["mean", "std"])
    summary.columns = ["_".join(c) + "_pct" for c in summary.columns]
    summary = summary.reset_index()
    summary["slots"] = np.where(summary.scheme == "primary", 10240, 51200)
    summary["robust_hits"] = np.rint(summary.robust_mean_pct * summary.slots / 100).astype(int)
    summary["method_label"] = summary.method.replace(
        {
            "DDOM": "Joint DDOM",
            "DDOM+A": "FGD (inherited Re)",
            "DDOM+B": "DDOM + PSG",
            "DDOM+A+B": "ImpellerDiff",
            "uniform": "Uniform + PSG",
            "search": "Joint search",
            "MDN": "MDN + PSG",
            "cVAE": "cVAE + PSG",
            "cINN": "cINN + PSG",
        }
    )
    save(dest, "T2_inverse", summary[~summary.method.isin(["DDOM+A", "unweighted"])])
    save(dest, "T4_factorial", summary[summary.method.str.startswith("DDOM")])
    w = s.robust.unstack("method")
    w["gain_pp"] = w["DDOM+A+B"] - w.unweighted
    weight = w[["unweighted", "DDOM+A+B", "gain_pp"]].groupby(level=0).agg(["mean", "std"])
    weight.columns = ["_".join(c) for c in weight.columns]
    weight = weight.reset_index()
    weight["slots"] = np.where(weight.scheme == "primary", 10240, 51200)
    weight["gain_count"] = np.rint(weight.gain_pp_mean * weight.slots / 100).astype(int)
    save(dest, "T4_weight", weight)
    t5 = pd.DataFrame(
        angles, columns=["fold", "submitted", "robust_pct", "in_band", "in_band_robust", "MAE_W"]
    )
    control = read(RESULTS / "mechanisms/angles.csv")
    np.testing.assert_array_equal(
        t5[["submitted", "in_band", "in_band_robust"]], control[["slots", "inside", "both"]]
    )
    np.testing.assert_allclose(t5.MAE_W, control.MAE_W)
    t5.loc[len(t5)] = [
        "five-fold",
        int(t5.submitted.sum()),
        t5.robust_pct.mean(),
        int(t5.in_band.sum()),
        int(t5.in_band_robust.sum()),
        t5.MAE_W.mean(),
    ]
    save(dest, "T5_heldout_angle", t5)
    from experiments.analysis.runtime import run as replay_timing
    from experiments.controlled.study import run as controlled

    replay_timing(RESULTS / "timing", dest)
    controlled(dest)
    cf = validate_flow(dest)
    require(tests == 614400, f"Unexpected number of evaluation rows: {tests}")
    check_tables(dest, full=True)
    print(
        summary.loc[
            summary.method == "DDOM+A+B", ["scheme", "robust_mean_pct", "robust_std_pct"]
        ].to_string(index=False)
    )
    print(f"PASS | {tests:,} method slots | {power_summary(cf)}")


def models(dest):
    import torch

    from experiments.baselines.models import Distribution, net
    from impellerdiff.diffusion import Denoiser

    torch.set_num_threads(1)
    rows = []
    frame = fw.load_data(RAW)
    a = read(SPLITS / "assignments.csv")
    for fold in FOLDS:
        f = MODELS / fold
        model = fw.load_predictor(f)
        y = model.predict(frame.loc[a[fold].eq("test"), fw.FEATURES])
        saved = read(X / fold / "forward.csv.gz")
        np.testing.assert_allclose(y, saved.trend_XGB, rtol=1e-7)
        for kind, dim in [("geometry", 6), ("joint", 7), ("unweighted", 6)]:
            q = torch.load(f / (kind + ".pt"), weights_only=True, map_location="cpu")
            d = Denoiser(dim)
            d.load_state_dict(q["state_dict"], strict=True)
            meta = get(f / (kind + ".training.json"))
            require(
                min(x["validation_eps_mse"] for x in meta["chronological_validation"])
                == meta["best_validation_eps_mse"],
                kind,
            )
            rows.append(
                [fold, kind, meta["best_step"], len(y), float(np.max(abs(y - saved.trend_XGB)))]
            )
        for kind in ["MDN", "cINN", "cVAE"]:
            with torch.serialization.safe_globals(
                [np._core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]
            ):
                q = torch.load(
                    MODELS / fold / (kind + ".pt"), weights_only=True, map_location="cpu"
                )
            net(1, 1).load_state_dict(q["gate"], strict=True)
            for atom, (num, state) in q["branches"].items():
                Distribution(kind, 5 if atom else 6, num).load_state_dict(state, strict=True)
    save(
        dest,
        "model_checks",
        pd.DataFrame(
            rows, columns=["fold", "network", "best_step", "heldout", "max_Np_difference"]
        ),
    )
    print("PASS | 6 trend-residual predictors | 18 diffusion networks | 18 conditional baselines")


def timing_smoke(dest):
    timing(dest, smoke=True)


def timing(dest, smoke=False):
    """Measure model latency on one CPU thread."""
    import threadpoolctl
    import torch

    from impellerdiff.diffusion import sample_diffusion
    from impellerdiff.inverse import LocalModel, Scenario, continuous
    from impellerdiff.physics import PhysicsGenerator

    torch.set_num_threads(1)
    frame = fw.load_data(RAW)
    m = fw.load_predictor(MODELS / "primary")
    m.tree.set_params(n_jobs=1)
    roles = read(SPLITS / "assignments.csv").primary
    split = {k: np.flatnonzero(roles == k) for k in ("train", "val", "cal", "test")}
    search = LocalModel(frame, split, m)
    solver = PhysicsGenerator(m, get(MODELS / "primary/calibration.json"))
    scen = Scenario(0.3, 1000, 1)
    targets = read(A / "primary/targets.csv").target_W.to_numpy()

    def generate(ts, seed):
        c = np.log(300000 * np.repeat(ts, 32))
        g = sample_diffusion(MODELS / "primary/geometry.pt", c, len(c), seed, device="cpu")
        return solver.solve_geometry(g, c, seed + 1)["raw"]

    def joint(ts, seed):
        return [x for t in ts for x in continuous(search, t, scen, 32, seed)["proposals"]]

    rows = []
    with threadpoolctl.threadpool_limits(limits=1):
        funcs = [("Joint search", joint), ("ImpellerDiff", generate)]
        for _, fn in funcs:
            fn(targets[:1], seeds[0])
        ss = seeds[:1] if smoke else seeds
        ts = targets[:1] if smoke else targets
        for rep in range(1 if smoke else 3):
            for name, fn in funcs[:: (-1 if rep % 2 else 1)]:
                start = time.perf_counter_ns()
                n = sum(len(fn(ts, seed)) for seed in ss)
                elapsed = (time.perf_counter_ns() - start) / 1e9
                require(n == len(ss) * len(ts) * 32, name)
                rows.append([name, "batch", rep, -1, -1, n, elapsed])
            for seed in ss:
                for j, t in enumerate(ts):
                    for name, fn in funcs[:: (-1 if (rep + j) % 2 else 1)]:
                        start = time.perf_counter_ns()
                        n = len(fn([t], seed))
                        elapsed = (time.perf_counter_ns() - start) / 1e9
                        require(n == 32, name)
                        rows.append([name, "single", rep, seed, j, n, elapsed])
        (dest / "threads.json").write_text(
            json.dumps(
                {
                    "system": platform.platform(),
                    "processor": platform.processor(),
                    "smoke_only": smoke,
                    "pools": threadpoolctl.threadpool_info(),
                },
                indent=2,
            ),
            encoding="utf8",
        )
    obs = pd.DataFrame(
        rows, columns=["method", "task", "rep", "seed", "target_index", "designs", "seconds"]
    )
    save(dest, "measurements", obs)
    z = obs.groupby(["task", "method"]).seconds.median().unstack()
    z["saving_pct"] = 100 * (1 - z.ImpellerDiff / z["Joint search"])
    save(dest, "medians_seconds", z.reset_index())
    print("SMOKE ONLY" if smoke else "Median time in seconds", z)


def validate_flow(dest):
    from experiments.validation.torque import check_histories

    cf = read(FLUENT / "power_15.csv")
    hist = read(FLUENT / "torque_history.csv")
    require(len(cf) == 15 and cf.qualified.all() and len(hist) == 982, "CFD count")
    require(
        not cf.duplicated(["case", "speed"]).any() and cf.groupby("case").size().eq(3).all(),
        "CFD ids",
    )
    g = read(CAD / "case_parameters.csv").set_index("case")
    for _, v in cf.iterrows():
        h = hist[(hist.case == v.case) & (hist.speed == v.speed)]
        np.testing.assert_array_equal(h.step, np.arange(200, v.iteration + 1, 200))
        orig = g.loc[v.case]
        np.testing.assert_allclose(v.rpm, orig.rpm * v.factor, rtol=1e-10)
        np.testing.assert_allclose(v.Re, orig.Re * v.factor, rtol=1e-10)
        np.testing.assert_allclose(h.imbalance_pct.iloc[-1], v.imbalance_pct, atol=1e-9)
        require(v.continuity < 1e-4 and v.imbalance_pct < 2, "Continuity or torque imbalance")
        require(v.target_W == orig.target_W, "Target mismatch")
        require(
            (v.seed, v.target_id, v.design_slot) == (orig.seed, orig.target_id, orig.slot),
            "candidate",
        )
        p = 2 * np.pi * (v.rpm / 60) * h.rotor_mNm.iloc[-1] / 1000
        np.testing.assert_allclose(
            [p, v.Np * 1000 * (v.rpm / 60) ** 3 * (orig.D_mm / 1000) ** 5], v.Fluent_W, rtol=1e-8
        )
        np.testing.assert_allclose(
            orig[{"minus": "minus_ratio", "nominal": "nom_ratio", "plus": "plus_ratio"}[v.speed]]
            * v.target_W,
            v.predicted_W,
            rtol=1e-8,
        )
    check_histories(cf, hist, dest)
    ratio = cf.Fluent_W / cf.target_W
    np.testing.assert_allclose(100 * (ratio - 1), cf.Fluent_pct, atol=1e-9)
    cf["inside_5pct"] = ratio.between(0.95, 1.05)
    np.testing.assert_array_equal(ratio.between(0.90, 1.10), cf.inside_10pct)
    require(cf.Re.between(1, 100).all(), "CFD speeds outside the design domain")
    save(dest, "Fig4_Fluent", cf)
    return cf


def power_summary(cf):
    """Keep numerical qualification, design tolerance and plot annotations separate."""
    nominal = cf[cf.speed == "nominal"]
    robust = cf.groupby("case").inside_5pct.all()
    return (
        f"Fluent: {cf.qualified.sum()}/{len(cf)} numerically qualified. "
        f"Within ±5%: {nominal.inside_5pct.sum()}/{len(nominal)} at nominal speed, "
        f"{cf.inside_5pct.sum()}/{len(cf)} points, "
        f"{robust.sum()}/{len(robust)} designs at all three speeds. "
        f"Nominal deviations: {nominal.Fluent_pct.min():+.2f}% to "
        f"{nominal.Fluent_pct.max():+.2f}%. "
        f"Figure 4g (±10% reference band): {cf.inside_10pct.sum()}/{len(cf)} points."
    )
