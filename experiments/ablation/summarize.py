"""Summarize paired targets, audit totals and isolate the training-weight effect."""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.ablation.train import (
    SEED,
    SEEDS,
    SLOTS,
    SPLIT,
    W_PER_PI,
    PhysicsGenerator,
    fit_diffusion,
    load_data,
    log_pi,
    sample_diffusion,
    train_data,
)
from impellerdiff.forward import load_predictor

METHODS = ["DDOM", "DDOM+A", "DDOM+B", "DDOM+A+B"]
folds = ["primary", *[f"angle_fold_{i}" for i in range(1, 6)]]


def weight_ablation(folder, checkpoint, roles, frame):
    model = load_predictor(checkpoint)
    split = {r: np.flatnonzero(roles == r) for r in ("train", "val", "cal", "test")}
    x, c, xv, cv, _, meta = train_data(frame, split, model)
    path = checkpoint / "unweighted.pt"
    if not path.with_suffix(".training.json").exists():
        fit_diffusion(x, c, xv, cv, path, max_epochs=100, patience=6, seed=SEED)
    targets = pd.read_csv(folder / "targets.csv", float_precision="round_trip").target_W.to_numpy()
    cond = np.log(np.repeat(targets, SLOTS) / W_PER_PI)
    phys = PhysicsGenerator(model, meta)
    records = []
    for seed in SEEDS:
        geo = sample_diffusion(path, cond, len(cond), seed)
        raw = phys.solve_geometry(geo, cond, seed + 1)["raw"]
        hits = []
        for ratio in (1, 0.99, 1.01):
            v = raw.copy()
            v[:, -1] *= ratio
            p = np.exp(log_pi(v, model.predict(v)) - cond)
            hits.append(
                (p >= 0.95) & (p <= 1.05) & (v[:, -1] >= 1 - 1e-10) & (v[:, -1] <= 100 + 1e-10)
            )
        records.append(
            pd.DataFrame(
                dict(
                    seed=seed,
                    target_id=np.repeat(np.arange(32), SLOTS),
                    slot=np.tile(np.arange(SLOTS), 32),
                    nominal=hits[0],
                    robust=np.all(hits, axis=0),
                )
            )
        )
    pd.concat(records).to_csv(folder / "unweighted_scores.csv.gz", index=False)


def summarize(results, models):
    a = pd.read_csv(SPLIT / "assignments.csv")
    frame = load_data()
    all_scores, weight_rows, forward_rows = [], [], []
    for fold in folds:
        folder = results / fold
        if not (folder / "unweighted_scores.csv.gz").exists():
            weight_ablation(folder, models / fold, a[fold].to_numpy(), frame)
        df = pd.read_csv(folder / "designs.csv.gz")
        assert len(df) == 4 * 10240 and df.nom_ratio.notna().all()
        assert not df.duplicated(["method", "seed", "target_id", "slot"]).any()
        assert df.groupby(["method", "target_id", "seed"]).size().eq(32).all()
        assert (
            df.robust
            == df[["nom_ratio", "minus_ratio", "plus_ratio"]]
            .apply(lambda s: s.between(0.95, 1.05))
            .all(axis=1)
        ).all()
        all_scores.append(df.assign(fold=fold))
        for label, sub in [
            ("weighted", df[df.method == METHODS[-1]]),
            ("unweighted", pd.read_csv(folder / "unweighted_scores.csv.gz")),
        ]:
            weight_rows.append(
                dict(
                    fold=fold,
                    variant=label,
                    slots=len(sub),
                    nominal=sub.nominal.sum(),
                    robust=sub.robust.sum(),
                )
            )
        forward_rows.append(
            dict(fold=fold, **json.loads((folder / "forward_test.json").read_text()))
        )
    pd.DataFrame(forward_rows).to_csv(results / "forward_checks.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(results / "weight_ablation.csv", index=False)
    scores = pd.concat(all_scores, ignore_index=True)
    scores["scheme"] = np.where(scores.fold == "primary", "primary", "angle_cv")
    scores["band"] = scores.target_id // 8 + 1

    def table(keys):
        return scores.groupby(keys).agg(
            slots=("robust", "size"),
            nominal_hits=("nominal", "sum"),
            robust_hits=("robust", "sum"),
            nominal=("nominal", "mean"),
            robust=("robust", "mean"),
            mean_abs_relative_error=("abs_rel", "mean"),
            p95_error=("abs_rel", lambda v: v.quantile(0.95)),
            all_three_at_2pct=("strict", "mean"),
            archive_hit=("archive_hit", "mean"),
            in_angle=("in_angle", "mean"),
            angle_and_robust=("angle_robust", "mean"),
        )

    table(["scheme", "method"]).to_csv(results / "ablation.csv")
    table(["scheme", "band", "method"]).to_csv(results / "by_band.csv")
    table(["fold", "method"]).to_csv(results / "by_fold.csv")
    target = scores.groupby(["fold", "target_id", "method"]).robust.mean().unstack()
    rng = np.random.default_rng(20261207)
    contrasts = []
    for scheme, fs in [("primary", folds[:1]), ("angle_cv", folds[1:])]:
        panel = np.stack([target.loc[f][METHODS].to_numpy().reshape(4, 8, 4) for f in fs])
        # Resample target ranks within power bands, paired across methods and fixed folds.
        for label, w in [
            ("A_given_B", [0, 0, -1, 1]),
            ("B_given_A", [0, -1, 0, 1]),
            ("interaction", [1, -1, -1, 1]),
        ]:
            effects = (panel @ w).mean(axis=0)
            draws = rng.integers(8, size=(5000, 4, 8))
            boot = effects[np.arange(4)[None, :, None], draws].mean(axis=(1, 2))
            lo, hi = np.quantile(boot, [0.025, 0.975])
            contrasts.append([scheme, label, effects.mean(), lo, hi])
    pd.DataFrame(contrasts, columns=["scheme", "contrast", "delta", "lo95", "hi95"]).to_csv(
        results / "paired_effects.csv", index=False
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, fs, title in zip(
        axes, [folds[:1], folds[1:]], ["Geometry holdout", "Buffered angle folds (mean)"]
    ):
        curves = sum(target.loc[f] for f in fs) / len(fs)
        for method in METHODS:
            ax.plot(curves.index + 1, 100 * curves[method], label=method)
        ax.set(xlabel="Target rank (low to high power)", title=title, ylim=(-2, 103))
    axes[0].set_ylabel("Robust surrogate hits (%)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(results / "robust_by_target.png", dpi=180)
    print(table(["scheme", "method"]).to_string(), flush=True)
