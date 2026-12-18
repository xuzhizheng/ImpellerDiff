"""Fit and evaluate XGBoost predictors of Np on Bibeau's mixer database."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score

from impellerdiff.paths import MODELS, SPLITS
from impellerdiff.paths import RAW as DEFAULT_DATA

FEATURES = ["T/D", "H/T", "T/C", "D/W", "D/W_Hub", "E/W", "theta", "Re"]
INDEPENDENT = [0, 1, 2, 3, 5, 6, 7]
SEED = 20261205


def load_data(path=DEFAULT_DATA):
    raw = pd.read_csv(path, sep="\t", header=None)
    if raw.shape[1] != 19:
        raise ValueError("Expected ID, eight named features and named Np or a failure flag.")
    for i, field in enumerate(FEATURES):
        if not raw.iloc[:, 2 * i + 1].eq(field).all():
            raise ValueError(f"Unexpected column tag at {field}")
    failed = raw.iloc[:, 17].eq("!SIMULATION FAILED!") & raw.iloc[:, 18].isna()
    good = raw.iloc[:, 17].eq("Np") & raw.iloc[:, 18].notna()
    if not (failed | good).all():
        raise ValueError("Unrecognized or missing output")
    frame = raw.iloc[:, 2:17:2].copy()
    frame.columns = FEATURES
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite feature values")
    if not frame["D/W"].equals(frame["D/W_Hub"]):
        raise ValueError("Database violates its equal hub/tip blade width relation")
    frame["Np"] = raw.iloc[:, 18]
    frame["mixer_id"] = raw.iloc[:, 0]
    if frame.mixer_id.duplicated().any():
        raise ValueError("Repeated mixer IDs")
    failed_frame = frame.loc[failed]
    frame = frame.loc[good].reset_index(drop=True)
    if not (np.isfinite(frame["Np"]) & (frame["Np"] > 0) & (frame["Re"] > 0)).all():
        raise ValueError("Nonpositive or nonfinite Np or Re")
    frame.attrs["audit"] = {
        "raw_rows": len(raw),
        "labeled_rows": len(frame),
        "explicit_failure_rows": int(failed.sum()),
        "failed_Re_median": float(failed_frame["Re"].median()) if failed.any() else None,
        "valid_theta_zero": int((frame.theta == 0).sum()),
        "hub_equals_tip_width_rows": len(raw),
        "repeated_labeled_geometries": int(frame[FEATURES[:-1]].duplicated().sum()),
        "labeled_min_max": {
            f: [float(frame[f].min()), float(frame[f].max())] for f in FEATURES + ["Np"]
        },
    }
    return frame


def grouped_split(data):
    # Holding out whole exact geometries also works for files with repeated operating points.
    groups = data.groupby(FEATURES[:-1], sort=True).ngroup().to_numpy()
    permutation = np.random.default_rng(SEED).permutation(np.unique(groups))
    partitions = np.split(permutation, [round(len(permutation) * q) for q in (0.70, 0.80, 0.90)])
    return {
        k: np.flatnonzero(np.isin(groups, chosen))
        for k, chosen in zip(("train", "val", "cal", "test"), partitions)
    }


def read_split(directory=SPLITS):
    with np.load(Path(directory) / "split.npz") as archive:
        return {k: archive[k] for k in archive.files}


def as_features(raw):
    if isinstance(raw, pd.DataFrame):
        raw = raw.loc[:, FEATURES]
    a = np.asarray(raw, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 8 or not np.isfinite(a).all():
        raise ValueError("Expected finite rows in the eight-column FEATURES order")
    if not np.allclose(a[:, 3], a[:, 4], rtol=0.0, atol=1e-8) or np.any(a[:, -1] <= 0):
        raise ValueError("Inputs require D/W = D/W_Hub and Re > 0")
    return a[:, INDEPENDENT]


def trend_basis(x):
    # Reversible smooth trend. Include log(Re) and sqrt(Re) to allow curvature
    # through the transition to inertial flow, with geometry interactions.
    g = x[:, :-1]
    geom = (g - np.array([3, 1.25, 3.5, 4.5, 0.15, 0.52])) / np.array(
        [1, 0.25, 1.5, 1.5, 0.05, 0.52]
    )
    z = np.column_stack((geom, (np.log(x[:, -1]) - 2.3) / 2.3, np.sqrt(x[:, -1]) / 5.0 - 1.0))
    return np.column_stack(
        [np.ones(len(x)), z] + [z[:, i] * z[:, j] for i in range(z.shape[1]) for j in range(i + 1)]
    )


class Predictor:
    def __init__(self, tree, mode, coefficients=None):
        self.tree = tree
        self.mode = mode
        self.coefficients = None if coefficients is None else np.asarray(coefficients)

    def predict(self, raw):
        x = as_features(raw)
        residual = self.tree.predict(x).astype(np.float64)
        if self.mode == "direct":
            return residual
        if self.mode == "scaled":
            return np.exp(residual) / x[:, -1]
        return np.exp(residual + trend_basis(x) @ self.coefficients) / x[:, -1]


def load_predictor(directory=MODELS / "primary"):
    directory = Path(directory)
    metadata = json.loads((directory / "predictor.json").read_text(encoding="utf-8"))
    tree = xgb.XGBRegressor(n_jobs=4)
    tree.load_model(directory / "xgboost.ubj")
    return Predictor(tree, metadata["mode"], metadata["coefficients"])


def scores(actual, predictions):
    return {
        "n": len(actual),
        "MAE_Np": float(mean_absolute_error(actual, predictions)),
        "R2_Np": float(r2_score(actual, predictions)),
    }


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def new_tree(depth, threads):
    return xgb.XGBRegressor(
        n_estimators=900,
        learning_rate=0.055,
        max_depth=depth,
        min_child_weight=8,
        reg_lambda=4,
        random_state=SEED,
        n_jobs=threads,
        tree_method="hist",
        max_bin=512,
        objective="reg:squarederror",
    )


def save_predictor(predictor, directory):
    directory.mkdir(parents=True, exist_ok=True)
    beta = predictor.coefficients
    metadata = {
        "mode": predictor.mode,
        "features": FEATURES,
        "independent_features": [FEATURES[i] for i in INDEPENDENT],
        "coefficients": None if beta is None else beta.tolist(),
        "config": {
            k: v for k, v in predictor.tree.get_params().items() if v is not None and k != "missing"
        },
    }
    predictor.tree.save_model(directory / "xgboost.ubj")
    write_json(directory / "predictor.json", metadata)


def train(path, directory, threads):
    data = load_data(path)
    split = grouped_split(data)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "split.npz", **split)
    tr, val, te = [split[k] for k in ("train", "val", "test")]
    raw = data[FEATURES].to_numpy()
    x = as_features(raw)
    y = data.Np.to_numpy()
    log_scaled = np.log(y[tr] * x[tr, -1])
    basis = trend_basis(x[tr])
    coefficients = np.linalg.lstsq(basis, log_scaled, rcond=None)[0]
    residual = log_scaled - basis @ coefficients
    configs = [("direct", 7), ("scaled", 7), ("smooth_residual", 5), ("smooth_residual", 7)]
    report = {
        "seed": SEED,
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "versions": {
            "python": sys.version,
            "xgboost": xgb.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
        },
        "audit": data.attrs["audit"],
        "split_counts": {k: len(v) for k, v in split.items()},
        "split_protocol": "Random assignment of unique exact geometries, 70/10/10/10; splits index filtered rows in original file order.",
        "selection": "Minimum validation MAE on original Np scale. Test and calibration excluded from selection and fitting.",
        "validation_candidates": [],
    }
    best_mae = np.inf
    for mode, depth in configs:
        train_target = {"direct": y[tr], "scaled": log_scaled, "smooth_residual": residual}[mode]
        tree = new_tree(depth, threads)
        tree.fit(x[tr], train_target)
        beta = coefficients if mode == "smooth_residual" else None
        predictor = Predictor(tree, mode, beta)
        val_scores = scores(y[val], predictor.predict(raw[val]))
        report["validation_candidates"].append(dict(mode=mode, depth=depth, **val_scores))
        print(mode, depth, val_scores, flush=True)
        if mode == "direct":
            save_predictor(predictor, directory / "direct")
        if val_scores["MAE_Np"] < best_mae:
            best_mae = val_scores["MAE_Np"]
            save_predictor(predictor, directory)
    # Reload exactly the selected predictor for the test and calibration predictions.
    frozen = load_predictor(directory)
    report["selected_mode"] = frozen.mode
    report["selected_depth"] = json.loads((directory / "predictor.json").read_text())["config"][
        "max_depth"
    ]
    report["test"] = scores(y[te], frozen.predict(raw[te]))
    report["direct_xgboost_test"] = scores(
        y[te], load_predictor(directory / "direct").predict(raw[te])
    )
    report["smooth_trend_only_test"] = scores(
        y[te], np.exp(trend_basis(x[te]) @ coefficients) / x[te, -1]
    )
    report["validation"] = scores(y[val], frozen.predict(raw[val]))
    report["train_median_baseline_test"] = scores(y[te], np.full(len(te), np.median(y[tr])))
    pred = frozen.predict(raw[te])
    report["test_by_Re"] = {}
    for low, high in [(1, 10), (10, 50), (50, 101)]:
        mask = (raw[te, -1] >= low) & (raw[te, -1] < high)
        if mask.sum() > 1:
            report["test_by_Re"][f"[{low}, {high})"] = scores(y[te][mask], pred[mask])
    report["test_theta_zero"] = scores(y[te][raw[te, 6] == 0], pred[raw[te, 6] == 0])
    pd.DataFrame(
        {"mixer_id": data.mixer_id.to_numpy()[te], "Np": y[te], "predicted_Np": pred}
    ).to_csv(directory / "forward_test_predictions.csv", index=False)
    write_json(directory / "forward_metrics.json", report)
    print(json.dumps(report["test"], indent=2))
