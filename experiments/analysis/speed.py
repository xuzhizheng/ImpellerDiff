import numpy as np
import pandas as pd

from impellerdiff.forward import FEATURES, load_data, load_predictor
from impellerdiff.paths import SPLITS as SPLIT
from impellerdiff.physics import log_pi


def analyze(output, models, ablation):
    df = load_data()
    a = pd.read_csv(SPLIT / "assignments.csv")
    m = load_predictor(models / "primary")
    # Three real held-out geometries with distinct angles, chosen by input alone.
    h = df[a.primary.eq("test").to_numpy()]
    curves = []
    for angle in [5, 30, 55]:
        row = h.iloc[np.argmin(abs(np.degrees(h.theta) - angle))]
        x = np.tile(row[FEATURES].to_numpy(dtype=float), (51, 1))
        x[:, -1] = np.geomspace(1, 100, 51)
        curves.append(
            pd.DataFrame(
                dict(
                    mixer_id=row.mixer_id,
                    angle_deg=np.degrees(row.theta),
                    Re=x[:, -1],
                    W=np.exp(log_pi(x, m.predict(x))) / 300000,
                )
            )
        )
    pd.concat(curves).to_csv(output / "response_curves.csv", index=False)
    res = []
    for fold in ["primary", *[f"angle_fold_{j}" for j in range(1, 6)]]:
        m = load_predictor(models / fold)
        q = pd.read_csv(ablation / fold / "designs.csv.gz").query("method=='DDOM+A+B'").copy()
        x = q[FEATURES].to_numpy()
        keep = (x[:, -1] * 0.99 >= 1) & (x[:, -1] * 1.01 <= 100)
        x = x[keep]
        q = q[keep]
        lo = x.copy()
        hi = x.copy()
        lo[:, -1] *= 0.999
        hi[:, -1] *= 1.001
        s = (log_pi(hi, m.predict(hi)) - log_pi(lo, m.predict(lo))) / np.log(1.001 / 0.999)
        pred = q.nom_ratio.to_numpy()[:, None] * np.array([0.99, 1.01])[None, :] ** s[:, None]
        actual = q[["minus_ratio", "plus_ratio"]].to_numpy()
        rr = q[["seed", "target_id", "slot"]].copy()
        rr["fold"] = fold
        rr["s"] = s
        rr["max_abs_ratio_error"] = abs(pred - actual).max(1)
        rr["hit_agrees"] = (
            ((pred >= 0.95) & (pred <= 1.05)).all(1) & q.nom_ratio.between(0.95, 1.05)
        ) == q.robust
        res.append(rr)
    r = pd.concat(res)
    r.to_csv(output / "local_speed_check.csv.gz", index=False)
    print(
        r.groupby("fold").agg(
            n=("s", "size"),
            agreement=("hit_agrees", "mean"),
            p90=("max_abs_ratio_error", lambda x: x.quantile(0.9)),
        )
    )
