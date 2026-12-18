import numpy as np
import pandas as pd


def summarize(root):
    rows = []
    for fold in ["primary", *[f"angle_fold_{i}" for i in range(1, 6)]]:
        sub = pd.read_csv(
            root / fold / "designs.csv.gz",
            usecols=["method", "seed", "target_id", "slot", "nominal", "robust", "abs_rel"],
        )
        extra = pd.read_csv(root / fold / "unweighted_scores.csv.gz").assign(method="unweighted")
        for part in [sub, extra]:
            assert part.groupby(["method", "seed", "target_id"]).size().eq(32).all()
            assert not part.duplicated(["method", "seed", "target_id", "slot"]).any()
            metrics = [k for k in ["nominal", "robust", "abs_rel"] if k in part]
            scores = part.groupby(["method", "seed"])[metrics].mean() * 100
            assert part.groupby(["method", "seed"]).size().eq(1024).all()
            rows.append(scores.reset_index().assign(fold=fold))
    df = pd.concat(rows, ignore_index=True)
    df["scheme"] = np.where(df.fold == "primary", "primary", "angle_cv")
    per = df.groupby(["scheme", "method", "seed"])[["nominal", "robust", "abs_rel"]].mean()
    assert per.groupby(["scheme", "method"]).size().eq(10).all()
    per.to_csv(root / "per_sampling_seed.csv")
    report = per.groupby(["scheme", "method"]).agg(["mean", "std"])
    report.to_csv(root / "sampling_seed_mean_sd.csv")
    print(report.round(4).to_string())
    p = per.robust.unstack("method")
    for other in ["DDOM+B", "unweighted"]:
        print(other, (p["DDOM+A+B"] - p[other]).groupby("scheme").agg(["mean", "std"]).round(4))
