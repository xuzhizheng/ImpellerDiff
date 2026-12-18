import numpy as np
import pandas as pd

from impellerdiff.forward import load_data
from impellerdiff.paths import SPLITS


def analyze(output):
    f = load_data()
    a = pd.read_csv(SPLITS / "assignments.csv")
    np.testing.assert_array_equal(f.mixer_id, a.mixer_id)
    # Independent source labels only. Dimensionless effects per half of the parameter range.
    rows = []
    for part in ["train", "test"]:
        for left, right in [(1, 10), (10, 30), (30, 50), (50, 70), (70, 85), (85, 100)]:
            h = f[(a.primary == part) & f.Re.between(left, right, inclusive="left")].copy()
            z = (
                h[["T/D", "H/T", "T/C", "D/W", "E/W", "theta"]].to_numpy()
                - [3, 1.25, 3.5, 4.5, 0.15, np.pi / 6]
            ) / [1, 0.25, 1.5, 1.5, 0.05, np.pi / 6]
            r = np.log(h.Re.to_numpy())
            r -= r.mean()
            x = np.column_stack(
                [
                    np.ones(len(h)),
                    z,
                    r,
                    r**2,
                    r**3,
                    *[z[:, i] * z[:, j] for i in range(6) for j in range(i + 1)],
                    z * r[:, None],
                ]
            )
            q, R = np.linalg.qr(x)
            inv = np.linalg.inv(R)
            beta = inv @ (q.T @ np.log(h.Np))
            u = (np.log(h.Np) - x @ beta) / (1 - (q * q).sum(1))
            influence = (inv @ q.T) * u.to_numpy()
            cov = influence @ influence.T
            # Average partial derivatives over the band's empirical geometry distribution.
            L = []
            for v in [3, 5]:
                c = np.zeros(x.shape[1])
                c[v + 1] = 1
                k = 10
                for i in range(6):
                    for j in range(i + 1):
                        if v == i:
                            c[k] += z[:, j].mean()
                        if v == j:
                            c[k] += z[:, i].mean()
                        k += 1
                L.append(c)
            for name, c in zip(["width_ratio", "angle", "angle_minus_width"], [*L, L[1] - L[0]]):
                est = c @ beta
                se = np.sqrt(c @ cov @ c)
                rows.append(
                    [part, left, right, len(h), name, est, est - 1.96 * se, est + 1.96 * se]
                )
    t = pd.DataFrame(rows, columns="split Re_low Re_high n contrast log_effect lo95 hi95".split())
    t.to_csv(output / "geometry_effects.csv", index=False)
    print(t[t.split == "test"].round(4).to_string(index=False))
    print(
        t.query("split=='train' and contrast=='angle_minus_width'").round(3).to_string(index=False)
    )

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 3.7), layout="constrained")
    for c, color, label in [("angle", "#206e86", "Blade angle"), ("width_ratio", "#c46b35", "D/W")]:
        for part, marker in [("test", "o"), ("train", "x")]:
            h = t[(t.contrast == c) & (t.split == part)]
            ax.errorbar(
                (h.Re_low + h.Re_high) / 2 + (0.6 if part == "train" else -0.6),
                -h.log_effect,
                yerr=(h.hi95 - h.lo95) / 2,
                color=color,
                marker=marker,
                ls="-" if part == "test" else "none",
                capsize=2,
                label=f"{label} · {part}",
            )
    ax.set(
        xlabel="Reynolds number (bin midpoint)",
        ylabel="Magnitude of scaled log-Np slope",
        title="Angle sensitivity increases with Reynolds number",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=2, fontsize=8)
    for ext in ["pdf", "png"]:
        fig.savefig(output / ("geometry_effects." + ext), dpi=320)
