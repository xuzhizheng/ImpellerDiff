import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

from experiments.figures.schematic import draw_impeller


def render(data, output):
    def read(s):
        return pd.read_csv(data / (s + ".csv"))

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "legend.fontsize": 7,
            "legend.frameon": False,
        }
    )
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6,
            "axes.titlesize": 7,
            "axes.labelsize": 6,
            "axes.labelpad": 1.5,
            "xtick.labelsize": 5.5,
            "ytick.labelsize": 5.5,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "lines.linewidth": 0.9,
            "lines.markersize": 3,
            "legend.fontsize": 5.3,
            "legend.labelspacing": 0.18,
            "legend.handlelength": 1.35,
            "legend.handletextpad": 0.4,
            "legend.borderpad": 0.15,
            "axes.linewidth": 0.5,
        }
    )
    fig = plt.figure(figsize=(183 / 25.4, 171 / 25.4))
    gs = fig.add_gridspec(
        4,
        3,
        left=0.074,
        right=0.985,
        bottom=0.057,
        top=0.973,
        wspace=0.48,
        hspace=0.57,
        height_ratios=[1.12, 1, 1, 1],
    )
    axs = np.array([fig.add_subplot(gs[i, j]) for i in range(1, 4) for j in range(3)])
    archive = read("geometry_effects")

    schematic = fig.add_subplot(gs[0, 0])
    draw_impeller(schematic)
    hero = fig.add_subplot(gs[0, 1])
    contrast = fig.add_subplot(gs[0, 2])
    for ax, letter, title in [
        (schematic, "a", "Four-blade reference impeller"),
        (hero, "b", "Geometry sensitivity"),
        (contrast, "c", "Angle–width contrast"),
    ]:
        ax.set_title(title, loc="left", pad=4)
        ax.annotate(
            letter,
            (0, 1),
            xytext=(-19, 3),
            textcoords="offset points",
            xycoords="axes fraction",
            weight="bold",
            size=8,
        )
    for feature, label, col in [
        ("angle", "Blade angle", "#146c83"),
        ("width_ratio", "D/W", "#cd7535"),
    ]:
        for part, mark in [("train", "x"), ("test", "o")]:
            h = archive[(archive.contrast == feature) & (archive.split == part)]
            xx = (h.Re_low + h.Re_high) / 2
            hero.errorbar(
                xx,
                -h.log_effect,
                yerr=(h.hi95 - h.lo95) / 2,
                marker=mark,
                color=col,
                mfc="white",
                ls="-" if part == "test" else "none",
                capsize=2,
                label=f"{label} · {part}",
                zorder=3 if part == "train" else 2,
            )
    hero.set(xlabel="Re (bin midpoint)", ylabel="Absolute scaled log Np slope", ylim=(0.055, 0.455))
    hero.legend(loc="lower right", ncol=2, fontsize=5, columnspacing=0.6)
    h = archive.query("contrast=='angle_minus_width' and split=='test'")
    xx = (h.Re_low + h.Re_high) / 2
    contrast.axhline(0, color="0.5", lw=0.8)
    contrast.errorbar(
        xx, -h.log_effect, yerr=(h.hi95 - h.lo95) / 2, fmt="o-", color="#146c83", capsize=3
    )
    contrast.set(xlabel="Re (bin midpoint)", ylabel="|Angle slope| − |D/W slope|")
    contrast.text(0.02, 0.92, "Angle stronger", transform=contrast.transAxes, fontsize=5.5)
    contrast.text(0.52, 0.08, "D/W stronger", transform=contrast.transAxes, fontsize=5.5)
    blue = "#146c83"
    orange = "#cd7535"
    purple = "#726196"
    colors = [blue, orange, purple]

    def panel(i, title):
        ax = axs.flat[i]
        ax.set_title(title, loc="left", pad=4)
        ax.annotate(
            chr(100 + i),
            (0, 1),
            xytext=(-19, 3),
            textcoords="offset points",
            xycoords="axes fraction",
            weight="bold",
            size=8,
        )
        return ax

    importance = (
        read("importance")
        .query("fold=='primary'")
        .pivot_table(index="feature", columns="band", values="delta_MAE")
        .sort_values(0)
    )
    ax = panel(0, "Permutation importance")
    for k in range(3):
        ax.scatter(
            importance[k],
            np.arange(len(importance)) + (k - 1) * 0.19,
            s=10,
            color=colors[k],
            label=["1–10", "10–50", "50–100"][k],
        )
    ax.set_yticks(range(len(importance)), importance.index)
    ax.set_xscale("log")
    ax.set_xlim(0.018, 18)
    ax.set_xlabel("Increase in MAE of Np")
    ax.legend(title="Re", fontsize=5.2, title_fontsize=5.5)
    ax = panel(1, "Shapley attribution")
    A = read("shap")
    order = A.groupby("feature").shap_Np.apply(lambda x: x.abs().mean()).sort_values().index
    for j, f in enumerate(order):
        h = A[A.feature == f]
        ax.scatter(
            h.shap_Np,
            j + np.random.default_rng(j).uniform(-0.25, 0.25, len(h)),
            c=h.input.rank(pct=True),
            cmap="coolwarm",
            vmin=0,
            vmax=1,
            s=2.5,
            alpha=0.75,
            lw=0,
        )
    ax.axvline(0, color="gray", lw=0.6)
    ax.set_yticks(range(7), order)
    ax.set_xlabel("Contribution to Np")
    ax.text(0.39, 0.08, "Low (blue) to high (red)", transform=ax.transAxes, fontsize=5.5, va="top")
    ax = panel(2, "Angle response")
    for k, h in read("ale").query("feature=='θ'").groupby("band"):
        ax.plot(
            np.degrees(h.coordinate),
            h.logNp_ALE,
            "o-",
            ms=3,
            color=colors[k],
            label=["1–10", "10–50", "50–100"][k],
        )
    ax.axhline(0, color="gray", lw=0.6)
    ax.set(xlabel="Blade angle (degrees)", ylabel="Centred ALE of log Np")
    ax.legend(title="Re", title_fontsize=5.5)
    ax = panel(3, "Local speed sensitivity")
    E = read("elasticity")
    q = E.groupby(pd.cut(E.Re, np.geomspace(1, 100, 17)), observed=True).agg(
        x=("Re", "median"),
        mid=("elasticity", "median"),
        low=("elasticity", lambda x: x.quantile(0.1)),
        hi=("elasticity", lambda x: x.quantile(0.9)),
    )
    ax.fill_between(q.x, q.low, q.hi, color=blue, alpha=0.18, label="10–90% of geometries")
    ax.plot(q.x, q.mid, color=blue, label="Median")
    ax.set(xscale="log", xlabel="Reynolds number", ylabel="Local power elasticity")
    ax.legend()
    ax = panel(4, "Feasible operating width")
    M = read("width").query("fold=='primary'")
    for v, col in zip(["weighted", "unweighted"], [blue, orange]):
        h = M[M.variant == v].groupby("band").mean_width.agg(["mean", "std"])
        ax.errorbar(
            h.index + 1,
            h["mean"],
            yerr=h["std"],
            marker="o",
            ms=4,
            color=col,
            label=v.capitalize(),
            capsize=2,
        )
    ax.set(
        xticks=[1, 2, 3, 4],
        xlabel="Target power band (low → high)",
        ylabel="Mean feasible width (Re)",
    )
    ax.legend()
    ax = panel(5, "Geometry distribution shift")
    G = (
        read("geometry_shift")
        .query("fold=='primary'")
        .pivot_table(index="feature", columns="band", values="W1")
    )
    im = ax.imshow(G, aspect="auto", cmap="Blues", vmin=0)
    ax.set_yticks(range(6), G.index)
    ax.set_xticks(range(4), range(1, 5))
    ax.set_xlabel("Target power band")
    cb = fig.colorbar(im, ax=ax, pad=0.035)
    cb.set_label("Wasserstein distance")
    ax = panel(6, "Operating-point selection")
    S = read("stages")
    for label, h, col in [
        ("Geometry holdout", S[S.fold == "primary"], blue),
        ("Angle folds", S[S.fold != "primary"], orange),
    ]:
        vals = h.groupby("seed")[["original", "sampled", "corrected", "n"]].sum()
        r = 100 * vals.iloc[:, :3].div(vals.n, axis=0)
        ax.errorbar(range(3), r.mean(), yerr=r.std(), marker="o", color=col, label=label, capsize=2)
    ax.set_xticks(range(3), ["Original", "Draw", "Corrected"])
    ax.set_ylabel("Three-speed hits (%)")
    ax.set_ylim(0, 107)
    ax.legend()
    ax = panel(7, "Omitted-angle coverage")
    T = read("angles")
    xx = np.arange(5)
    ax.bar(xx - 0.18, T.inside / T.slots * 100, 0.36, color="#afc8d1", label="In omitted band")
    ax.bar(xx + 0.18, T.both / T.slots * 100, 0.36, color=blue, label="In band + robust hit")
    ax.set_xticks(xx, ["0–12", "12–24", "24–36", "36–48", "48–60"], rotation=0)
    ax.set(xlabel="Omitted angle band (degrees)", ylabel="Designs (%)")
    ax.legend()
    ax = panel(8, "Held-out proxy error")
    ax.barh(xx, T.MAE_W, color=[orange, blue, blue, blue, orange])
    ax.set_yticks(xx, ["0–12", "12–24", "24–36", "36–48", "48–60"])
    ax.invert_yaxis()
    ax.set(xlabel="Held-out power MAE (W)", ylabel="Omitted angle band (degrees)")
    for i, v in enumerate(T.MAE_W):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", size=5.5)
    ax.set_xlim(0, 0.70)

    # Attribute shares are computed on the same 128 held-out cases as the dot plot.
    panel_e = axs[1]
    shap_matrix = A.pivot(index="row", columns="feature", values="shap_Np")
    assert shap_matrix.shape == (128, 7) and shap_matrix.notna().all().all()
    mean_abs = shap_matrix.abs().mean().sort_values(ascending=False)
    shares = 100 * mean_abs / mean_abs.sum()
    share_table = pd.DataFrame({"mean_abs_SHAP_Np": mean_abs, "share_pct": shares})
    share_table.to_csv(output / "feature_shares.csv", index_label="feature")
    palette = ["#0072b2", "#e69f00", "#009e73", "#cc79a7", "#68558c", "#56b4e9", "#6b7477"]
    ring = panel_e.inset_axes([0.29, 0.24, 0.34, 0.47])
    ring.pie(
        shares,
        colors=palette,
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 0.35},
    )
    ring.text(0, 0, "|SHAP|", ha="center", va="center", fontsize=5)
    panel_e.text(0.32, 0.78, "Mean |SHAP| share", transform=panel_e.transAxes, fontsize=5.5)
    for index, (feature, share) in enumerate(shares.items()):
        ypos = 0.70 - 0.085 * index
        panel_e.plot(
            0.655, ypos, "s", color=palette[index], ms=3, transform=panel_e.transAxes, clip_on=False
        )
        panel_e.text(0.69, ypos, feature, transform=panel_e.transAxes, va="center", fontsize=5)
        panel_e.text(
            0.995,
            ypos,
            f"{share:.1f}%",
            transform=panel_e.transAxes,
            va="center",
            ha="right",
            fontsize=5,
        )

    # The contrast changes sign between two neighbouring bin averages.
    contrast.axvspan(50, 70, color="#d9e5eb", alpha=0.55, zorder=-2)
    contrast.text(0.48, 0.30, "Re 50–70", transform=contrast.transAxes, fontsize=5)

    # Inset shows the paired difference, which is hidden by the absolute scale.
    gains = M.pivot(index=["seed", "band"], columns="variant", values="mean_width")
    gains = (100 * (gains.weighted / gains.unweighted - 1)).groupby("band").agg(["mean", "std"])
    wplot = axs[4].inset_axes([0.13, 0.44, 0.34, 0.25])
    wplot.axhline(0, color="#89949a", lw=0.4)
    wplot.bar(gains.index + 1, gains["mean"], color=blue, width=0.62)
    wplot.set(xticks=[1, 2, 3, 4], yticks=[0, 3])
    wplot.set_title("Width gain (%)", fontsize=5, loc="left", pad=1, weight="normal")
    wplot.tick_params(labelsize=5, pad=1, length=1.5)

    # The signs annotate direction; the underlying colour encodes distance.
    shift = (
        read("geometry_shift")
        .query("fold=='primary'")
        .pivot_table(index="feature", columns="band", values="mean_shift")
        .loc[G.index, G.columns]
    )
    for j in range(len(G)):
        for k in range(4):
            axs[5].text(
                k,
                j,
                "+" if shift.iloc[j, k] > 0 else "−" if shift.iloc[j, k] < 0 else "0",
                ha="center",
                va="center",
                size=6,
                color="white" if G.iloc[j, k] > 0.033 else "#293842",
            )
    axs[5].set_xlabel("Target band  (+/− mean shift)")

    # Correction may both rescue and lose hits. The two flows are observed on paired designs.
    s0 = S.query("fold=='primary'").sum(numeric_only=True)
    axs[6].text(
        0.52,
        0.16,
        f"Holdout correction\n{s0.rescued:,.0f} rescued\n{s0.lost:,.0f} lost",
        transform=axs[6].transAxes,
        fontsize=5.2,
        va="bottom",
    )

    # Attach exact counts to the near-coincident angle-coverage bars.
    axk = axs[7]
    axk.set_ylim(0, 5.2)
    axk.legend(loc="upper left", fontsize=5)
    for k, r in T.reset_index(drop=True).iterrows():
        axk.text(
            k,
            100 * r.inside / r.slots + 0.12,
            f"{int(r.both)}/{int(r.inside)}",
            ha="center",
            va="bottom",
            fontsize=5,
        )
    axk.set_title("Omitted-angle hits / entries", loc="left", pad=4)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(output / ("mechanisms." + ext), dpi=600, facecolor="white")
