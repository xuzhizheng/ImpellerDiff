import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from experiments.figures.typography import FALLBACK, figure_family
from impellerdiff.paths import FLUENT, RESULTS


@mpl.rc_context()
def render(out):
    family = figure_family()
    target = pd.read_csv(RESULTS / "supplement/targets.csv")
    hist = pd.read_csv(FLUENT / "torque_history.csv")
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 8.6,
            "pdf.fonttype": 42,
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(7.08, 1.94))
    ax = fig.add_axes([0.106, 0.259, 0.886, 0.654])
    mat = target.misses_of_320.to_numpy().reshape(6, 32)
    cmap = LinearSegmentedColormap.from_list(
        "sea", ["#eff3f4", "#bfdedc", "#55aeab", "#127676", "#07354b"]
    )
    for i, row in enumerate(mat):
        for j, v in enumerate(row):
            c = np.log1p(v) / np.log1p(mat.max())
            ax.add_patch(
                Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=cmap(c), edgecolor="white", lw=0.6)
            )
            if v:
                ax.text(
                    j,
                    i,
                    str(v),
                    va="center",
                    ha="center",
                    fontsize=7.1 if v < 100 else 6.7,
                    color="white" if c > 0.615 else "black",
                )
    ax.set(
        xticks=range(32),
        yticks=range(6),
        yticklabels=["Geometry", "0–12°", "12–24°", "24–36°", "36–48°", "48–60°"],
        xlim=(-0.5, 31.5),
        ylim=(5.5, -0.5),
    )
    ax.set_xlabel("Target index within each split, in order of increasing power", labelpad=5)
    ax.tick_params(length=0, pad=3)
    ax.tick_params(axis="x", labelsize=7.6)
    ax.spines[["bottom", "left"]].set_visible(False)
    title_y = 0.935 if family == FALLBACK else 0.944
    fig.text(0.106, title_y, "Misses per 320 designs", weight="bold", fontsize=9)
    fig.text(0.992, title_y, "Blank cells indicate no misses", ha="right", fontsize=8.2)
    fig.savefig(out / "SI_targets.pdf", metadata={"Creator": "ImpellerDiff", "CreationDate": None})
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(7.08, 2.09), sharey=True)
    fig.subplots_adjust(left=0.093, right=0.989, bottom=0.25, top=0.758, wspace=0.132)
    for i, (ax, (case, mode, fac, lim)) in enumerate(
        zip(
            axs,
            [("S1", "plus", "1.01", 7), ("S4", "minus", "0.99", 75), ("S5", "plus", "1.01", 40)],
        )
    ):
        h = hist[(hist.case == case) & (hist.speed == mode)]
        for a, v, color, name in [
            (0, h.continuity / 1e-4, "#116784", "Continuity residual"),
            (1, h.imbalance_pct / 2, "#bd4d21", "Torque imbalance"),
        ]:
            assert (v > 0).all()
            ax.plot(h.step / 1e3, v, label=name, lw=1.18, c=color, solid_capstyle="round")
            ax.plot(
                h.step.to_numpy()[-1] / 1e3,
                v.iloc[-1],
                "o" if not a else "D",
                ms=3.5,
                c=color,
                mec="white",
                mew=0.45,
                clip_on=False,
                zorder=5,
            )
        ax.axhline(
            1, color="black", linestyle=(0, (3, 2.4)), lw=0.82, label="Acceptance limit", zorder=0
        )
        ax.set_title(
            case + "   " + fac + " × nominal speed", pad=5, fontsize=8.8, fontweight="bold"
        )
        ax.set_yscale("log")
        ax.set_xlim(0, lim)
        ax.set_ylim(0.006, 160)
        ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        ax.set_xticks([[0, 2, 4, 6], [0, 20, 40, 60], [0, 10, 20, 30, 40]][i])
        ax.minorticks_off()
        ax.tick_params(length=2.8, pad=2.5)
        if not i:
            ax.set_ylabel("Value / limit", labelpad=3)
    fig.text(0.54, 0.022, "Iterations (thousands)", ha="center", fontsize=9)
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.54, 1.02),
        ncol=3,
        frameon=False,
        handlelength=2,
        handletextpad=0.5,
        columnspacing=2.4,
        fontsize=8.5,
    )
    fig.savefig(
        out / "SI_convergence.pdf", metadata={"Creator": "ImpellerDiff", "CreationDate": None}
    )
    plt.close(fig)
