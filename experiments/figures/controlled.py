"""Numerical companion to Figure 3. Build tables with steady and transport first.

Panels r and v summarize the three layers. Panel u shows computed power offsets
from the matching calculation. See spatial.py for the field maps.
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

BLUE = "#21639A"
ORANGE = "#B84913"
TEAL = "#008377"
INK = "#183043"
GRAY = "#526A7B"
SERIES = [(BLUE, "o"), (ORANGE, "s"), (TEAL, "^")]


def _panel(ax, letter, title, ylabel="", xlabel="Reynolds number", note=None):
    ax.text(
        0,
        1.24,
        f"({letter})  {title}",
        transform=ax.transAxes,
        fontsize=10.6,
        color=INK,
        fontweight="bold",
        va="bottom",
    )
    if note:
        ax.text(0, 1.07, note, transform=ax.transAxes, color=GRAY, fontsize=8.2)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", color="#DCE5EB", lw=0.6)
    ax.set_axisbelow(True)
    if xlabel == "Reynolds number":
        ax.set_xticks([5, 20, 40, 60, 80, 100])


def _legend(ax, n=3):
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncol=n,
        frameon=False,
        borderaxespad=0,
        handlelength=1.6,
        columnspacing=1.1,
        handletextpad=0.5,
        fontsize=8,
    )


def _line(ax, x, y, label, i, dashed=False):
    color, marker = SERIES[i]
    ax.plot(
        x,
        y,
        color=color,
        label=label,
        lw=1.6,
        marker=marker,
        ms=4,
        ls="--" if dashed else "-",
        mfc="white" if dashed else color,
    )


def _matrix(ax, values, labels, rows, digits, signed=False):
    """Cell labels preserve exact reading at the displayed precision."""
    values = np.asarray(values, dtype=float)
    limit = np.abs(values).max()
    if not np.isfinite(values).all() or limit == 0:
        raise ValueError("Incomplete or degenerate matrix")
    palette = [BLUE, "#F4F7F9", ORANGE] if signed else ["#F3F8FB", BLUE]
    cmap = LinearSegmentedColormap.from_list("cells", palette)
    ax.grid(False)
    ax.imshow(
        values,
        cmap=cmap,
        vmin=-limit if signed else 0,
        vmax=limit,
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(len(rows) - 1):
        ax.axhline(i + 0.5, color="white", lw=2)
    for i in range(len(labels) - 1):
        ax.axvline(i + 0.5, color="white", lw=2)
    for (i, j), value in np.ndenumerate(values):
        sign = "+" if signed else ""
        text = f"{value:{sign}.{digits}f}".replace("-", "−")
        face = cmap((value + limit) / (2 * limit) if signed else value / limit)
        luminance = np.dot(np.power(face[:3], 2.2), [0.2126, 0.7152, 0.0722])
        ax.text(
            j,
            i,
            text,
            ha="center",
            va="center",
            fontsize=8.6,
            color="white" if luminance < 0.21 else INK,
        )


def _torque(axes, flow, power):
    c, d, g, h = axes
    _panel(c, "c", "Power sensitivity", "Sensitivity magnitude")
    _line(c, flow.Re, flow.abs_S_theta, "Blade angle", 0)
    _line(c, flow.Re, flow.abs_S_DW, "D/W", 1)
    c.axvspan(40, 50, color=BLUE, alpha=0.08)
    c.set_ylim(0, 0.50)
    _legend(c)

    _panel(d, "d", "Signed torque contributions", "Signed sensitivity")
    for i, (key, name) in enumerate([("theta", "Angle"), ("DW", "D/W")]):
        for term in ("pressure", "viscous"):
            _line(
                d, power.Re, power[f"S_{key}_{term}"], f"{name} {term}", i, dashed=term == "viscous"
            )
    d.axhline(0, color=GRAY, lw=0.8)
    _legend(d, 2)

    _panel(g, "g", "Kinetic energy in G1", "Energy share (%)")
    for i, key in enumerate(("axial", "radial", "azimuthal")):
        _line(g, flow.Re, flow[f"{key}_G1_pct"], key.title(), i)
    g.set_ylim(0, 102)
    _legend(g)

    _panel(h, "h", "Discharge and power", "Sensitivity contrast")
    _line(h, power.Re, power.delta_Q, "Net discharge", 0)
    _line(h, power.Re, power.delta_Np, "Power number", 1)
    h.axhline(0, color=GRAY, lw=0.8)
    _legend(h)


def _energy(axes, energy, interaction):
    k, balance, n, o = axes
    _panel(k, "k", "Dissipation in G1", "Dissipation share (%)")
    x = np.arange(len(energy))
    bottom = np.zeros(len(energy))
    for key, color in [("rotor", ORANGE), ("bulk", "#78ADD0"), ("wall", INK)]:
        y = energy[f"{key}_G1_pct"]
        bars = k.bar(x, y, width=0.66, bottom=bottom, label=key.title(), color=color)
        if key == "rotor":
            k.bar_label(bars, label_type="center", fmt="%.1f", color="white", fontsize=8)
        bottom += y.to_numpy()
    k.set_xticks(x, energy.Re)
    k.set_ylim(0, 100)
    _legend(k)

    _panel(balance, "l", "Power and dissipation", "Sensitivity contrast")
    subset = energy.set_index("Re").loc[[40, 50]]
    x = np.arange(2)
    for shift, key, label, color in [
        (-0.18, "delta_shaft", "Shaft power", BLUE),
        (0.18, "delta_dissipation", "Dissipation", TEAL),
    ]:
        bars = balance.bar(x + shift, subset[key], width=0.35, label=label, color=color)
        balance.bar_label(bars, fmt="%+.3f", padding=2, fontsize=7.6)
    balance.set_xticks(x, subset.index)
    balance.set_ylim(-0.025, 0.030)
    balance.axhline(0, color=GRAY, lw=0.8)
    _legend(balance)

    _panel(n, "n", "Power drop from 25° to 35°", "Reduction (% of G1)", "D/W")
    widths = [4.25, 4.50, 4.75]
    for i, row in enumerate(interaction.itertuples()):
        y = [row.reduction_425_pct, row.reduction_450_pct, row.reduction_475_pct]
        _line(n, widths, y, f"Re = {row.Re}", i)
    n.set_xticks(widths)
    n.set_ylim(0, 16)
    _legend(n)

    _panel(o, "o", "Angle–width interaction", "Interaction (percentage points)")
    x = np.arange(len(interaction))
    o.bar(x - 0.15, interaction.pressure_pp, 0.30, color=BLUE, label="Pressure")
    o.bar(x + 0.15, interaction.viscous_pp, 0.30, color=ORANGE, label="Viscous")
    o.scatter(
        x,
        interaction.interaction_pp,
        marker="D",
        color=INK,
        edgecolors="white",
        lw=0.6,
        zorder=3,
        s=35,
        label="Total",
    )
    o.set_xticks(x, interaction.Re)
    o.axhline(0, color=GRAY, lw=0.8)
    _legend(o)


def _particles(axes, corners, layers, history, exchange):
    p, r, s, t = axes
    _panel(
        p,
        "p",
        "Departure from additivity",
        "Reynolds number",
        "Angle and D/W",
        "Simulated minus additive (% of G1)",
    )
    grid = corners.pivot(index="Re", columns=["theta_deg", "D_over_W"], values="residual_pct")
    labels = [f"{a}°\n{w:.2f}" for a, w in grid.columns]
    _matrix(p, grid, labels, grid.index, 4, signed=True)

    _panel(
        r,
        "r",
        "Retention at turn 50",
        "Reynolds number",
        "Current layer",
        "G1 particles that never left their layer (%)",
    )
    names = ["Lower", "Middle", "Upper"]
    values = layers[["bottom_current_pct", "middle_current_pct", "top_current_pct"]]
    _matrix(r, values, names, layers.Re, 2)

    _panel(
        s,
        "s",
        "Retention in G1 at Re = 100",
        "Never left initial layer (%)",
        "Impeller revolutions",
    )
    ref = history[(history.geometry == "G1") & (history.Re == 100)].sort_values("turn")
    for i, key in enumerate(("bottom", "middle", "top")):
        s.plot(
            ref.turn,
            ref[f"{key}_retained_pct"],
            label=names[i],
            color=SERIES[i][0],
            ls=["--", "-.", "-"][i],
            lw=1.8,
        )
    s.set(xlim=(0, 50), ylim=(0, 103))
    _legend(s)

    _panel(t, "t", "Exchange and discharge", "Change from Re = 40 (%)")
    for i, (key, name) in enumerate(
        [("deep30_change_pct", "Deep exchange"), ("discharge_change_pct", "Net discharge")]
    ):
        values = exchange[exchange.Re >= 40].pivot(index="Re", columns="geometry", values=key)
        t.fill_between(
            values.index,
            values.min(axis=1).to_numpy(),
            values.max(axis=1).to_numpy(),
            color=SERIES[i][0],
            alpha=0.17,
        )
        _line(t, values.index, values.G1, name, i)
    t.axhline(0, color=GRAY, lw=0.8)
    t.set_xticks([40, 60, 80, 100])
    t.set_xlim(38, 102)
    _legend(t)


def _mixing(axes, layers, mixing, curves):
    u, v, w, x = axes
    names = ["G2", "G3", "G4", "G5"]
    targets = sorted(mixing.target_W.unique())
    levels = [f"{target:.3f}" for target in targets]

    _panel(
        u, "u", "Power matching", "Target power (W)", "Impeller", "Signed deviation from target (%)"
    )
    errors = mixing.pivot(index="target_W", columns="geometry", values="power_error_pct")
    _matrix(u, errors.loc[targets, names], names, levels, 3, signed=True)

    _panel(v, "v", "Tracer at turn 50", "Reynolds number", "Layer", "G1 layer mean / tank mean")
    values = layers[[f"{key}_relative_concentration" for key in ("bottom", "middle", "top")]]
    _matrix(v, values, ["Lower", "Middle", "Upper"], layers.Re, 3)

    _panel(w, "w", "Mixing near 14 W", "Concentration CoV", "Time after release (s)")
    ref = mixing[mixing.target_W == targets[-1]].set_index("geometry")
    w.axhline(0.05, color=GRAY, lw=0.9, ls="--")
    for i, (g, label) in enumerate([("G1", "Reference"), ("G4", "Wide"), ("G5", "Narrow")]):
        y = curves[curves["case"] == f"P80_{g}"].sort_values("physical_s")
        color, marker = SERIES[i]
        w.plot(y.physical_s, y.CoV, color=color, label=label, lw=1.7)
        w.scatter(
            ref.loc[g, "t95_s"],
            0.05,
            marker=marker,
            s=33,
            color=color,
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
        )
    w.set(xlim=(34, 48), ylim=(0.04, 0.125))
    w.set_yticks([0.05, 0.07, 0.09, 0.11])
    _legend(w)

    _panel(
        x,
        "x",
        "Mixing time by geometry",
        "Target power (W)",
        "Impeller",
        "Change in mixing time relative to G1 (%)",
    )
    changes = mixing.pivot(index="target_W", columns="geometry", values="time_change_pct")
    _matrix(x, changes.loc[targets, names], names, levels, 2, signed=True)


def render(data: Path, tables: Path, dest: Path) -> None:
    """Render the quantitative panels from case records and recomputed tables."""

    def read(number):
        return pd.read_csv(tables / f"table_S{number}.csv")

    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": GRAY,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
        }
    ):
        fig = Figure(figsize=(15.4, 12.6), facecolor="white")
        axes = fig.subplots(4, 4)
        fig.subplots_adjust(
            left=0.057, right=0.986, top=0.933, bottom=0.087, wspace=0.36, hspace=0.78
        )
        _torque(axes[0], pd.read_csv(tables / "flow_profiles.csv"), read(10))
        _energy(axes[1], read(11), read(12))
        layers = read(13)
        _particles(
            axes[2],
            pd.read_csv(tables / "corner_residuals.csv"),
            layers,
            pd.read_csv(data / "retention_history.csv"),
            pd.read_csv(tables / "exchange_discharge.csv"),
        )
        _mixing(axes[3], layers, read(14), pd.read_csv(data / "tracer_curves.csv"))
        fig.text(
            0.057,
            0.027,
            "G1 is the reference (30°, D/W = 4.50). G2 and G3 use 25° and 35°. "
            "G4 and G5 use D/W = 4.25 and 4.75. In (t), lines show G1 and shading "
            "spans G1–G5. Markers in (w) indicate the mixing time.",
            fontsize=8.8,
            color=GRAY,
        )
        dest.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(dest / f"controlled_panels.{ext}", dpi=210)
