"""Plot S1–S5 from the verified public Fluent sections and the original CAD projections.
No solver, surrogate, model weights or online resources are needed to replot.
"""

import csv
import hashlib
import json
from types import SimpleNamespace

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from experiments.figures.typography import FALLBACK, figure_family

W, H = 183, 240
TEXT = RULE = TICK = "#000000"
PRED, CFD = "#165B84", "#BA4E12"
SPEED = LinearSegmentedColormap.from_list(
    "navy_teal_gold",
    [
        "#121C43",
        "#1A3867",
        "#195782",
        "#147691",
        "#0A9797",
        "#35B392",
        "#87CB79",
        "#D1DD61",
        "#FFEB86",
    ],
    N=512,
)
PRESS = mpl.colormaps["RdBu_r"]
UNORM = Normalize(0, 1.01)
PNORM = AsinhNorm(linear_width=0.10, vmin=-5, vmax=5)
COLUMNS = [(0.90, 49.25), (51.55, 22.0), (75.40, 28.70), (106.05, 28.70), (136.9, 45.15)]
ROWS = [19.76 + 29.85 * i for i in range(5)]
TORQUE1, TORQUE2 = "#006D72", "#884B80"
MODE = {"minus": "−1%", "nominal": "Nominal", "plus": "+1%"}


def digest(path):
    with open(path, "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def read_inputs(base):
    meta = json.loads((base / "evidence.json").read_text(encoding="utf-8"))
    for name, expected in meta["plot_input_sha256"].items():
        if digest(base / name) != expected:
            raise ValueError(f"Changed source {name}")
    designs = [SimpleNamespace(**r) for r in json.loads((base / "designs.json").read_text())]
    with (base / "power_15.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [d.case for d in designs] == ["S1", "S2", "S3", "S4", "S5"]
    assert [(p["case"], p["speed"]) for p in rows] == [
        (r.case, mode) for r in designs for mode in MODE
    ]
    for r, p in zip([d for d in designs for _ in MODE], rows):
        report = meta["qualified_sources"][r.case + "_" + p["speed"]]
        assert p["qualified"] == "True" and report["state"] == "qualified"
        assert (0.9 * r.target_W <= report["power"] <= 1.1 * r.target_W) == (
            p["inside_10pct"] == "True"
        )
        assert float(p["target_W"]) == report["target"] == r.target_W
        assert float(p["Fluent_W"]) == report["power"]
        for key in ("predicted", "Fluent"):
            assert (
                abs(float(p[key + "_pct"]) - 100 * (float(p[key + "_W"]) / r.target_W - 1)) < 1e-10
            )
    with (base / "torque_history.csv").open(encoding="utf-8-sig", newline="") as f:
        hist = list(csv.DictReader(f))
    return designs, rows, hist


def type_setup():
    f = figure_family()
    mpl.rcParams.update(
        {
            "font.family": f,
            "font.size": 6.65,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.linewidth": 0.5,
            "axes.edgecolor": TICK,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "xtick.labelsize": 6.45,
            "ytick.labelsize": 6.45,
            "xtick.major.width": 0.48,
            "ytick.major.width": 0.48,
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "xtick.major.pad": 1.8,
            "ytick.major.pad": 1.8,
            "mathtext.fontset": "custom",
            "mathtext.rm": f,
            "mathtext.it": f + ":italic",
            "mathtext.bf": f + ":bold",
            "mathtext.sf": f,
            "mathtext.tt": f,
            "mathtext.cal": f,
            "mathtext.default": "it",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "impellerdiff-s1-to-s5",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "lines.solid_capstyle": "round",
            "axes.unicode_minus": True,
            "image.composite_image": False,
            "path.simplify": False,
            "pdf.compression": 9,
        }
    )


def box(x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def label(x, y, s, size=6.0, bold=False, align="left", color=TEXT, **kw):
    # The fallback is wider. Fit the fixed 183 mm layout without shrinking
    # panel letters or dropping below the smallest original annotation.
    if mpl.rcParams["font.family"][0] == FALLBACK and size < 8:
        size = max(5.65, size * 0.89)
    return fig.text(
        x / W,
        1 - y / H,
        s,
        fontsize=size,
        ha=align,
        va="center",
        color=color,
        weight="bold" if bold else "normal",
        **kw,
    )


def rule(x, y, x2, y2=None, lw=0.43, color=RULE, **kw):
    if y2 is None:
        y2 = y
    fig.add_artist(
        Line2D(
            [x / W, x2 / W],
            [1 - y / H, 1 - y2 / H],
            transform=fig.transFigure,
            color=color,
            lw=lw,
            solid_capstyle="butt",
            **kw,
        )
    )


def heading(x, y, letter, s):
    label(x, y, letter, 8, True)
    label(x + 3.68, y, s, 7, True)


def mark(x, y, pred):
    col = PRED if pred else CFD
    fig.add_artist(
        Line2D(
            [x / W],
            [1 - y / H],
            transform=fig.transFigure,
            linestyle="None",
            marker="o" if pred else "D",
            markersize=4.45 if pred else 3.95,
            markeredgewidth=0.95 if pred else 0.5,
            markeredgecolor=col,
            markerfacecolor="white" if pred else col,
        )
    )


def cad(a, mesh):
    a.add_collection(
        PolyCollection(
            mesh["vertices"],
            facecolor=mesh["rgba"],
            edgecolor=mesh["rgba"],
            linewidths=0.20,
            antialiased=True,
        )
    )
    edges = np.split(mesh["edges"], np.cumsum(mesh["n"])[:-1])
    a.add_collection(
        LineCollection(
            edges, linewidths=0.31, colors="#203E4A", capstyle="round", joinstyle="round"
        )
    )
    a.set(xlim=(-60, 60), ylim=(-39, 34), aspect="equal")
    a.axis("off")


def installation(a, r):
    h, c, d, w = r.H_mm, r.C_mm, r.D_mm, r.W_mm
    a.add_patch(Rectangle((-150, 0), 300, h, fc="#E8F1F2", ec="none"))
    a.plot([-150, -150, 150, 150], [h, 0, 0, h], color="#526873", lw=0.58)
    a.plot([-150, 150], [h, h], color="#76A8B0", lw=0.55)
    a.add_patch(Rectangle((-w / 2, c), w, h - c, fc="#8097A2", lw=0))
    a.add_patch(Rectangle((-d / 2, c), d, w, fc="#086E74", lw=0))
    a.plot([-150, -d / 2], [r.z_mm] * 2, color="#086E74", lw=0.36, ls=(0, (2, 1.6)))
    a.plot([d / 2, 150], [r.z_mm] * 2, color="#086E74", lw=0.36, ls=(0, (2, 1.6)))
    a.set(xlim=(-158, 158), ylim=(-7, 397), aspect="equal")
    a.axis("off")


def geometry(data, r, cy, rows):
    x, w = COLUMNS[0]
    y = cy - 14.35
    n_hit = sum(o["inside_10pct"] == "True" for o in rows if o["case"] == r.case)
    label(x, y + 1.08, r.case, 7, True)
    label(x + 5.55, y + 1.08, f"Target  {r.target_W:#.5g} W", 7, True)
    label(x + w - 0.05, y + 1.08, f"{n_hit}/3 in band", 6.65, False, "right")
    with np.load(data / f"{r.case}_step_projection.npz", allow_pickle=False) as v:
        ax = box(x + 1.12, y + 2.22, 28.56, 17.38)
        cad(ax, v)
    # The CAD scale and zoom window are constant down their respective columns.
    if cy == ROWS[0]:
        ax.plot([-59, -39], [-33, -33], lw=0.9, color=TEXT, solid_capstyle="butt", clip_on=False)
        ax.text(-49, -30, "20 mm", size=6.35, ha="center", va="bottom")
    installation(box(x + 33.75, y + 2.63, 12.85, 16.44), r)
    xl = [x, x + 16.97, x + w - 0.05]
    for row, strings in [
        (20.61, [f"$D$  {r.D_mm:.1f} mm", f"$W$  {r.W_mm:.1f} mm", f"$E$  {r.E_mm:.2f} mm"]),
        (24.04, [f"$H$  {r.H_mm:.1f} mm", f"$C$  {r.C_mm:.1f} mm", f"θ  {r.pitch_deg:.1f}°"]),
        (27.48, [f"{r.rpm:.2f} rpm", f"Re  {r.Re:.2f}", f"{r.cells / 1e6:.2f} M cells"]),
    ]:
        for i, txt in enumerate(strings):
            label(
                xl[i],
                y + row,
                txt,
                6.8 if row > 26 else 6.70,
                bold=row > 26,
                align="right" if i == 2 else "left",
            )


def topology(pack, k):
    xy = pack[k + "_points"]
    return mtri.Triangulation(xy[:, 0], xy[:, 1], pack[k + "_triangles"])


def map_field(a, tri, values, cmap, norm, ext, boundaries):
    if not np.isfinite(values).all() or values.max() > norm.vmax or values.min() < norm.vmin:
        raise ValueError("Map would clip the data")
    a.tripcolor(
        tri,
        facecolors=values,
        cmap=cmap,
        norm=norm,
        shading="flat",
        edgecolors="none",
        antialiased=False,
        rasterized=True,
        zorder=0,
    )
    a.add_collection(
        LineCollection(boundaries, linewidths=0.28, colors="#344653", zorder=4, capstyle="round")
    )
    a.set(xlim=ext[:2], ylim=ext[2:], aspect="equal")
    a.axis("off")


def speed_and_pressure(data, r, cy):
    with np.load(data / f"{r.case}_sections.npz", allow_pickle=False) as v:
        x, w = COLUMNS[1]
        h = w * r.H_mm / 300
        a = box(x, cy - h / 2, w, h)
        map_field(
            a,
            topology(v, "xz"),
            v["xz_speed"] / r.tip_m_s,
            SPEED,
            UNORM,
            [-150, 150, 0, r.H_mm],
            v["xz_boundary"],
        )
        xz_u = np.ma.masked_invalid(v["xz_u"])
        xz_v = np.ma.masked_invalid(v["xz_v"])
        # Suppress only streamlines in nearly stagnant regions, never their raster values.
        weak = np.ma.hypot(xz_u, xz_v) < 0.001 * r.tip_m_s
        a.streamplot(
            v["xz_x"],
            v["xz_y"],
            np.ma.masked_where(weak, xz_u),
            np.ma.masked_where(weak, xz_v),
            density=(0.68, 0.80),
            arrowsize=0.38,
            linewidth=0.36,
            color="#F8FCFE",
            maxlength=3.6,
            minlength=0.105,
            zorder=2,
            integration_direction="both",
            arrowstyle="-|>",
        )
        # The full-width sections in b and c share the 300 mm tank diameter.
        tri = topology(v, "xy")
        x, w = COLUMNS[2]
        b = box(x, cy - w / 2, w, w)
        map_field(
            b,
            tri,
            v["xy_speed"] / r.tip_m_s,
            SPEED,
            UNORM,
            [-150, 150, -150, 150],
            v["xy_boundary"],
        )
        nodes = tri.triangles.ravel()
        average = np.bincount(nodes, weights=np.repeat(v["xy_speed"] / r.tip_m_s, 3)) / np.bincount(
            nodes
        )
        b.tricontour(
            tri,
            average,
            levels=[0.2, 0.4, 0.6, 0.8],
            colors="white",
            linewidths=0.33,
            alpha=0.72,
            zorder=3,
        )
        for mx in [-1, 1]:
            for my in [-1, 1]:
                b.plot(
                    np.array([55, 75, 75]) * mx,
                    np.array([75, 75, 55]) * my,
                    lw=0.56,
                    zorder=6,
                    color="white",
                    solid_capstyle="butt",
                    solid_joinstyle="miter",
                )
        x, w = COLUMNS[3]
        a = box(x, cy - w / 2, w, w)
        cp = v["xy_pressure"] / (0.5 * 1000 * r.tip_m_s**2)
        map_field(a, tri, cp, PRESS, PNORM, [-75, 75, -75, 75], v["xy_boundary"])
        if cy == ROWS[0]:
            a.plot([-68, -43], [-66, -66], lw=0.94, color=TEXT, solid_capstyle="butt", zorder=6)
            a.text(-55.5, -63, "25 mm", size=6.35, ha="center", va="bottom", zorder=7)


def colorbar(x, y, w, norm, cmap, ticks, labels):
    a = box(x, y, w, 2.60)
    c = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=a, orientation="horizontal")
    c.set_ticks(ticks, labels=labels)
    c.ax.minorticks_off()
    c.ax.tick_params(length=1.75, pad=1.50, labelsize=6.30, width=0.52)
    c.outline.set_edgecolor(TICK)
    c.outline.set_linewidth(0.28)
    c.solids.set_rasterized(False)
    c.solids.set_edgecolor("face")
    c.solids.set_linewidth(0.22)


def torques(r, cy, hist):
    # Signed integrated forces, converted to physical mN m and averaged over
    # the final 50 updates at each 200-iteration checkpoint.
    history = [v for v in hist if v["case"] == r.case and v["speed"] == "nominal"]
    steps = np.array([int(o["step"]) for o in history])
    rotor = np.array([float(o["rotor_mNm"]) for o in history])
    stator = -np.array([float(o["stationary_mNm"]) for o in history])
    assert np.array_equal(steps, np.arange(200, steps[-1] + 1, 200))
    x, w = COLUMNS[4]
    bottom = 10.22 if cy == ROWS[-1] else 10.65
    top = -13.16
    ax = box(x + 6.32, cy + top, w - 6.82, bottom - top)
    ymax, spacing = {
        "S1": (10, 2),
        "S2": (40, 10),
        "S3": (150, 50),
        "S4": (400, 100),
        "S5": (750, 250),
    }[r.case]
    ymin = -25 if r.case == "S5" else 0
    xmax, ticks = (
        (7070, [0, 2000, 4000, 6000]) if steps[-1] <= 7000 else (10550, [0, 3000, 6000, 9000])
    )
    assert (
        max(rotor.max(), stator.max()) < ymax
        and min(rotor.min(), stator.min()) >= ymin
        and steps[-1] < xmax
    )
    ax.plot(steps, rotor, color=TORQUE1, lw=1.04)
    ax.plot(steps, stator, color=TORQUE2, lw=1.04, ls=(0, (3.4, 1.6)))
    ax.set(xlim=(0, xmax), ylim=(ymin, ymax), xticks=ticks, yticks=np.arange(0, ymax + 1, spacing))
    ax.tick_params(labelsize=6.35, length=1.85, pad=1.3)
    ax.spines[["top", "right"]].set_visible(False)
    label(x + w - 0.80, cy - 11.97, f"{rotor[-1]:.2f} mN·m", 6.88, True, "right")
    label(x + w - 0.80, cy - 8.48, f"{steps[-1]:,} iterations", 6.55, align="right")


def keys():
    label(0.90, 156.63, "Unbaffled tank, Ø300 mm", 6.8, True)
    label(0.90, 160.29, "Fluent at nominal speed (b–e)", 6.6)
    wide = mpl.rcParams["font.family"][0] == FALLBACK
    label(45.2 if wide else 47.2, 158.32, "Speed / tip speed", 6.50, True)
    colorbar(
        67.72,
        155.36,
        29.7,
        UNORM,
        SPEED,
        [0, 0.2, 0.4, 0.6, 0.8, 1.01],
        ["0", "0.2", "0.4", "0.6", "0.8", "1.01"],
    )
    key_x = 100.7 if wide else 101.1
    label(key_x, 156.63, "Pressure", 6.47, True)
    label(key_x, 160.29, "coefficient", 6.47, True)
    colorbar(
        114.9,
        155.36,
        27.60,
        PNORM,
        PRESS,
        [-5, -1, -0.2, 0, 0.2, 1, 5],
        ["−5", "−1", "−0.2", "0", "0.2", "1", "5"],
    )
    rule(146.20, 156.63, 152.45, lw=1.15, color=TORQUE1)
    label(153.64, 156.63, "Impeller", 6.47)
    rule(146.20, 160.29, 152.45, lw=1.15, color=TORQUE2, ls=(0, (3.4, 1.6)))
    label(153.64, 160.29, "− Stationary walls", 6.47)


def powers(rows):
    wide = mpl.rcParams["font.family"][0] == FALLBACK
    hit = sum(d["inside_10pct"] == "True" for d in rows)
    assert hit == 14 and len(rows) == 15
    fully = sum(
        all(v["inside_10pct"] == "True" for v in rows if v["case"] == case)
        for case in sorted({r["case"] for r in rows})
    )
    assert fully == 4
    label(81.30, 165.42, f"{fully}/5 designs within ±10% at all speeds", 6.58, False, "right")
    heading(0.85, 165.42, "f", "Shaft power and checks")
    label(
        108.50,
        165.42,
        f"{sum(d['qualified'] == 'True' for d in rows)}/{len(rows)} qualified",
        6.8,
        True,
        "right",
    )
    heading(111.05, 165.42, "g", "Deviation from target (%)")
    label(182.05, 165.42, f"{hit}/{len(rows)} within ±10%", 6.80, True, "right")
    centers = [4.65, 15.35, 27.08, 43.15, 59.50, 72.75, 85.60, 101.45]
    for i, (first, second) in enumerate(
        [
            ("Case", ""),
            ("Setting", ""),
            ("Speed", "(rpm)"),
            ("Surrogate", "(W)"),
            ("Fluent", "(W)"),
            ("", ""),
            ("Continuity", "residual"),
            ("Imbalance", "(%)"),
        ]
    ):
        if not first:
            continue
        label(centers[i], 170.15 if second else 171.74, first, 6.40, True, "center")
        if i == 6:
            # Leave enough room for the superscript on wider typefaces.
            offsets = (-1.6, 2.75, 4.67) if wide else (-1.21, 2.22, 3.82)
            label(centers[i] + offsets[0], 173.39, "(×10", 6.1, align="center")
            label(centers[i] + offsets[1], 172.67, "−6", 5.65, align="center")
            label(centers[i] + offsets[2], 173.39, ")", 6.1, align="center")
        elif second:
            label(centers[i], 173.33, second, 6.15, False, "center")
    mark(35.90, 170.28, True)
    mark(53.78, 170.28, False)
    label(72.05, 171.63, "N", 7, align="center", style="italic")
    label(73.70, 172.4, "P", 5.80, align="center")
    ymin, ymax = 175.55, 239.0
    dy = (ymax - ymin) / 5
    yrows = [ymin + dy * (k // 3 + 0.5) + 3.98 * (k % 3 - 1) for k in range(15)]
    # Heavy top/bottom rules, slightly lighter stroke weights for the group breaks.
    # Each rule is opaque black, with no dash pattern or vertical grid.
    rule(0.85, 167.86, 108.72, lw=0.78, ls="-")
    for j, weight in enumerate((0.62, 0.5, 0.5, 0.5, 0.5, 0.78)):
        rule(0.85, ymin + dy * j, 108.72, lw=weight, ls="-")
    x0, x1 = 111.05, 182.12
    lo, hi = -10.95, 14.35

    def trans(x):
        return x0 + (x - lo) / (hi - lo) * (x1 - x0)

    a = box(x0, ymin, x1 - x0, ymax - ymin)
    a.set(xlim=(lo, hi), ylim=(ymax, ymin))
    a.axis("off")
    bg = "#EFF5F5"
    a.axvspan(-10, 10, color=bg, ec="none", zorder=-3)
    a.axvline(0, lw=0.55, color="#222222", zorder=-1)
    for x in (-10, 10):
        a.axvline(x, lw=0.62, color="#151515", ls=(0, (3, 2)), zorder=-1)
    for x in [-10, -5, 0, 5, 10]:
        xp = trans(x)
        rule(xp, ymin, xp, ymin - 0.76, lw=0.48, color=TICK)
        label(xp, 171.96, f"{x:+d}".replace("-", "−") if x else "0", 6.6, align="center")
    rule(x0, ymin, x1, color=TICK)
    for k, (y, d) in enumerate(zip(yrows, rows)):
        if k % 3 == 1:
            label(centers[0], y, d["case"], 7, True, "center")
        label(centers[1], y, MODE[d["speed"]], 6.50, align="center")
        label(centers[2], y, f"{float(d['rpm']):.2f}", 6.65, align="center")
        for i, key in enumerate(("predicted_W", "Fluent_W")):
            label(centers[3 + i], y, f"{float(d[key]):#.5g}", 6.78, bool(i), "center")
        label(centers[5], y, f"{float(d['Np']):.3f}", 6.65, align="center")
        label(centers[6], y, f"{float(d['continuity']) * 1e6:.2f}", 6.65, align="center")
        label(centers[7], y, f"{float(d['imbalance_pct']):.2f}", 6.65, align="center")
        v1, v2 = [float(d[q + "_pct"]) for q in ("predicted", "Fluent")]
        assert lo < v1 < v2 < hi
        a.plot([v1, v2], [y, y], lw=0.84, color="#425B66", zorder=1)
        mark(trans(v1), y, True)
        mark(trans(v2), y, False)
        for v, is_cfd in ((v1, False), (v2, True)):
            sign = 1 if is_cfd and not 7.25 < v < 10 else -1
            mask = (is_cfd and (sign < 0 or -3.2 < v < 0 or (wide and 6.9 < v < 10))) or (
                not is_cfd and 0 < v < 3.1
            )
            label(
                trans(v) + sign * (1.27 if is_cfd and 6.9 < v < 7.3 else 1.56),
                y,
                f"{v:+.2f}".replace("-", "−"),
                6.55,
                bold=is_cfd,
                align="left" if sign == 1 else "right",
                bbox=dict(facecolor=bg, edgecolor="none", pad=0.7) if mask else None,
            )


@mpl.rc_context()
def render(data, folder):
    global fig
    type_setup()
    designs, rows, hist = read_inputs(data)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white", dpi=165)
    for (x, w), code, title in zip(
        COLUMNS,
        "abcde",
        (
            "Impeller design",
            "Meridional flow",
            "Blade-plane speed",
            "Blade-plane pressure",
            "Torque (mN·m) vs iteration",
        ),
    ):
        heading(x, 2.40, code, title)
    for r, y in zip(designs, ROWS):
        geometry(data, r, y, rows)
        speed_and_pressure(data, r, y)
        torques(r, y, hist)
    keys()
    powers(rows)
    folder.mkdir(exist_ok=True, parents=True)
    image = folder / "cases_fluent"
    fig.savefig(
        image.with_suffix(".pdf"),
        dpi=600,
        metadata={
            "Title": "ImpellerDiff designs and Fluent verification at three speeds",
            "Subject": "S1 through S5. Nominal flow, 15 qualified operating points at three speeds, 14 within 10% of target.",
            "Creator": "Matplotlib, public Fluent results and STEP projections",
        },
    )
    fig.savefig(image.with_suffix(".svg"), dpi=600)
    fig.savefig(image.with_suffix(".png"), dpi=600)
    plt.close(fig)
    print("Rendered", folder, flush=True)
