"""Spatial panels for reference impeller G1 at the Reynolds numbers in Figure 3.

G1_maps.npz contains compact plotting grids. Arrays are indexed by height
then horizontal position, starting at the bottom left. Panel f samples the
22.5-degree vertical cut of each saved steady solution. The 400 by 500 sample
centres have spacing T/400. Each value is the original float32 axial velocity
of the containing cut triangle divided by tip speed. No smoothing is applied.
Sampling can miss subpixel features and cannot reproduce cell integrals.

Panel j uses the reviewed native strain-rate exports. Cells were grouped
by centroid in 100 equal radial intervals and 200 equal height intervals.
phi_relative is the bin dissipation power per bin volume, divided by the
whole-tank power per volume. The normalized grids and totals retain float64
precision. NaNs in both sets of grids denote locations without liquid data.
The color limits affect display only. The archive omits the 3-D fields.

Panels r and v use spatial_bins_50.csv, with equal-area radial annuli.
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure


def _fields(data, tables):
    energy = pd.read_csv(tables / "table_S11.csv").set_index("Re")
    bins = pd.read_csv(data / "spatial_bins_50.csv")
    if len(bins) != 720 or bins.duplicated(["case", "z_band", "r_band"]).any():
        raise ValueError("Expected 720 unique spatial bins")
    result = {"f": {}, "j": {}, "r": {}, "v": {}}
    with np.load(data / "G1_maps.npz", allow_pickle=False) as maps:
        for re in (10, 50):
            values = maps[f"uz_tip_{re}"]
            if values.shape != (500, 400) or not np.isfinite(values).any():
                raise ValueError(f"Invalid G1 velocity grid at Re={re}")
            result["f"][re] = values
        for re in (5, 20, 50):
            values = maps[f"phi_relative_{re}"]
            if values.shape != (200, 100) or not np.nanmin(values) > 0:
                raise ValueError(f"Invalid G1 dissipation grid at Re={re}")
            np.testing.assert_allclose(
                maps[f"power_W_{re}"], energy.loc[re, "dissipation_G1_W"], rtol=1e-9
            )
            result["j"][re] = values
    for re in (10, 40, 80):
        subset = bins[bins["case"] == f"P{re}_G1"]
        for letter, key in [("r", "never_left_at_turn50_pct"), ("v", "mean_relative")]:
            block = subset.pivot(index="z_band", columns="r_band", values=key)
            values = block.reindex(index=range(24), columns=range(10)).to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Missing {key} bin for Re={re}")
            result[letter][re] = values
    return result


def _draw(fig, fields, letter, title, note, cmap, norm, ticks, extend="neither"):
    # All lengths in inches so that r/T and z/T have equal physical scale.
    width, height = fig.get_size_inches()
    left = 0 if letter in ("f", "r") else width / 2
    top = height if letter in ("f", "j") else height / 2
    h = 2.63
    w = h * (0.80 if letter == "f" else 0.40)
    fig.text(
        (left + 0.30) / width,
        (top - 0.33) / height,
        f"({letter})  {title}",
        fontsize=12,
        weight="bold",
    )
    fig.text((left + 0.30) / width, (top - 0.58) / height, note, fontsize=9, color="#455D6F")
    y = top - 3.64
    for i, (re, field) in enumerate(fields.items()):
        x = left + 0.78 + i * (4.46 - w) / (len(fields) - 1)
        ax = fig.add_axes([x / width, y / height, w / width, h / height])
        ax.set_title(f"Re = {re}", fontsize=9.6, pad=6)
        if letter in ("r", "v"):
            radius = 0.5 * np.sqrt(np.linspace(0, 1, 11))
            z = np.linspace(0, 1.25, 25)
            artist = ax.pcolormesh(
                radius, z, field, shading="flat", cmap=cmap, norm=norm, rasterized=True
            )
            for level in (1.25 / 3, 2.5 / 3):
                ax.axhline(level, color="white", lw=1.6)
                ax.axhline(level, color="#263849", lw=0.9, ls=(0, (3, 2)))
        else:
            start = -0.5 if letter == "f" else 0
            artist = ax.imshow(
                field,
                extent=(start, 0.5, 0, 1.25),
                origin="lower",
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
            )
        ax.set_aspect("equal")
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1, 1.25])
        if i == 0:
            ax.set_ylabel("z / T")
        else:
            ax.tick_params(labelleft=False)
        if letter == "f":
            ax.set_xticks([-0.5, 0, 0.5])
            ax.set_xlabel("s / T")
        else:
            ax.set_xticks([0, 0.25, 0.5], ["0", "0.25", "0.5"])
            ax.set_xlabel("r / T")
    bar = fig.add_axes([(left + 5.49) / width, y / height, 0.12 / width, h / height])
    fig.colorbar(artist, cax=bar, ticks=ticks, extend=extend)
    bar.minorticks_off()


def render(data: Path, tables: Path, dest: Path) -> None:
    """Save spatial_panels.pdf and spatial_panels.png after table generation."""
    fields = _fields(data, tables)
    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.edgecolor": "#526A7B",
            "axes.linewidth": 0.6,
            "axes.labelcolor": "#183043",
            "text.color": "#183043",
            "xtick.color": "#183043",
            "ytick.color": "#183043",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.1,
        }
    ):
        fig = Figure(figsize=(12.8, 8.7), facecolor="white")
        _draw(
            fig,
            fields["f"],
            "f",
            "Axial velocity in G1",
            "Vertical cut at 22.5°  •  Axial velocity / tip speed  •  Upward positive",
            "RdBu_r",
            Normalize(-0.12, 0.12),
            [-0.12, -0.06, 0, 0.06, 0.12],
            "both",
        )
        _draw(
            fig,
            fields["j"],
            "j",
            "Viscous dissipation in G1",
            "Azimuthal average  •  Local dissipation rate / tank mean",
            "magma",
            LogNorm(1e-3, 1e3),
            [10.0**i for i in range(-3, 4)],
            "min",
        )
        _draw(
            fig,
            fields["r"],
            "r",
            "Particle retention at turn 50",
            "G1 particles in each bin that never left their initial layer (%)",
            "viridis",
            Normalize(0, 100),
            [0, 25, 50, 75, 100],
        )
        _draw(
            fig,
            fields["v"],
            "v",
            "Tracer concentration at turn 50",
            "G1 at matched shaft power  •  Local tracer concentration / tank mean",
            "RdYlBu_r",
            Normalize(0, 4),
            [0, 1, 2, 3, 4],
        )
        dest.mkdir(parents=True, exist_ok=True)
        for suffix in ("pdf", "png"):
            fig.savefig(dest / f"spatial_panels.{suffix}", dpi=250)
