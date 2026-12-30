"""Compare the primary model with the controlled Fluent series at matched Re."""

from pathlib import Path

from impellerdiff.paths import CONTROLLED

from . import steady, transport


def _comparison(data, dest):
    import numpy as np
    import pandas as pd

    from impellerdiff.forward import load_predictor

    # Use the dimensionless power number directly. These cases vary viscosity at 60 rpm.
    df = pd.read_csv(data / "torque.csv")
    w = df.D_over_W
    ones = np.ones(len(df))
    raw = np.column_stack(
        (3 * ones, 1.25 * ones, 3.5 * ones, w, w, 0.15 * ones, np.radians(df.theta_deg), df.Re)
    )
    df["Np_surrogate"] = load_predictor().predict(raw)
    out = pd.read_csv(dest / "table_S10.csv").set_index("Re")[["delta_Np"]]
    out.columns = ["Fluent"]
    for source, key in [("Np_final", "Fluent"), ("Np_surrogate", "surrogate")]:
        v = df.pivot(index="Re", columns="geometry", values=source)
        contrast = 3 * ((v.G3 - v.G2).abs() - (v.G5 - v.G4).abs()) / v.G1
        if key == "Fluent":
            np.testing.assert_allclose(contrast, out.Fluent, rtol=1e-7)
        else:
            out[key] = contrast
    out.to_csv(dest / "power_contrasts.csv", float_format="%.10g", lineterminator="\n")
    df[["geometry", "Re", "Np_final", "Np_surrogate"]].to_csv(
        dest / "model_comparison.csv", index=False, float_format="%.10g", lineterminator="\n"
    )


def run(dest: Path):
    """Reduce the six studies using the archived per-case measurements."""
    steady.run(CONTROLLED, dest)
    transport.run(CONTROLLED, dest)
    _comparison(CONTROLLED, dest)
    print("Tables S10–S14: 45 base flows, 12 extra corners and 15 matched-power cases.")


def plot(dest: Path):
    """Recompute the tables and plot the corresponding quantitative panels."""
    run(dest)
    plot_tables(dest)


def plot_tables(dest: Path):
    """Render a completed run without repeating the numerical analysis."""
    import pandas as pd
    from matplotlib.figure import Figure

    from experiments.figures import controlled, spatial

    controlled.render(CONTROLLED, dest, dest)
    spatial.render(CONTROLLED, dest, dest)
    contrast = pd.read_csv(dest / "power_contrasts.csv")
    fig = Figure(figsize=(5.8, 3.8), layout="constrained")
    ax = fig.subplots()
    ax.axhline(0, lw=0.8, color="#485965")
    ax.plot(contrast.Re, contrast.Fluent, "s-", color="#008377", label="Fluent")
    ax.plot(
        contrast.Re,
        contrast.surrogate,
        "o--",
        color="#21639A",
        label="Surrogate",
        markerfacecolor="white",
    )
    ax.set(xlabel="Reynolds number", ylabel="Power number sensitivity contrast, Δ")
    ax.set_title("(b)  Model and Fluent comparison", loc="left", weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    for suffix in ("png", "pdf"):
        fig.savefig(dest / f"power_contrasts.{suffix}", dpi=240)
