"""Reduce steady-flow case records for Figure 3a-p and Tables S10-S12.

Inputs are integrated CFD observables. The study and spatial modules add the
primary model comparison and reference-impeller maps.
Only the central control surface and the 0.05D shells have case-level inputs.
"""

import csv
import math
from itertools import product
from pathlib import Path

RE = (5, 10, 20, 40, 50, 60, 70, 80, 100)
GEOMETRY = {
    "G1": (30, 4.50),
    "G2": (25, 4.50),
    "G3": (35, 4.50),
    "G4": (30, 4.25),
    "G5": (30, 4.75),
}
CROSSED_RE = (10, 40, 80)
WIDTHS = (4.25, 4.50, 4.75)
REGIONS = ("rotor", "wall", "bulk")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _close(actual, expected, label):
    # Case summaries were saved to 13 significant digits.
    _check(
        math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9),
        f"{label}: {actual} differs from {expected}",
    )


def _load(path, keys, expected):
    """Index the full design, rejecting duplicates and incomplete grids."""
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as fp:
        for n, row in enumerate(csv.DictReader(fp), 2):
            where = f"{path.name} line {n}"
            _check(None not in row and None not in row.values(), f"{where}: ragged row")
            for name, value in row.items():
                if name in ("geometry", "source", "within_balance", "complete_group"):
                    continue
                if value == "" and name in ("additive_Np", "residual_pct"):
                    continue
                row[name] = float(value)
                _check(math.isfinite(row[name]), f"{where}: nonfinite {name}")
            index = tuple(row[name] for name in keys)
            _check(index not in result, f"{where}: duplicate {index}")
            result[index] = row
    diff = set(expected).symmetric_difference(result)
    _check(not diff, f"{path.name}: missing or unexpected cases {diff}")
    return result


def _sensitivity(y, denominator=None):
    """Equation S5. Use the same total G1 power number for both torque terms."""
    ref = y[0] if denominator is None else denominator
    _check(ref > 0, "G1 normalization requires a positive reference")
    return 3 * (y[2] - y[1]) / ref, 3 * (y[4] - y[3]) / ref


def _contrast(y):
    angle, width = _sensitivity(y)
    return abs(angle) - abs(width)


def _column(rows, name):
    return [row[name] for row in rows]


def _power_and_flow(re, torque, flow):
    for g, t, f in zip(GEOMETRY, torque, flow):
        case = f"{g}, Re={re}"
        _check((t["theta_deg"], t["D_over_W"]) == GEOMETRY[g], case)
        _check(
            0 <= t["continuity"] < 1e-4 and 0 <= t["max_momentum"] <= 1e-5,
            f"{case}: residual limit",
        )
        _check(
            0 <= t["imbalance"] < 0.02
            and 0 <= t["torque_drift"] <= 0.01
            and 0 <= t["torque_cv"] <= 0.01,
            f"{case}: torque convergence",
        )
        _close(t["mu_Pa_s"], 10 / re, f"{case} viscosity")
        _close(t["W_mm"] * t["D_over_W"], 100, f"{case} diameter")
        _close(t["E_mm"], 0.15 * t["W_mm"], f"{case} blade thickness")
        _close(t["Np_p"] + t["Np_v"], t["Np_final"], f"{case} torque")
        fractions = [f[k] for k in ("tank_Kz", "tank_Kr", "tank_Kphi")]
        _check(min(fractions) >= 0, f"{case}: negative kinetic energy fraction")
        _close(sum(fractions), 1, f"{case} kinetic energy fractions")

    np = _column(torque, "Np_final")
    p = _sensitivity(_column(torque, "Np_p"), np[0])
    v = _sensitivity(_column(torque, "Np_v"), np[0])
    angle, width = _sensitivity(np)
    _close(p[0] + v[0], angle, f"Re={re} angle sensitivity")
    _close(p[1] + v[1], width, f"Re={re} width sensitivity")
    q = [f["side_plus_L_s"] - f["side_minus_L_s"] for f in flow]
    for g, net, f in zip(GEOMETRY, q, flow):
        _close(net, f["side_net_L_s"], f"{g}, Re={re} discharge")
    s10 = dict(
        Re=re,
        Np_G1=np[0],
        S_theta_pressure=p[0],
        S_theta_viscous=v[0],
        S_DW_pressure=p[1],
        S_DW_viscous=v[1],
        delta_Np=_contrast(np),
        Q_G1_L_s=q[0],
        delta_Q=_contrast(q),
    )
    f = flow[0]
    profile = dict(
        Re=re,
        abs_S_theta=abs(angle),
        abs_S_DW=abs(width),
        delta_Np_mean50=_contrast(_column(torque, "Np_mean50")),
        axial_G1_pct=100 * f["tank_Kz"],
        radial_G1_pct=100 * f["tank_Kr"],
        azimuthal_G1_pct=100 * f["tank_Kphi"],
        delta_Q_velocity=_contrast(_column(flow, "side_velocity_net_L_s")),
    )
    return s10, profile


def _energy(re, torque, rows):
    # P = Np * rho * N**3 * D**5 at 1000 kg/m^3, 1 rev/s and 0.1 m.
    shaft = [t["Np_final"] * 1000 * 0.1**5 for t in torque]
    heat = [sum(y[k + "_W"] for k in REGIONS) for y in rows]
    errors = [100 * (h / s - 1) for h, s in zip(heat, shaft)]
    accepted = [abs(error) < 5 for error in errors]
    for i, (g, y) in enumerate(zip(GEOMETRY, rows)):
        case = f"{g}, Re={re}"
        _close(shaft[i], y["shaft_W"], f"{case} shaft power")
        _close(heat[i], y["dissipation_W"], f"{case} dissipation")
        _close(errors[i], y["balance_pct"], f"{case} balance")
        _check(str(accepted[i]) == y["within_balance"], f"{case}: balance flag")
        _check(str(all(accepted)) == y["complete_group"], f"{case}: group flag")
    screen = dict(Re=re, within_balance=sum(accepted), complete_group=all(accepted))
    if not all(accepted):
        return screen, None, None

    s11 = dict(
        Re=re,
        shaft_G1_W=shaft[0],
        dissipation_G1_W=heat[0],
        max_abs_balance_pct=max(map(abs, errors)),
    )
    for name in REGIONS:
        s11[name + "_G1_pct"] = 100 * rows[0][name + "_W"] / heat[0]
    s11.update(delta_shaft=_contrast(shaft), delta_dissipation=_contrast(heat))

    # Equation S6. Resolve each directional difference with the sign of
    # the corresponding shaft-power sensitivity before adding regions.
    a, b = _sensitivity(shaft)

    def contribution(values):
        da, db = _sensitivity(values, shaft[0])
        return math.copysign(1, a) * da - math.copysign(1, b) * db

    terms = {k: contribution(_column(rows, k + "_W")) for k in REGIONS}
    terms["gap"] = contribution([s - h for s, h in zip(shaft, heat)])
    _close(sum(terms.values()), s11["delta_shaft"], f"Re={re} regional closure")
    return screen, s11, terms


def _interaction(re, grid, base):
    """Equation S7. Normalize all reductions by the same total central value."""
    center = grid[re, 30, 4.50]["Np_final"]
    corners = []
    for theta, w in product((25, 30, 35), WIDTHS):
        row = grid[re, theta, w]
        tag = f"Re={re}, angle={theta}, D/W={w}"
        _close(row["Np_final"], row["Np_p"] + row["Np_v"], tag)
        if theta == 30 or w == 4.50:
            g = row["geometry"]
            _check(row["source"] == "original" and GEOMETRY.get(g) == (theta, w), tag)
            for field in ("Np_final", "Np_p", "Np_v"):
                _close(row[field], base[re, g][field], f"{tag} reused {field}")
            continue
        _check(row["source"] == "new", f"{tag}: expected an additional corner")
        additive = grid[re, theta, 4.50]["Np_final"] + grid[re, 30, w]["Np_final"] - center
        residual = 100 * (row["Np_final"] - additive) / center
        _close(additive, row["additive_Np"], f"{tag} additive estimate")
        _close(residual, row["residual_pct"], f"{tag} corner residual")
        corners.append(
            dict(Re=re, theta_deg=theta, D_over_W=w, additive_Np=additive, residual_pct=residual)
        )

    def reductions(field):
        return [100 * (grid[re, 25, w][field] - grid[re, 35, w][field]) / center for w in WIDTHS]

    wide, middle, narrow = reductions("Np_final")
    p, v = reductions("Np_p"), reductions("Np_v")
    pressure, viscous = p[0] - p[2], v[0] - v[2]
    _close(pressure + viscous, wide - narrow, f"Re={re} interaction closure")
    s12 = dict(
        Re=re,
        reduction_425_pct=wide,
        reduction_450_pct=middle,
        reduction_475_pct=narrow,
        interaction_pp=wide - narrow,
        pressure_pp=pressure,
        viscous_pp=viscous,
        max_abs_residual_pct=max(abs(x["residual_pct"]) for x in corners),
    )
    return s12, corners


def run(data: Path, out: Path) -> None:
    """Write numerical tables and diagnostics after all input checks pass."""

    def base(name):
        return _load(data / name, ("Re", "geometry"), product(RE, GEOMETRY))

    torque = base("torque.csv")
    flow = base("discharge.csv")
    heat = base("dissipation.csv")
    grid = _load(
        data / "interaction.csv",
        ("Re", "theta_deg", "D_over_W"),
        product(CROSSED_RE, (25, 30, 35), WIDTHS),
    )
    surfaces = _load(
        data / "control_surfaces.csv",
        ("Re", "radius_D"),
        product((10, 20, 40, 50), (0.55, 0.60, 0.65)),
    )
    shells = _load(
        data / "regional_contributions.csv", ("distance_D",), [(0.025,), (0.05,), (0.10,)]
    )
    s10, s11, s12, profiles, screens, corners = [], [], [], [], [], []
    contributions = {}
    for re in RE:
        batch = [[source[re, g] for g in GEOMETRY] for source in (torque, flow, heat)]
        power, profile = _power_and_flow(re, batch[0], batch[1])
        if (re, 0.60) in surfaces:
            center = surfaces[re, 0.60]
            _close(power["delta_Q"], center["delta_Q"], f"Re={re} surface flux")
            _close(profile["delta_Q_velocity"], center["delta_Q_vel"], f"Re={re} velocity")
        s10.append(power)
        profiles.append(profile)
        screen, energy, terms = _energy(re, batch[0], batch[2])
        screens.append(screen)
        if energy is not None:
            s11.append(energy)
            contributions[re] = terms
        if re in CROSSED_RE:
            interaction, extra = _interaction(re, grid, torque)
            s12.append(interaction)
            corners.extend(extra)

    _check(40 in contributions and 50 in contributions, "Incomplete Re=40 or 50 group")
    change = {k: contributions[50][k] - contributions[40][k] for k in contributions[40]}
    for k, value in change.items():
        _close(value, shells[0.05,][k], f"0.05D change in {k}")
    for (thickness,), row in shells.items():
        _close(
            sum(row[k] for k in REGIONS), row["delta_volume_on_shaft"], f"{thickness}D regional sum"
        )
        _close(sum(change.values()), row["delta_shaft"], f"{thickness}D shaft change")
        _close(
            row["delta_volume_on_shaft"] + row["gap"], row["delta_shaft"], f"{thickness}D closure"
        )

    results = {
        "table_S10.csv": s10,
        "table_S11.csv": s11,
        "table_S12.csv": s12,
        "flow_profiles.csv": profiles,
        "energy_screen.csv": screens,
        "regional_change.csv": [
            dict(
                Re_start=40, Re_end=50, distance_D=0.05, **change, delta_shaft=sum(change.values())
            )
        ],
        "corner_residuals.csv": corners,
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, records in results.items():
        with (out / name).open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            for row in records:
                writer.writerow(
                    {k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()}
                )
