"""Recompute particle exchange and matched-power mixing from archived summaries.

The tracer curves include whole turns and selected endpoint samples. They
locate the reported crossing. Checking every intervening solver step would
require the original full histories. The one-turn bound used here is the
maximum recorded in the separate per-case summary.
"""

import csv
import math
from pathlib import Path

GEOMETRIES = ("G1", "G2", "G3", "G4", "G5")
RE = (5, 10, 20, 40, 50, 60, 70, 80, 100)
REFERENCE_RE = (10, 40, 80)
LAYERS = ("bottom", "middle", "top")
STEPS_PER_TURN = 720
COV_LIMIT = 0.05


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check(value, expected, label):
    if not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{label}: computed {value}, expected {expected}")


def _index(data, filename, *keys):
    """Read identifiers as strings and all measurements as finite numbers."""
    result = {}
    with (data / filename).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            for col in row:
                if col not in ("geometry", "case"):
                    row[col] = float(row[col])
                    _require(math.isfinite(row[col]), f"{filename}: invalid {col}")
            key = tuple(row[col] for col in keys)
            _require(key not in result, f"{filename}: duplicate row {key}")
            result[key] = row
    return result


def _save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()}
            )


def _change(value, baseline):
    return 100 * (value / baseline - 1)


def _exchange(data, particles):
    """Compare each geometry to itself at Re = 40, as in Figure 3t."""
    discharge = _index(data, "discharge.csv", "geometry", "Re")
    history = _index(data, "retention_history.csv", "geometry", "Re", "turn")
    control = _index(data, "swirl_control.csv", "geometry")
    cases = {(g, re) for g in GEOMETRIES for re in RE}
    _require(particles.keys() == cases == discharge.keys(), "Expected 45 base flows")
    _require(
        history.keys() == {(g, re, t) for g, re in cases for t in range(51)},
        "Expected retention at turns 0 through 50 for each flow",
    )
    _require(control.keys() == {(g,) for g in GEOMETRIES}, "Missing swirl controls")
    for (g,), c in control.items():
        _require(
            0 <= c["deep30_pct"] <= c["deep15_pct"] <= c["exit_pct"] <= 100,
            f"{g}: inconsistent swirl control",
        )

    rows = []
    for g, re in sorted(cases, key=lambda key: (key[1], key[0])):
        p, q = particles[g, re], discharge[g, re]
        label = f"{g}, Re={re}"
        _require(
            sum(p[f"{k}_n"] for k in LAYERS) == p["n"] == 40000,
            f"{label}: incorrect initial particle count",
        )
        _require(
            0 <= p["deep30_pct"] <= p["deep15_pct"] <= p["leave_pct"] <= 100,
            f"{label}: inconsistent penetration depths",
        )
        for layer in LAYERS:
            col = f"{layer}_retained_pct"
            values = [history[g, re, t][col] for t in range(51)]
            _require(
                values[0] == 100
                and values[-1] >= 0
                and all(a >= b for a, b in zip(values, values[1:])),
                f"{label}: invalid {layer} first-exit history",
            )
            _check(values[-1], p[col], f"{label}: {col}")
        retained = sum(p[f"{k}_n"] * p[f"{k}_retained_pct"] for k in LAYERS) / p["n"]
        _check(100 - retained, p["leave_pct"], f"{label}: first exits")
        flow = q["side_plus_L_s"] - q["side_minus_L_s"]
        _check(flow, q["side_net_L_s"], f"{label}: net discharge")
        ref = discharge[g, 40]
        ref_flow = ref["side_plus_L_s"] - ref["side_minus_L_s"]
        rows.append(
            dict(
                geometry=g,
                Re=re,
                deep30_pct=p["deep30_pct"],
                net_discharge_L_s=flow,
                deep30_change_pct=_change(p["deep30_pct"], particles[g, 40]["deep30_pct"]),
                discharge_change_pct=_change(flow, ref_flow),
            )
        )
    return rows


def _layers(data, particles):
    """Aggregate the same bins by particle count for retention and volume for tracer."""
    bins = _index(data, "spatial_bins_50.csv", "case", "z_band", "r_band")
    expected = {(f"P{re}_G1", z, r) for re in REFERENCE_RE for z in range(24) for r in range(10)}
    _require(bins.keys() == expected, "Expected three G1 grids of 24 by 10 bins")
    rows = []
    for re in REFERENCE_RE:
        case = f"P{re}_G1"
        initial = particles["G1", re]
        current, concentration = {}, {}
        total_count = total_volume = total_tracer = 0
        for k, layer in enumerate(LAYERS):
            band = [bins[case, z, r] for z in range(k * 8, k * 8 + 8) for r in range(10)]
            count = sum(b["particles_at_turn50"] for b in band)
            volume = sum(b["cell_volume_fraction"] for b in band)
            kept = sum(b["particles_at_turn50"] * b["never_left_at_turn50_pct"] / 100 for b in band)
            tracer = sum(b["cell_volume_fraction"] * b["mean_relative"] for b in band)
            _check(
                kept,
                initial[f"{layer}_n"] * initial[f"{layer}_retained_pct"] / 100,
                f"{case}: {layer} retained count",
            )
            current[f"{layer}_current_pct"] = 100 * kept / count
            concentration[f"{layer}_relative_concentration"] = tracer / volume
            total_count += count
            total_volume += volume
            total_tracer += tracer
        _check(total_count, initial["n"], f"{case}: particles")
        _check(total_volume, 1, f"{case}: volume fraction")
        _check(total_tracer, 1, f"{case}: relative concentration")
        rows.append(
            dict(Re=re, **current, top_origin_pct=initial["top_retained_pct"], **concentration)
        )
    return rows


def _crossing(case, summary, samples):
    """Recover t95 from the sampled step bracket, excluding the confirmation turn."""
    dt = 60 / (summary["rpm"] * STEPS_PER_TURN)
    _check(dt, summary["dt_s"], f"{case}: time step")
    for step, sample in samples.items():
        _require(step >= 0 and step.is_integer(), f"{case}: invalid step index")
        _check(step * dt, sample["physical_s"], f"{case}: step {step} clock")
        _check(step / STEPS_PER_TURN, sample["turn"], f"{case}: step {step} turn")
    hit = min((s for s, row in samples.items() if row["CoV"] <= COV_LIMIT), default=None)
    _require(hit is not None and hit - 1 in samples, f"{case}: missing crossing bracket")
    _check(samples[hit - 1]["CoV"], summary["CoV_previous"], f"{case}: previous CoV")
    _check(samples[hit]["CoV"], summary["CoV_hit"], f"{case}: crossing CoV")
    end = hit + STEPS_PER_TURN
    _require(end in samples, f"{case}: missing confirmation endpoint")
    bound = summary["max_confirmation_CoV"]
    observed = max(row["CoV"] for s, row in samples.items() if hit <= s <= end)
    _require(
        observed <= bound + 1e-12 and bound <= COV_LIMIT,
        f"{case}: inconsistent one-turn confirmation",
    )
    time = hit * dt
    _check(time, summary["t95_s"], f"{case}: time to threshold")
    _check(hit / STEPS_PER_TURN, summary["Nt95"], f"{case}: turns to threshold")
    return time


def _mixing(data):
    """Calculate signed differences against G1 at each of three target powers."""
    cases = _index(data, "mixing.csv", "case")
    samples = {case: {} for (case,) in cases}
    expected = {f"P{re}_{g}" for re in REFERENCE_RE for g in GEOMETRIES}
    _require(samples.keys() == expected, "Expected 15 matched-power cases")
    for (case, step), row in _index(data, "tracer_curves.csv", "case", "step").items():
        samples[case][step] = row
    table, pairs = [], []
    for re in REFERENCE_RE:
        ref = f"P{re}_G1"
        base = cases[ref,]
        target = base["target_W"]
        _check(base["actual_Re"], re, f"{ref}: reference Re")
        _check(base["power_W"], target, f"{ref}: reference power")
        for g in GEOMETRIES:
            case = f"P{re}_{g}"
            point = cases[case,]
            _require(point["geometry"] == g, f"{case}: geometry mismatch")
            _check(point["target_W"], target, f"{case}: target")
            speed = point["rpm"] / 60
            actual_re = 1000 * speed * 0.1**2 / 1.0  # rho N D^2 / mu in SI units
            _check(actual_re, point["actual_Re"], f"{case}: actual Re")
            power = point["power_W"]
            error = _change(power, target)
            _check(error, point["power_error_pct"], f"{case}: power error")
            _require(abs(error) <= 1, f"{case}: outside the matched-power tolerance")
            time = _crossing(case, point, samples[case])
            if g == "G1":
                base_time = time
            change = _change(time, base_time)
            _check(change, point["time_change_pct"], f"{case}: time change")
            table.append(
                dict(
                    target_W=target,
                    geometry=g,
                    rpm=point["rpm"],
                    actual_Re=actual_re,
                    power_W=power,
                    power_error_pct=error,
                    t95_s=time,
                    Nt95=speed * time,
                    time_change_pct=change,
                )
            )
            if g != "G1":
                pairs.append(
                    dict(
                        reference=ref,
                        variant=case,
                        target_W=target,
                        power_change_pct=_change(power, base["power_W"]),
                        reference_t95_s=base_time,
                        variant_t95_s=time,
                        time_difference_s=time - base_time,
                        time_change_pct=change,
                    )
                )
    return table, pairs


def run(data: Path, out: Path):
    """Write Tables S13 and S14, 12 matched pairs and 45 changes relative to Re = 40."""
    particles = _index(data, "particles.csv", "geometry", "Re")
    changes = _exchange(data, particles)
    layers = _layers(data, particles)
    mixing, pairs = _mixing(data)
    out.mkdir(parents=True, exist_ok=True)
    _save(out / "exchange_discharge.csv", changes)
    _save(out / "table_S13.csv", layers)
    _save(out / "table_S14.csv", mixing)
    _save(out / "mixing_pairs.csv", pairs)
