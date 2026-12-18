"""Normalized design coordinates and joint geometry and speed search."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import qmc

from impellerdiff.forward import FEATURES

# Coordinates are T/D, H/T, T/C, D/W, E/W, tilt from vertical, log(Re).
LOW = np.array([2.0, 1.0, 2.0, 3.0, 0.1, 0.0, 0.0])
SPAN = np.array([2.0, 0.5, 3.0, 3.0, 0.1, np.pi / 3.0, np.log(100.0)])
K = 64
SEED = 20261205


def encode(raw):
    x = np.asarray(raw, dtype=float)[:, [0, 1, 2, 3, 5, 6, 7]].copy()
    x[:, -1] = np.log(x[:, -1])
    return (x - LOW) / SPAN


def decode(z):
    v = LOW + np.asarray(z) * SPAN
    raw = v[:, [0, 1, 2, 3, 3, 4, 5, 6]].copy()
    raw[:, -1] = np.exp(raw[:, -1])
    return raw


@dataclass(frozen=True)
class Scenario:
    tank_m: float
    rho: float
    mu: float

    def __post_init__(self):
        for value in (self.tank_m, self.rho, self.mu):
            if not (np.isfinite(value) and value > 0):
                raise ValueError("tank-m, rho and mu must be positive finite SI values")

    def log_watt_factor(self, raw):
        # N = Re*mu/(rho*D^2); P = Np * Re^3*mu^3/(rho^2*D).
        return (
            3 * np.log(raw[:, -1])
            + 3 * np.log(self.mu)
            - 2 * np.log(self.rho)
            + np.log(raw[:, 0])
            - np.log(self.tank_m)
        )

    def geometry(self, x):
        diameter = self.tank_m / x[0]
        width = diameter / x[3]
        return dict(
            T_m=self.tank_m,
            H_m=self.tank_m * x[1],
            D_m=diameter,
            C_template_m=self.tank_m / x[2],
            W_m=width,
            W_hub_m=width,
            E_m=width * x[5],
            theta_from_vertical_deg=np.rad2deg(x[6]),
            rpm=60 * x[-1] * self.mu / (self.rho * diameter**2),
            density_kg_m3=self.rho,
            dynamic_viscosity_Pa_s=self.mu,
        )


def log_factor(raw, scenario):
    return np.zeros(len(raw)) if scenario is None else scenario.log_watt_factor(raw)


class LocalModel:
    """Local first-order approximation and slope prior for target-set projection."""

    def __init__(self, frame, split, model):
        self.frame = frame
        self.xgb = model
        self.raw = frame[FEATURES].to_numpy(dtype=float)
        self.y = np.log(frame["Np"].to_numpy(dtype=float))
        self.train = split["train"]
        reference = self.raw[self.train]
        self.z = encode(reference)
        self.tree = cKDTree(self.z)
        self.reference_residual = self.y[self.train] + np.log(reference[:, -1])
        # Disjoint from forward model training and validation. The first part fits
        # the blend, the remainder estimates ordinary pre-selection error bounds.
        cal = np.random.default_rng(SEED).permutation(split["cal"])
        fit, conf = np.array_split(cal, 2)
        fit_parts = self.components(self.raw[fit])
        xb, local = fit_parts[:2]
        delta = local - xb
        self.local_weight = float(
            np.clip(np.dot(delta, self.y[fit] - xb) / max(np.dot(delta, delta), 1e-20), 0, 1)
        )
        self.support_limit = float(np.quantile(fit_parts[4], 0.99))
        logp, scale, _, _ = self.predict(self.raw[conf])
        errors = np.abs(self.y[conf] - logp) / scale
        rank = min(len(errors), int(np.ceil(0.90 * (len(errors) + 1))))
        self.q90 = float(np.partition(errors, rank - 1)[rank - 1])

    def components(self, raw):
        xb = np.log(self.xgb.predict(pd.DataFrame(raw, columns=FEATURES)))
        z = encode(raw)
        results = []
        for start in range(0, len(raw), 256):
            q = z[start : start + 256]
            dist, ids = self.tree.query(q, k=K)
            offsets = self.z[ids] - q[:, None, :]
            a = np.concatenate((np.ones((*ids.shape, 1)), offsets), axis=2)
            # In this gauge zero Re slope corresponds to Np proportional to 1/Re.
            # Ridge shrinks all slopes, while allowing local departures from that law.
            weight = np.exp(-2 * (dist / np.maximum(dist[:, -1:], 1e-8)) ** 2)
            atw = (a * weight[:, :, None]).transpose(0, 2, 1)
            gram = atw @ a + np.diag([1e-12] + [0.002] * 7)
            obs = self.reference_residual[ids]
            coef = np.linalg.solve(gram, atw @ obs[:, :, None])[:, :, 0]
            fitted = (a @ coef[:, :, None])[:, :, 0]
            scatter = np.sqrt(np.sum(weight * (obs - fitted) ** 2, axis=1) / weight.sum(axis=1))
            slope = coef[:, 1:].copy()
            slope[:, -1] -= SPAN[-1]
            local = coef[:, 0] - (q[:, -1] * SPAN[-1])
            results.append((local, scatter, slope, dist[:, -1]))
        local, scatter, slope, radius = (np.concatenate(v) for v in zip(*results))
        return xb, local, scatter, slope, radius

    def predict(self, raw):
        xb, local, scatter, slope, radius = self.components(raw)
        center = xb + self.local_weight * (local - xb)
        scale = np.maximum(0.002, np.sqrt(scatter**2 + (local - xb) ** 2 * 0.25))
        return center, scale, slope, radius

    def evaluate(self, z, scenario):
        raw = decode(z)
        xb, local, scatter, slope, radius = self.components(raw)
        factor = log_factor(raw, scenario)
        center = xb + self.local_weight * (local - xb)
        scale = np.maximum(0.002, np.sqrt(scatter**2 + (local - xb) ** 2 * 0.25))
        if scenario is not None:
            slope[:, -1] += 3 * SPAN[-1]
            slope[:, 0] += SPAN[0] / raw[:, 0]
        return {
            "center": center + factor,
            "xb": xb + factor,
            "log_np": center,
            "width": self.q90 * scale,
            "slope": slope,
            "legal": radius <= self.support_limit,
            "radius": radius,
        }

    def history(self, target_log, scenario):
        vals = self.y[self.train] + log_factor(self.raw[self.train], scenario)
        idx = self.train[int(np.argmin(np.abs(vals - target_log)))]
        return idx, float(np.exp(vals.min())), float(np.exp(vals.max()))


def select_distinct(z, indices, scores, count, separation):
    chosen = []
    for i in indices[np.argsort(scores, kind="stable")]:
        if not chosen or np.min(np.linalg.norm(z[chosen, :-1] - z[i, :-1], axis=1)) >= separation:
            chosen.append(int(i))
            if len(chosen) == count:
                break
    return np.asarray(chosen, dtype=int)


def scores(values, ix, log_target):
    miss = np.abs(values["center"][ix] - log_target)
    return miss + values["width"][ix]


def project(z, values, parents, log_target):
    # Minimum displacement in the normalized design metric to the local tangent
    # plane of the requested log power; exact SI-factor derivative is included.
    g = values["slope"][parents].copy()
    delta = (log_target - values["center"][parents])[:, None] * g
    delta /= np.maximum(1e-10, np.sum(g * g, axis=1)[:, None])
    delta /= np.maximum(1, np.linalg.norm(delta, axis=1, keepdims=True) / 0.18)
    return np.clip(z[parents] + delta, 0, 1)


def sensible(values, ids):
    ids = np.asarray(ids, dtype=int)
    return ids[values["legal"][ids]]


def stacked(first, second):
    return {key: np.concatenate((first[key], second[key])) for key in first}


def design_summary(raw, scenario):
    result = dict(zip(FEATURES, map(float, raw)))
    if scenario:
        result.update(scenario.geometry(raw))
    return result


def continuous(model, target, scenario, count, seed):
    logt = np.log(target)
    ref, lower, upper = model.history(logt, scenario)
    if not lower <= target <= upper:
        raise ValueError(f"Outside empirical training envelope [{lower:.8g}, {upper:.8g}]")
    unit = "Np" if scenario is None else "W"
    z = qmc.Sobol(7, scramble=True, seed=seed).random_base2(10)
    values = model.evaluate(z, scenario)
    for _ in range(3):
        legal = sensible(values, np.arange(len(z)))
        parents = select_distinct(z, legal, scores(values, legal, logt), 64, 0.18)
        if not len(parents):
            break
        new = project(z, values, parents, logt)
        # Skip identical proposals before charging and evaluating them.
        distance, _ = cKDTree(z).query(new)
        new = np.unique(new[distance > 1e-9], axis=0)
        if not len(new):
            break
        values = stacked(values, model.evaluate(new, scenario))
        z = np.concatenate((z, new))
    legal = sensible(values, np.arange(len(z)))
    picked = select_distinct(z, legal, scores(values, legal, logt), count, 0.28)
    proposals = []
    for i in picked:
        center, width = values["center"][i], values["width"][i]
        proposal = design_summary(decode(z[[i]])[0], scenario)
        proposal.update(
            estimated_Np=float(np.exp(values["log_np"][i])),
            estimated_target_value=float(np.exp(center)),
            absolute_relative_error_estimate=float(abs(np.expm1(center - logt))),
            marginal_90pct_interval=[float(np.exp(center - width)), float(np.exp(center + width))],
            conservative_log_score=float(abs(center - logt) + width),
            neighbor_64_radius=float(values["radius"][i]),
        )
        proposals.append(proposal)
    raw = model.raw[[ref]]
    history = design_summary(raw[0], scenario)
    recorded = float(np.exp(model.y[ref] + log_factor(raw, scenario)[0]))
    history.update(
        mixer_id=str(model.frame.iloc[ref]["mixer_id"]),
        archived_Np=float(np.exp(model.y[ref])),
        target_value_from_archived_Np=recorded,
        absolute_relative_error=float(abs(recorded / target - 1)),
    )
    match_count = sum(p["absolute_relative_error_estimate"] <= 0.05 for p in proposals)
    return dict(
        target=target,
        unit=unit,
        seed=seed,
        model_calls=int(len(z)),
        support_accepted=int(len(legal)),
        empirical_training_envelope=[lower, upper],
        proposals=proposals,
        nearest_training_record=history,
        requested_count=count,
        returned_count=len(proposals),
        predicted_matches_within_5pct=match_count,
        local_weight=model.local_weight,
        support_limit=model.support_limit,
        interval_note="90% marginal calibration before search; selected-candidate coverage may differ.",
    )
