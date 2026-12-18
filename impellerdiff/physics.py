"""Conditional geometry diffusion with an integrated operating-point measure."""

import json
from pathlib import Path

import numpy as np

from impellerdiff.forward import FEATURES, load_predictor
from impellerdiff.inverse import decode, encode
from impellerdiff.paths import MODELS

SEED = 20261205
FILES = MODELS / "primary"
LOG_GRID = np.linspace(0.0, np.log(100.0), 65)
GRID = np.exp(LOG_GRID)
LOW = np.log(0.95)
HIGH = np.log(1.05)


def quantile90(error):
    rank = min(len(error), int(np.ceil((len(error) + 1) * 0.90)))
    return float(np.partition(np.abs(error), rank - 1)[rank - 1])


def log_pi(raw, np_value):
    return np.log(np_value) + 3 * np.log(raw[:, -1]) + np.log(raw[:, 0])


def make_raw(geometry, re):
    raw = decode(np.column_stack((geometry, np.log(re) / np.log(100.0))))
    raw[:, -1] = np.clip(re, 1.0, 100.0)  # Keep source endpoints exact after log interpolation.
    return raw


class Trend:
    """Evaluate the frozen forward polynomial on a shared Re axis without tiling rows."""

    def __init__(self, coefficients):
        beta = np.asarray(coefficients)
        self.constant, self.linear = beta[0], beta[1:9]
        self.quad = np.zeros((8, 8))
        for term, (i, j) in zip(beta[9:], zip(*np.tril_indices(8))):
            if i == j:
                self.quad[i, j] = term
            else:
                self.quad[i, j] = self.quad[j, i] = term * 0.5
        self.r = np.column_stack(((LOG_GRID - 2.3) / 2.3, np.sqrt(GRID) / 5.0 - 1.0))
        self.r_terms = self.r @ self.linear[6:] + ((self.r @ self.quad[6:, 6:]) * self.r).sum(
            axis=1
        )

    def grid(self, geometry):
        raw = make_raw(geometry, np.ones(len(geometry)))
        g = (raw[:, [0, 1, 2, 3, 5, 6]] - [3, 1.25, 3.5, 4.5, 0.15, 0.52]) / [
            1,
            0.25,
            1.5,
            1.5,
            0.05,
            0.52,
        ]
        constant = (
            self.constant
            + np.log(raw[:, 0])
            + g @ self.linear[:6]
            + ((g @ self.quad[:6, :6]) * g).sum(axis=1)
        )
        cross = (2 * g @ self.quad[:6, 6:]) @ self.r.T
        return constant[:, None] + cross + self.r_terms + 2 * LOG_GRID


def band_segments(grid, c, error):
    """Clip every log-Re segment to the conservative tolerance band, including flat cells."""
    lo, hi = c[:, None] + LOW + error, c[:, None] + HIGH - error
    a, b = grid[:, :-1], grid[:, 1:]
    dy = b - a
    flat = abs(dy) < 1e-12
    safe = np.where(flat, 1.0, dy)
    u, v = (lo - a) / safe, (hi - a) / safe
    start = np.clip(np.minimum(u, v), 0.0, 1.0)
    end = np.clip(np.maximum(u, v), 0.0, 1.0)
    start = np.where(flat, 0.0, start)
    end = np.where(flat, (a >= lo) & (a <= hi), end)
    log_a = LOG_GRID[:-1] + start * np.diff(LOG_GRID)
    log_b = LOG_GRID[:-1] + end * np.diff(LOG_GRID)
    re_a, re_b = np.exp(log_a), np.exp(log_b)
    mass = np.maximum(0.0, re_b - re_a) / 99.0  # p(Re) = 1/99 on [1,100].
    return re_a, re_b, np.where(hi >= lo, mass, 0.0)


class PhysicsGenerator:
    def __init__(self, model, manifest, *, directory=FILES):
        self.directory = Path(directory)
        self.model = model
        self.manifest = manifest
        self.trend = Trend(model.coefficients)

    @classmethod
    def load(cls, directory=FILES):
        manifest = json.loads((Path(directory) / "calibration.json").read_text(encoding="utf-8"))
        return cls(load_predictor(directory), manifest, directory=directory)

    def solve_geometry(self, geometry, log_pi, seed, *, deterministic=False):
        geometry = np.asarray(geometry, dtype=float)
        if geometry.ndim != 2 or geometry.shape[1] != 6 or not len(geometry):
            raise ValueError("Expected nonempty [n,6] normalized geometry")
        if not np.isfinite(geometry).all() or np.any((geometry < -1e-8) | (geometry > 1 + 1e-8)):
            raise ValueError("Geometry outside unit box")
        geometry = np.clip(geometry, 0.0, 1.0)
        c = np.broadcast_to(np.asarray(log_pi, dtype=float), (len(geometry),))
        if not np.isfinite(c).all():
            raise ValueError("Target log(Pi) must be finite")
        grid = self.trend.grid(geometry)
        left, right, mass = band_segments(grid, c, self.manifest["proxy_calibration_log_error_q90"])
        total = mass.sum(axis=1)
        cumulative = np.cumsum(mass, axis=1)
        draw = np.random.default_rng(seed).random(len(c)) * total
        col = np.minimum(np.sum(cumulative <= draw[:, None], axis=1), mass.shape[1] - 1)
        row = np.arange(len(c))
        before = np.where(col > 0, cumulative[row, np.maximum(0, col - 1)], 0.0)
        re = np.clip(left[row, col] + (draw - before) * 99, left[row, col], right[row, col])
        if deterministic:
            # Distance to the image of each segment, with a lower-Re tie break.
            a, b = grid[:, :-1], grid[:, 1:]
            distance = np.maximum(
                0.0, np.maximum(np.minimum(a, b) - c[:, None], c[:, None] - np.maximum(a, b))
            )
            col = distance.argmin(axis=1)
            slope = (b - a)[row, col]
            frac = np.clip((c - a[row, col]) / np.where(abs(slope) > 1e-12, slope, 1.0), 0.0, 1.0)
            re = np.exp(LOG_GRID[col] + frac * np.diff(LOG_GRID)[col])
        nearest = np.argmin(abs(grid - c[:, None]), axis=1)
        re = np.where(total > 0.0, re, GRID[nearest])
        col = np.where(total > 0.0, col, np.minimum(nearest, len(GRID) - 2))
        slope = (grid[row, col + 1] - grid[row, col]) / np.diff(LOG_GRID)[col]
        desired = grid[row, col] + slope * (np.log(re) - LOG_GRID[col])
        desired = np.where(total > 0.0, desired, c)
        raw = make_raw(geometry, re)

        # Two full-model evaluations per design, regardless of attainability or method.
        def full(x):
            return np.log(self.model.predict(x)) + 3 * np.log(x[:, -1]) + np.log(x[:, 0])

        first = full(raw)
        delta = np.where(
            abs(slope) > 0.001, (desired - first) / np.where(abs(slope) > 0.001, slope, 1.0), 0.0
        )
        trial_re = np.exp(np.clip(np.log(re) + np.clip(delta, -0.15, 0.15), 0.0, LOG_GRID[-1]))
        trial_raw = make_raw(geometry, trial_re)
        trial = full(trial_raw)
        keep = abs(trial - desired) < abs(first - desired)
        raw = np.where(keep[:, None], trial_raw, raw)
        pred = np.where(keep, trial, first)
        margin = self.manifest["frozen_calibration_log_error_q90"]
        attained = (total > 0.0) & (pred >= c + LOW + margin) & (pred <= c + HIGH - margin)
        return dict(
            raw=raw,
            attained=attained,
            predicted_pi=np.exp(pred),
            mass=total,
            counts=dict(trend_points=65 * len(c), frozen_points=2 * len(c), denoising_steps=0),
        )

    def sample(self, log_pi, n, seed, variant="physics", *, deterministic=False):
        from impellerdiff.diffusion import sample_diffusion

        if variant not in ("physics", "unweighted"):
            raise ValueError("variant must be physics or unweighted")
        if n < 1:
            raise ValueError("Sample count must be positive")
        geom = sample_diffusion(
            self.directory / ("geometry.pt" if variant == "physics" else "unweighted.pt"),
            log_pi,
            n,
            seed,
        )
        result = self.solve_geometry(geom, log_pi, seed + 1, deterministic=deterministic)
        result["counts"]["denoising_steps"] = 40
        return result


def train_data(frame, split, model):
    raw = frame[FEATURES].to_numpy(dtype=float)
    y = frame.Np.to_numpy()
    z = encode(raw)[:, :6]
    targets = log_pi(raw, y)
    tr, va, cal = (split[name] for name in ("train", "val", "cal"))
    proxy = Trend(model.coefficients)
    # Calibration rows are not used to fit the diffusion weights. Their original
    # labels set one global margin, then remain excluded from all scored holdouts.
    cal_grid = proxy.grid(z[cal])
    lre = np.log(raw[cal, -1])
    idx = np.clip(np.searchsorted(LOG_GRID, lre, side="right") - 1, 0, len(GRID) - 2)
    rows = np.arange(len(cal))
    proxy_cal = (
        cal_grid[rows, idx]
        + (cal_grid[rows, idx + 1] - cal_grid[rows, idx])
        * (lre - LOG_GRID[idx])
        / np.diff(LOG_GRID)[idx]
    )
    proxy_q = quantile90(proxy_cal - targets[cal])
    full_q = quantile90(np.log(model.predict(raw[cal]) / y[cal]))
    min_target, max_target = targets[tr].min(), targets[tr].max()
    # Independent proposal p_train(g) Uniform(c), then restrict to reachable
    # pairs. This avoids multiplying by the same operating mass twice, as would
    # occur when directly reweighting original joint observations by that mass.
    rng = np.random.default_rng(SEED)
    geometry = np.repeat(z[tr], 2, axis=0)
    c = rng.uniform(min_target, max_target, len(geometry))
    masses = []
    for start in range(0, len(c), 1024):
        sl = slice(start, start + 1024)
        grid = proxy.grid(geometry[sl])
        masses.append(band_segments(grid, c[sl], proxy_q)[2].sum(axis=1))
    mass = np.concatenate(masses)
    keep = mass > 0
    # Normalize by condition bin to make field mass adjust geometry at each
    # condition without changing the common diffusion trainer's target balance.
    bins = np.minimum(63, ((c[keep] - min_target) / (max_target - min_target) * 64).astype(int))
    means = np.bincount(bins, weights=mass[keep]) / np.maximum(1, np.bincount(bins))
    weight = mass[keep] / means[bins]
    meta = dict(
        proxy_calibration_log_error_q90=proxy_q,
        frozen_calibration_log_error_q90=full_q,
        log_pi_training_range=[float(min_target), float(max_target)],
        target="log(Np Re^3 (T/D))",
        prior="Uniform(Re;1,100) and uniform empirical valid training geometry",
        target_band_relative=[0.95, 1.05],
        quadrature="65 log-Re knots; integrate all inverse band segments under linear-Re prior",
        calibration_size=len(cal),
        calibration_scope="90th absolute log error under ordinary calibration sampling; no guarantee after inverse selection",
        proposed_pairs=len(c),
        retained_pairs=int(keep.sum()),
        weights="operating prior mass normalized within 64 equal log-Pi bins; unweighted uses same feasible pairs",
        training_mass_quantiles=np.quantile(mass[keep], [0, 0.1, 0.5, 0.9, 1]).tolist(),
        normalized_weight_quantiles=np.quantile(weight, [0, 0.1, 0.5, 0.9, 1]).tolist(),
    )
    return geometry[keep], c[keep], z[va], targets[va], weight, meta
