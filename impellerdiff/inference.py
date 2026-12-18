"""Predict power or generate normalized four-blade designs in the reference fluid."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .dimensional import power_factor
from .forward import FEATURES, load_predictor
from .paths import checkpoint, get
from .physics import PhysicsGenerator

TANK_M, RHO, MU = 0.30, 1000.0, 1.0
POWER_SCALE = RHO**2 * TANK_M / MU**3
SPEEDS = (("minus", 0.99), ("nominal", 1.0), ("plus", 1.01))


def _evaluate(raw, model, target=None):
    frame = pd.DataFrame(raw, columns=FEATURES)
    frame["D_mm"] = 1000 * TANK_M / frame["T/D"]
    frame["H_mm"] = 1000 * TANK_M * frame["H/T"]
    frame["C_mm"] = 1000 * TANK_M / frame["T/C"]
    frame["W_mm"] = frame.D_mm / frame["D/W"]
    frame["E_mm"] = frame.W_mm * frame["E/W"]
    frame["angle_deg"] = np.degrees(frame.theta)
    frame["rpm"] = 60 * MU * frame.Re / (RHO * (frame.D_mm / 1000) ** 2)
    frame["Np"] = model.predict(raw)
    hits = []
    for name, factor in SPEEDS:
        trial = raw.copy()
        trial[:, -1] *= factor
        valid = (trial[:, -1] >= 1 - 1e-10) & (trial[:, -1] <= 100 + 1e-10)
        watts = np.full(len(raw), np.nan)
        if valid.any():
            feasible = trial[valid]
            numbers = frame.Np.to_numpy()[valid] if factor == 1 else model.predict(feasible)
            watts[valid] = numbers * power_factor(feasible[:, 0], feasible[:, -1], TANK_M, RHO, MU)
        frame[name + "_W"] = watts
        if target is not None:
            hits.append(valid & (watts >= 0.95 * target) & (watts <= 1.05 * target))
    if target is not None:
        frame["target_W"] = target
        frame["robust_surrogate"] = np.all(hits, axis=0)
    return frame


def predict(design: Sequence[float], *, fold: str = "primary") -> pd.DataFrame:
    """Predict one [T/D, H/T, T/C, D/W, E/W, theta_rad, Re] operating point."""
    z = np.asarray(design, dtype=float)
    if (
        z.shape != (7,)
        or not np.isfinite(z).all()
        or np.any(z < [2, 1, 2, 3, 0.1, 0, 1])
        or np.any(z > [4, 1.5, 5, 6, 0.2, np.pi / 3, 100])
    ):
        raise ValueError("Expected seven values in the Bibeau domain. Supply the angle in radians.")
    raw = z[[0, 1, 2, 3, 3, 4, 5, 6]][None, :]
    return _evaluate(raw, load_predictor(checkpoint(fold)))


def generate(
    target: float, *, count: int = 32, seed: int = 103, fold: str = "primary", device: str = "cpu"
) -> pd.DataFrame:
    """Sample geometries and speeds for a shaft power in watts, including all misses."""
    if not np.isfinite(target) or target <= 0:
        raise ValueError("Target power must be positive and finite.")
    if (
        not isinstance(count, int)
        or count < 1
        or not isinstance(seed, int)
        or not 0 <= seed < 2**64
    ):
        raise ValueError("Use a positive integer count and an unsigned 64-bit seed.")
    if device not in {"cpu", "cuda", "auto"}:
        raise ValueError("Choose cpu, cuda or auto.")
    folder = checkpoint(fold)
    metadata = get(folder / "calibration.json")
    low, high = metadata["log_pi_training_range"]
    if not np.exp(low) / POWER_SCALE <= target <= np.exp(high) / POWER_SCALE:
        raise ValueError(
            f"Power outside {fold} training range [{np.exp(low) / POWER_SCALE:.8g}, {np.exp(high) / POWER_SCALE:.8g}] W."
        )
    from .diffusion import sample_diffusion

    condition = np.full(count, np.log(POWER_SCALE * target))
    geometry = sample_diffusion(folder / "geometry.pt", condition, count, seed, device=device)
    model = load_predictor(folder)
    solver = PhysicsGenerator(model, metadata, directory=folder)
    raw = solver.solve_geometry(geometry, condition, seed + 1)["raw"]
    return _evaluate(raw, model, target)
