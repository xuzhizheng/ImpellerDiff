"""Predict power or generate normalized four-blade designs in the reference fluid."""

from collections.abc import Sequence
from numbers import Real

import numpy as np
import pandas as pd

from .dimensional import power_factor
from .forward import FEATURES, load_predictor
from .paths import checkpoint, get
from .physics import PhysicsGenerator

TANK_M, RHO, MU = 0.30, 1000.0, 1.0
POWER_SCALE = RHO**2 * TANK_M / MU**3
SPEEDS = (("minus", 0.99), ("nominal", 1.0), ("plus", 1.01))
DESIGN_BOUNDS = (
    ("T/D", 2, 4),
    ("H/T", 1, 1.5),
    ("T/C", 2, 5),
    ("D/W", 3, 6),
    ("E/W", 0.1, 0.2),
    ("theta (radians)", 0, np.pi / 3),
    ("Re", 1, 100),
)


def _finite_real(value, name):
    # Check before casting so that True and complex arrays cannot become real inputs.
    if not isinstance(value, Real) or isinstance(value, (bool, np.timedelta64)):
        raise ValueError(f"{name} must be a real number.")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the supported numeric range.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def _checkpoint(fold):
    if not isinstance(fold, str):
        raise ValueError("The model fold must be a string, such as 'primary'.")
    return checkpoint(fold)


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
    values = np.asarray(design, dtype=object)
    if values.shape != (len(DESIGN_BOUNDS),):
        raise ValueError("Expected one design [T/D, H/T, T/C, D/W, E/W, theta_rad, Re].")
    z = np.empty(len(values))
    for i, (name, low, high) in enumerate(DESIGN_BOUNDS):
        z[i] = _finite_real(values[i], name)
        if not low <= z[i] <= high:
            raise ValueError(f"{name} must be in [{low}, {high}]. Received {z[i]}.")
    raw = z[[0, 1, 2, 3, 3, 4, 5, 6]][None, :]
    return _evaluate(raw, load_predictor(_checkpoint(fold)))


def generate(
    target: float, *, count: int = 32, seed: int = 103, fold: str = "primary", device: str = "cpu"
) -> pd.DataFrame:
    """Sample geometries and speeds for a shaft power in watts, including all misses."""
    if _finite_real(target, "Target power (W)") <= 0:
        raise ValueError("Target power must be positive.")
    # The reference power scale (300,000) exceeds the largest finite float16.
    if isinstance(target, np.float16):
        target = float(target)
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("Use a positive integer count.")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**64:
        raise ValueError("Use an unsigned 64-bit integer seed.")
    if not isinstance(device, str) or device not in {"cpu", "cuda", "auto"}:
        raise ValueError("Choose cpu, cuda or auto.")
    folder = _checkpoint(fold)
    metadata = get(folder / "calibration.json")
    low, high = metadata["log_pi_training_range"]
    if not np.exp(low) / POWER_SCALE <= target <= np.exp(high) / POWER_SCALE:
        raise ValueError(
            f"Power outside {fold} training range "
            f"[{np.exp(low) / POWER_SCALE:.8g}, {np.exp(high) / POWER_SCALE:.8g}] W."
        )
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Choose device='cpu' or device='auto'.")

    from .diffusion import sample_diffusion

    condition = np.full(count, np.log(POWER_SCALE * target))
    geometry = sample_diffusion(folder / "geometry.pt", condition, count, seed, device=device)
    model = load_predictor(folder)
    solver = PhysicsGenerator(model, metadata, directory=folder)
    raw = solver.solve_geometry(geometry, condition, seed + 1)["raw"]
    return _evaluate(raw, model, target)
