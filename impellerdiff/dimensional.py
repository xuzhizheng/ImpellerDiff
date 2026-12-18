"""Power under geometric and dynamic similarity. Inputs use SI units."""

import numpy as np


def power_factor(t_over_d, re, tank_m, rho, mu):
    """Return W per unit Np at the supplied geometry ratio and Reynolds number."""
    if not all(np.isfinite(v) and v > 0 for v in (tank_m, rho, mu)):
        raise ValueError(
            "Tank diameter, density and dynamic viscosity must be positive and finite."
        )
    return np.asarray(t_over_d) * np.asarray(re) ** 3 * (mu / rho) ** 2 * mu / tank_m
