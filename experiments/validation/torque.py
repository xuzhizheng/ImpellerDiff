"""Reconstruct the three-speed power measurements from the Fluent moment series."""

import numpy as np
import pandas as pd

from impellerdiff.paths import FLUENT, get, require


def check_histories(measurements, history, dest):
    """Check every 200-iteration block and the terminal acceptance statistics."""
    records = get(FLUENT / "evidence.json")["qualified_sources"]
    rows = []
    for run in measurements.itertuples(index=False):
        key = f"{run.case}_{run.speed}"
        record = records[key]
        review = record["review"]
        op = record["operation"]
        series = np.loadtxt(FLUENT / "torque" / f"{key}.csv.gz", delimiter=",", skiprows=1)
        np.testing.assert_array_equal(series[:, 0], np.arange(1, run.iteration + 1))
        require(np.isfinite(series).all() and len(series) % 200 == 0, key)
        blocks = series[:, 1:].reshape(-1, 200, 2)
        moments = blocks[:, -50:, :].mean(axis=1)
        rotor, wall = moments.T
        drift = abs(rotor - blocks[:, -100:-50, 0].mean(axis=1)) / abs(rotor)
        noise = blocks[:, -50:, 0].std(axis=1) / abs(rotor)
        imbalance = abs(rotor + wall) / abs(rotor)
        speed = run.rpm / 60
        torque_scale = op["rho_kg_m3"] * speed**2 * op["tank_m"] ** 5
        power = 2 * np.pi * speed * rotor * torque_scale
        ref = history.loc[(history.case == run.case) & (history.speed == run.speed)]
        np.testing.assert_array_equal(ref.step, series[199::200, 0])
        np.testing.assert_allclose(
            moments * torque_scale * 1000,
            ref[["rotor_mNm", "stationary_mNm"]],
            rtol=1e-9,
            atol=1e-11,
        )
        np.testing.assert_allclose(100 * imbalance, ref.imbalance_pct, atol=1e-9)
        np.testing.assert_allclose(power, ref.power_W, rtol=1e-9)
        np.testing.assert_allclose(
            [drift[-1], noise[-1], imbalance[-1]],
            [
                review["relative_drift"],
                review["relative_std"],
                review["relative_angular_imbalance"],
            ],
            rtol=1e-9,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            series[-1, 1:], review["saved_wall_torque_z"], rtol=1e-10, atol=1e-13
        )
        np.testing.assert_allclose(2 * np.pi * rotor[-1] * op["T_D"] ** 5, run.Np, rtol=1e-10)
        residuals = record["residuals"]
        checks = {
            "sign": rotor[-1] > 0 and wall[-1] < 0,
            "continuity": residuals[0] < 1e-4,
            "momentum": max(residuals[1:]) <= 1e-5,
            "drift": drift[-1] <= 0.01,
            "noise": noise[-1] <= 0.01,
            "angular": imbalance[-1] < 0.02,
        }
        require(all(checks.values()) and checks == review["checks"], key)
        require(
            review["calculation_complete"]
            and review["saved_checkpoint_usable"]
            and review["numerical_accepted"],
            key,
        )
        np.testing.assert_allclose(residuals[0], run.continuity, rtol=1e-10)
        require(record["native_exit"] == run.native_exit, key)
        rows.append(
            pd.DataFrame(
                {
                    "case": run.case,
                    "speed": run.speed,
                    "step": ref.step.to_numpy(),
                    "rotor_mNm": rotor * torque_scale * 1000,
                    "stationary_mNm": wall * torque_scale * 1000,
                    "drift_pct": 100 * drift,
                    "noise_pct": 100 * noise,
                    "imbalance_pct": 100 * imbalance,
                    "power_W": power,
                }
            )
        )
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(dest / "torque_checks.csv", index=False)
    print(f"Verified {len(result) * 200:,} iterations and {len(result)} torque windows.")
