import cadquery as cq
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from impellerdiff.paths import ABLATION, CAD


def build(output):
    pool = pd.read_csv(ABLATION / "primary/designs.csv.gz").query("method == 'DDOM+A+B'").copy()
    features = ["T/D", "H/T", "T/C", "D/W", "E/W", "theta"]
    ranges = np.array([2, 0.5, 3, 3, 0.1, np.pi / 3])
    chosen = []
    for goal in [0.01, 0.1, 1, 10, pool.target_W.max()]:
        t = pool.loc[(np.log(pool.target_W / goal)).abs().idxmin(), "target_id"]
        group = pool[(pool.target_id == t) & pool.robust].sort_values(["seed", "slot"])
        z = group[features].to_numpy() / ranges
        chosen.append(group.iloc[cdist(z, z).sum(axis=1).argmin()])
    ratios = ["minus_ratio", "nom_ratio", "plus_ratio"]
    # One medoid per target in normalized geometry space.
    cases = pd.DataFrame(chosen).reset_index(drop=True)
    cases["case"] = ["S1", "S2", "S3", "S4", "S5"]
    assert len(cases) == 5 and cases.robust.all()
    cases["D_mm"] = 300 / cases["T/D"]
    cases["W_mm"] = cases.D_mm / cases["D/W"]
    cases["H_mm"] = 300 * cases["H/T"]
    cases["C_mm"] = 300 / cases["T/C"]
    cases["E_mm"] = cases.W_mm * cases["E/W"]
    cases["pitch_deg"] = np.rad2deg(cases.theta)
    cases["rpm"] = 60 * 0.001 * cases.Re / (cases.D_mm * 0.001) ** 2
    print(cases[["case", "target_W", "D_mm", "pitch_deg", "rpm", *ratios]])

    def cyl(rad, height, base):
        return cq.Solid.makeCylinder(rad, height, cq.Vector(0, 0, base))

    def cad(row):
        d, w, e, h, c = row.D_mm, row.W_mm, row.E_mm, row.H_mm, row.C_mm
        # The upstream square-ended radial blade rotates about its own mid-height.
        blade = cq.Solid.makeBox(d / 2, e, w, cq.Vector(0, -e / 2, c)).rotate(
            (0, 0, c + w / 2), (1, 0, c + w / 2), row.pitch_deg
        )
        blades = [blade.rotate((0, 0, 0), (0, 0, 1), ang) for ang in (0, 90, 180, 270)]
        wet = cyl(w / 2, h - c, c).fuse(*blades).clean()
        tank = cyl(150, h, 0)
        fluid = tank.cut(wet).clean()
        assert abs(fluid.Volume() + wet.Volume() - tank.Volume()) / tank.Volume() < 1e-8
        for suffix, solid in [("rotor", wet), ("fluid", fluid)]:
            path = output / f"{row.case}_{suffix}_mm.step"
            assert solid.isValid() and len(solid.Solids()) == 1
            cq.exporters.export(solid, str(path))
            back = cq.importers.importStep(str(path)).val()
            assert (
                back.isValid()
                and len(back.Solids()) == 1
                and abs(back.Volume() / solid.Volume() - 1) < 1e-7
            )

    rows = []
    for _, r in cases.iterrows():
        cad(r)
        for speed, key in zip([0.99, 1.0, 1.01], ratios):
            rows.append(
                dict(
                    case=r["case"],
                    seed=r.seed,
                    slot=r.slot,
                    target_id=r.target_id,
                    target_W=r.target_W,
                    speed_factor=speed,
                    rpm=r.rpm * speed,
                    Re=r.Re * speed,
                    proxy_power_W=r.target_W * r[key],
                    relative_error_pct=100 * (r[key] - 1),
                    rho_kg_m3=1000,
                    mu_Pa_s=1,
                )
            )
    cases.drop(columns=["overshoot"], errors="ignore").to_csv(
        output / "case_parameters.csv", index=False
    )
    pd.DataFrame(rows).to_csv(output / "operating_points.csv", index=False)

    for name in ("case_parameters.csv", "operating_points.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(output / name),
            pd.read_csv(CAD / name),
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
            check_dtype=False,
        )
    if {f.name for f in output.glob("*.step")} != {f.name for f in CAD.glob("*.step")}:
        raise ValueError("Unexpected STEP file set")
    print("Verified five designs, 15 operating points and 10 STEP round trips.")
