# Reproduce Figure 4

[Overview](../README.md) · [Method](method.md) · [Data](data.md) · [Reproduction](reproduction.md) · [Figure 3](controlled.md) · [Figure 4](validation.md)

## Independent CFD comparison

From the repository root in the [project environment](reproduction.md#environment), run

```bash
python reproduce.py fig4
```

Open the printed `runs/` folder. The command reconstructs power from the recorded moments and plots the nominal flow sections alongside the 15 operating points. It verifies the exported [figure](../figures/cases_fluent.png) offline on a CPU without the source database or Fluent.

| Output | Contents |
|---|---|
| `cases_fluent.pdf`, `.png` and `.svg` | Five impellers, flow maps, torque histories and power comparisons |
| `Fig4_Fluent.csv` and `torque_checks.csv` | 15 power comparisons and 982 checkpoint windows |
| `figure_checks.json` | Numerical labels, field checksums, embedded fonts and layout checks |

## Five designs at three speeds

The [case selection code](../experiments/validation/cad.py) takes the primary ImpellerDiff predictions at the nearest log-power targets to 0.01, 0.1, 1 and 10 W and at the largest target. Within each group of three-speed surrogate hits, it chooses the medoid of the six range-normalized geometry coordinates. Each design retains its target index, seed and sample index.

The table shows the signed relative deviation of Fluent shaft power from the requested power. All entries use the same nominal target for the three speeds. Percentages are rounded for display.

| Case | Target (W) | −1% speed | Nominal | +1% speed |
|---|---:|---:|---:|---:|
| S1 | 0.010072 | +6.411% | +8.612% | +10.835% |
| S2 | 0.107656 | +3.485% | +5.840% | +8.225% |
| S3 | 1.150665 | +1.551% | +4.253% | +7.001% |
| S4 | 9.146264 | +1.577% | +4.374% | +7.246% |
| S5 | 29.901846 | −1.242% | +1.564% | +4.433% |

With the ±5% design tolerance, S3, S4 and S5 meet the target at nominal speed. The [full-precision data](../results/tables/Fig4_Fluent.csv) give 8 of 15 points within tolerance and one design (S5) within tolerance at every speed. The ±10% reference band plotted in Figure 4g contains 14 of 15 points. S1 at +1% speed lies outside it. Numerical qualification concerns convergence and conservation. The five selected triplets share the same selection rule, and each triplet shares a mesh. These counts describe only the selected cases.

For the G1–G5 series in Figure 3 see [the controlled experiments](controlled.md). Detailed [nominal dimensions](../results/supplement/impellers.csv) and [convergence statistics](../results/supplement/fluent_15.csv) support Tables S7–S9.

![Selected designs, nominal CFD sections and three-speed power results](../figures/cases_fluent.png)

## Geometry and flow model

The [CAD files](../validation/cad/) use millimetres. Each pair contains the wetted rotor and the fluid domain. The model has four pitched rectangular blades, a cylindrical shaft and a flat-bottomed, unbaffled tank. Each speed for a given geometry uses the same mesh. [Mesh statistics](../validation/mesh/mesh.csv) give cell counts, minimum orthogonal quality and distances to the rotor wall.

The reference calculations use Ansys Fluent 2026 R1 with steady, isothermal, incompressible laminar flow in a single rotating reference frame. The tank wall and bottom are stationary in the laboratory frame. Rotor surfaces are stationary relative to the rotating frame. The top is a symmetry plane.

The solver coordinates use a unit tank diameter. A physical length in millimetres is divided by 300 to reach the corresponding normalized coordinate. Reference density and rotation rate both have numerical value one, with the operating Reynolds number set through viscosity. Physical shaft power follows from the dimensional speed and impeller diameter.

## Reconstruct the power

- `cad` constructs the five rotor and five fluid solids, reopens each STEP export, checks volumes and compares the case and speed tables.
- `cfd` reads the [per-iteration moments](../validation/fluent/torque/) and verifies every recorded 200-iteration checkpoint. It writes `torque_checks.csv` and `Fig4_Fluent.csv`.
- `fig4` performs the `cfd` checks, then reads the nominal pressure and speed sections and the complete [torque history](../validation/fluent/torque_history.csv). It checks numerical labels and the exported PDF, SVG and PNG.

These commands operate offline. The distributed data include extracted sections and hashes for the external three-dimensional case and data files. Running a new solver calculation or integrating stresses directly over a full field requires the corresponding mesh, case and data files.

### Torque and numerical criteria

The torque files contain the iteration index and signed, normalized rotor and stationary-wall moments. The [reconstruction](../experiments/validation/torque.py) uses the last 50 iterations of each 200-iteration block. With mean rotor moment $M$, physical tank diameter $T$ and rotation rate $N$ in revolutions per second,

$$
\tau = M\rho N^2 T^5, \qquad
N_p = 2\pi M (T/D)^5, \qquad
P = 2\pi N\tau.
$$

The processed `rotor_mNm` column uses millinewton metres. Divide by 1,000 before computing power in watts. The 15 histories contain 196,400 iterations and 982 checkpoint windows.

The numerical review requires positive rotor and negative stationary moments, a continuity residual below $10^{-4}$ and all three momentum residuals at most $10^{-5}$. The relative rotor-moment change between consecutive 50-iteration windows and the relative population standard deviation of the terminal window must each stay at or below 1%. The absolute sum of rotor and stationary moments divided by the rotor magnitude must stay below 2%.

All 15 operating points met the numerical criteria in Table S9. The [verification records](../validation/fluent/evidence.json) give the residuals, torque statistics and saved solution checks for each point. S5 at +1% speed retains its nonzero native process exit code (`3221225477`). The archived files passed verification and the solution satisfied all six numerical checks. The process exit code and numerical qualification are reported separately.

### Section data

Each `S*_sections.npz` contains `xz` and `xy` plane coordinates, triangular connectivity, boundaries, speeds and pressures. The velocity panels divide speed by the tip velocity $U_\mathrm{tip}=\pi D N$. The pressure panel uses $p/(0.5\rho U_\mathrm{tip}^2)$. The [section metadata](../validation/fluent/designs.json) give the plane locations, tip speeds and mesh sizes. Only the nominal speeds supply the flow maps.
