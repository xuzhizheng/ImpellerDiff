# Controlled impeller experiments

[Overview](../README.md) · [Reproduction guide](reproduction.md) · [Independent designs](validation.md) · [Figure 3](../figures/mechanism_fluent.png)

Run these commands from the repository root in the project environment. They use the supplied records and the primary predictor. No CFD installation, training database or GPU is needed.

```bash
python reproduce.py verify
python reproduce.py controlled
python reproduce.py fig3
```

The second command writes Tables S10–S14 and diagnostics to a new directory in `runs/`. The third also produces plots. [Reference tables](../results/controlled/) are separate from the [case records](../validation/controlled/). The [manuscript image](../figures/mechanism_fluent.png) includes schematics. The regenerated panels show the quantitative comparisons.

## Study design

G1–G5 are a controlled geometry series. The five generated designs in [Figure 4](validation.md) have separate identifiers S1–S5. Each [STEP pair](../validation/controlled/cad/) contains the fluid volume and wetted rotor in mm.

| Geometry | Angle (degrees) | D/W | Width (mm) |
|---|---:|---:|---:|
| G1 | 30 | 4.50 | 22.222 |
| G2 | 25 | 4.50 | 22.222 |
| G3 | 35 | 4.50 | 22.222 |
| G4 | 30 | 4.25 | 23.529 |
| G5 | 30 | 4.75 | 21.053 |

The tank diameter, liquid height and impeller diameter D are 300, 375 and 100 mm. The bottom clearance C is 300/3.5 mm. Shaft diameter, blade thickness (0.15 W) and pivot height (C + W/2) follow the blade width W. Density is 1,000 kg/m³. The first five analyses use 60 rpm and viscosity 10/Re Pa·s. The tracer study fixes viscosity at 1 Pa·s and varies speed.

The 45 base solutions combine five geometries and nine Reynolds numbers. Several analyses reuse them. The steady single rotating frame calculations used laminar flow, SIMPLEC, stationary walls and a flat symmetry plane. The four corner geometries add 12 simulations. Every matched-power group uses G1 as its own reference.

## Reproduce the six comparisons

| Figure | Inputs and method | Output |
|---|---|---|
| 3a–d | [Torque](../validation/controlled/torque.csv) and the primary power-number model | [S10](../results/controlled/table_S10.csv), [model comparison](../results/controlled/power_contrasts.csv) |
| 3e–h | [Energy fractions and radial fluxes](../validation/controlled/discharge.csv), [control surfaces](../validation/controlled/control_surfaces.csv) | [Flow profiles](../results/controlled/flow_profiles.csv), S10 |
| 3i–l | [Dissipation](../validation/controlled/dissipation.csv), [alternative shell thicknesses](../validation/controlled/regional_contributions.csv) | [S11](../results/controlled/table_S11.csv), [balance checks](../results/controlled/energy_screen.csv), [regional changes](../results/controlled/regional_change.csv) |
| 3m–p | [Three-by-three factorial design at Re = 10, 40, 80](../validation/controlled/interaction.csv) | [S12](../results/controlled/table_S12.csv), [additive residuals](../results/controlled/corner_residuals.csv) |
| 3q–t | [Particles](../validation/controlled/particles.csv), [layer histories](../validation/controlled/retention_history.csv), [azimuthal control](../validation/controlled/swirl_control.csv), [spatial bins](../validation/controlled/spatial_bins_50.csv) | [S13](../results/controlled/table_S13.csv), [deep exchange and discharge](../results/controlled/exchange_discharge.csv) |
| 3u–x | [Matched powers](../validation/controlled/mixing.csv), [tracer curves](../validation/controlled/tracer_curves.csv) | [S14](../results/controlled/table_S14.csv), [12 paired comparisons](../results/controlled/mixing_pairs.csv) |

### Torque and discharge

For response Y, use 3(Y3 − Y2)/Y1 for angle and 3(Y5 − Y4)/Y1 for D/W, where each subscript refers to the corresponding geometry at one Re. The contrast is the magnitude of the angle response minus that of the D/W response. The factor 3 scales each difference by the ratio of the design half-range to the test separation. Both torque components use the same total G1 power number in the denominator. Add signed components before taking magnitudes. The last 50 iterations provide an averaging check on the final values. The [model comparison](../experiments/controlled/study.py) uses the dimensionless power number directly at each Re.

Kinetic energy fractions use volume-weighted squared absolute velocities. Subtract inward from outward flux for the net discharge in L/s. The main cylinder is centered at C + D/9 with radius 0.60 D and half-height 0.30 D. Its contrast changes sign between Re = 10 and 20. The choice of surface affects the sign at Re = 10. The Fluent power contrast changes sign between Re = 40 and 50.

### Dissipation and interaction

Sum viscosity times squared Fluent strain rate times cell volume over the liquid. Compare with the same iteration's shaft power including the wetted shaft. The absolute fractional imbalance must be below 0.05 for all five geometries at a given Re. Of 45 points, 27 meet this condition individually. Only Re = 5, 10, 20, 40 and 50 have complete groups. The other records remain available for diagnostics.

Cells within 0.05 D of the rotor take priority. The wall region includes remaining cells within 0.05 D of the side or base. The bulk contains all others. Shares use integrated dissipation. For the change from Re = 40 to 50, each regional contribution uses G1 shaft power as a common denominator. The residual accounts for incomplete closure.

At each Re of the factorial design, the five base points and four corners span three angles and three D/W ratios. Divide the power number at 25° minus that at 35° by G1's total power number. Subtract the narrow-blade reduction from the wide-blade reduction in percentage points. At each corner, the additive prediction sums the two corresponding axial points and subtracts G1. Blank residuals in the source table identify the five base points.

### Exchange and tracer transport

Seeding used 40,000 inertia-free particles per flow, uniform by liquid volume, with common starting points across Re within a geometry. Integration used a lowest-order Raviart–Thomas reconstruction of frozen relative face fluxes, analytical cell exit times and no molecular diffusion. The planes at 125 and 250 mm above the base separate three layers. A particle loses its retained status on its first exit. Deep exchange requires penetration more than 30 mm beyond an initial boundary within 50 revolutions. The azimuthal control quantifies apparent crossings. We do not subtract this fraction.

The 24 equal-height bands and 10 equal-area annuli use zero-based indices. Each layer spans eight bands. Weight retention by current particle count and normalized concentration by liquid volume. Figure 3s instead uses the initial count in each layer. Only G1 matches the tracer study in geometry, Re and turn number across the two analyses.

P10, P40 and P80 refer to G1's Reynolds number. Each other geometry uses its own speed to match shaft power within ±1%. Tracer release was a sphere of radius 9 mm centered at (75, 0, 300) mm relative to the tank base center. A separate finite-volume solver used frozen relative mass fluxes, limited upwind reconstruction, no boundary flux and diffusivity 8.92739 × 10⁻¹³ m²/s. The first step used backward Euler, followed by second-order backward differentiation at 720 steps per revolution.

The volume-weighted concentration standard deviation divided by the volume-weighted mean defines CoV. The first step at or below 0.05 counts as the mixing time if the next 720 steps also satisfy the bound. The additional turn is excluded. The [transport code](../experiments/controlled/transport.py) checks the stored crossing bracket, the reported maximum over the confirmation turn and the endpoint. The curve files contain selected samples. The short Fluent comparison for G1 at 2.261 W covered 17.415 s and ended before the mixing endpoint.

## Quantitative panels

The [spatial arrays](../validation/controlled/G1_maps.npz) support the reference-impeller velocity and dissipation panels. Panel f samples the 22.5° vertical cut on a 400 × 500 grid, using the source triangle's axial velocity divided by tip speed. Panel j uses the reviewed native strain rates aggregated by centroid over 100 radial and 200 height intervals. The plotted value is the local dissipation power per liquid volume divided by its tank mean. See the [field definitions](../experiments/figures/spatial.py) for masks and array orientation.

The Figure 3 command writes PNG and PDF files in three groups. The model comparison is in `power_contrasts`. The maps for f, j, r and v are in `spatial_panels`. The remaining numerical comparisons, including layer summaries and power offsets, are in `controlled_panels`. The original illustration contains the tank and particle schematics.

## Scope of the supplied records

The code reduces archived case measurements, sample histories and spatial summaries. Repeating field integration, trajectory tracing or the full transient scalar solve requires the original meshes, three-dimensional fields and solver histories. Each matched point has one numerical trajectory. The paired time differences describe these specific operating conditions and release location.
