# From shaft power to geometry and speed

[Overview](../README.md) · [Method](method.md) · [Data](data.md) · [Reproduction](reproduction.md) · [Figure 3](controlled.md) · [Figure 4](validation.md)

## Design domain

Four identical rectangular blades are spaced 90° apart around a vertical shaft. The liquid occupies an unbaffled cylindrical tank. The model uses six independent geometry variables and one operating variable, in the order below.

| Input | Definition | Admissible interval |
|---|---|---:|
| `T/D` | Tank diameter divided by impeller diameter | 2 to 4 |
| `H/T` | Liquid height divided by tank diameter | 1 to 1.5 |
| `T/C` | Tank diameter divided by the blade placement parameter | 2 to 5 |
| `D/W` | Impeller diameter divided by blade width | 3 to 6 |
| `E/W` | Blade thickness divided by blade width | 0.1 to 0.2 |
| `theta` | Blade tilt from vertical, in radians | 0 to π/3 |
| `Re` | Impeller Reynolds number | 1 to 100 |

The blade width is constant from hub to tip. The data interface reconstructs `D/W_Hub` from `D/W`. In the [CAD definition](../experiments/validation/cad.py), the lower edge of the untilted blade is at height $C$. Rotation about its radial midline at $C+W/2$ changes the elevation of the lowest corner. Use this definition when interpreting clearance.

## Power and rotational speed

Let $N$ denote revolutions per second, $D$ the impeller diameter in metres, $\rho$ density and $\mu$ dynamic viscosity. The dimensionless power number $N_p$ and Reynolds number determine the dimensional result.

$$
Re = \frac{\rho N D^2}{\mu}, \qquad
N = \frac{\mu Re}{\rho D^2}, \qquad
P = N_p \rho N^3 D^5.
$$

Combining these equations yields the quantity used to condition the diffusion model.

$$
\Pi = N_p Re^3 \frac{T}{D} = P\frac{\rho^2 T}{\mu^3}.
$$

At $T=0.30$ m, $\rho=1000$ kg/m³ and $\mu=1$ Pa·s, the numerical value of $\Pi$ is 300,000 times the power in watts. The network receives $c=\ln \Pi$. The public prediction and generation commands use these fixed physical settings.

## Forward prediction

The [forward model](../impellerdiff/forward.py) fits a smooth quadratic trend to $\ln(N_p Re)$. Its inputs are scaled geometric ratios, angle, $\ln Re$ and $\sqrt{Re}$. An XGBoost regressor estimates the remaining error on the log scale. The prediction exponentiates the sum and divides by $Re$.

Each fold has separate coefficients, residual trees and calibration errors. For a specified geometry the power number can vary with speed. The code evaluates the forward model at each of the three Reynolds numbers.

## Feasibility-guided geometry diffusion

1. Evaluate the smooth trend at 65 logarithmically spaced Reynolds numbers. Interpolate log power within each interval and intersect it with the ±5% target band narrowed by the calibration margin.
2. Sum the lengths of the surviving intervals in **linear Reynolds number** and divide by 99. This gives the feasible probability mass $M(g,c)$ under a uniform prior on $[1,100]$.
3. Pair each training geometry with two independently drawn log-power conditions. Retain pairs with positive mass. Divide each mass by the mean within its log-power bin, using 64 bins.
4. Fit a conditional noise predictor to six normalized geometry coordinates. The sampler balances 32 log-power bins and applies the feasibility weights. The unweighted control uses the same retained pairs.
5. Generate geometries with 40 DDIM steps and classifier-free guidance of 1.3. The training schedule has 128 noise levels and a condition dropout probability of 0.12.

For a fixed target, let the expectation run over the geometries with positive mass. Weighting by mass increases the expected mass by $\operatorname{Var}(M)/\mathbb{E}[M]$. The [theory check](../experiments/analysis/theory.py) evaluates this identity on the training support. The identity alone gives no guarantee about generated samples.

## Power-guided speed generation

For each proposed geometry, [the speed selector](../impellerdiff/physics.py) samples an operating point from the feasible intervals in proportion to their lengths. If the total mass is zero, the closest trend-grid value supplies a starting point. The full predictor scores that point and a trial correction bounded by 0.15 in $\ln Re$. The correction is retained only if it reduces the absolute error relative to the local log-power target.

The reported three-speed test compares the resulting power to the **requested** target at 99%, 100% and 101% of nominal speed. Each speed must stay inside the Reynolds-number domain. Calibration quantiles describe errors on the calibration split. Selection can change the error distribution.

## Model identifiers

| Identifier in result files | Source of geometry | Source of speed |
|---|---|---|
| `DDOM` | Joint diffusion | Joint diffusion |
| `DDOM+A` | Feasibility-weighted geometry diffusion | Joint sample at the same target, seed and index |
| `DDOM+B` | Joint diffusion | Power-guided speed generation |
| `DDOM+A+B` | Feasibility-weighted geometry diffusion | Power-guided speed generation |
| `unweighted` | Equally weighted feasible pairs | Power-guided speed generation |

`DDOM+A+B` is ImpellerDiff. The [comparison models](../experiments/baselines/) include uniform geometry sampling, joint search, a conditional variational autoencoder, a mixture density network and a conditional invertible neural network. The three learned geometry baselines model the point mass at zero tilt separately.
