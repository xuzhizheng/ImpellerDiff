# ImpellerDiff

**Physics-guided inverse design of impellers through conditional diffusion**

Give ImpellerDiff a target shaft power in watts. It proposes impeller geometries and rotational speeds, then predicts power at nominal speed and at ±1% speed. You can also evaluate an existing design.

[Quick start](#quick-start) · [Python API](#python-interface) · [Results](#interpret-the-results) · [All figures and tables](docs/reproduction.md) · [Directory map](#directory-map)

| [Reproduce Figure 3](docs/controlled.md) | [Reproduce Figure 4](docs/validation.md) |
|:---|:---|
| Six controlled studies of flow and mixing (G1–G5) | Five generated designs at three speeds (S1–S5) |
| `python reproduce.py fig3` | `python reproduce.py fig4` |

![Feasibility-guided geometry diffusion followed by power-guided speed generation](figures/architecture.png)

## Quick start

Clone the repository or [download the ZIP](https://github.com/xuzhizheng/ImpellerDiff/archive/refs/heads/main.zip) and extract it. For a ZIP download, start in the extracted folder containing `reproduce.py` and skip the first two commands.

```bash
git clone https://github.com/xuzhizheng/ImpellerDiff.git
cd ImpellerDiff
conda env create -f environment.yml
conda activate impeller-dev
python reproduce.py verify
```

After setup, the examples below run offline on a CPU with the supplied models and records. They require no training database or Fluent installation. The [reference system](docs/method.md) has four rectangular blades in an unbaffled cylindrical tank of diameter 0.30 m. The reference fluid density is 1,000 kg/m³ and the dynamic viscosity is 1 Pa·s.

### Reproduce the paper results

```bash
python reproduce.py paper
```

Open **`index.html`** in the printed `runs/` directory. The report links Tables 1–5 and S10–S14, quantitative panels, numerical checks and supporting CSV files. It uses archived predictions, device timings and CFD records. See [what each command rebuilds](docs/reproduction.md#commands-and-inputs) for the full source-data audit and training instructions.

### Generate designs for 1 W

```bash
python reproduce.py generate --target 1 --count 32 --seed 103 --device cpu
```

Open `predictions.csv` in the printed directory. Each row gives one candidate with dimensions in millimetres, blade angle in degrees, shaft speed in rpm and power estimates in watts. The `robust_surrogate` column flags designs that meet the ±5% target at all three speeds. The CSV retains every sample, including misses. See the [output columns](docs/data.md#output-columns) for units and boundary cases.

### Evaluate a specified design

```bash
python reproduce.py predict --design 2.5 1.2 3 3.5 0.15 0.523599 50
```

The seven values are `T/D`, `H/T`, `T/C`, `D/W`, `E/W`, blade angle **in radians** and Reynolds number. This example describes a 120 mm impeller at approximately 208.33 rpm. The primary model predicts a power number of 3.82016 and a nominal shaft power of 3.97933 W.

| Speed relative to nominal | 99% | 100% | 101% |
|---|---:|---:|---:|
| Predicted shaft power (W) | 3.87444 | 3.97933 | 4.08513 |

## Python interface

Run Python from the repository root. Both functions return pandas DataFrames. The [method guide](docs/method.md#design-domain) lists the valid input ranges.

```python
from impellerdiff.inference import generate, predict

point = predict([2.5, 1.2, 3, 3.5, 0.15, 0.523599, 50])
candidates = generate(1.0, count=32, seed=103)
hits = candidates.loc[candidates["robust_surrogate"]]
print(hits[["D_mm", "angle_deg", "rpm", "nominal_W"]].head())
```

## Interpret the results

| Evaluation | Geometry holdout | Five buffered angle folds |
|---|---:|---:|
| [Mean absolute error in forward power](results/tables/T2_forward.csv) | 0.01544 W | 0.18341 W |
| [Three-speed surrogate hit rate](results/tables/T2_inverse.csv) | 99.54 ± 0.22% | 96.39 ± 0.29% |
| Three-speed hits / evaluated designs | 10,193 / 10,240 | 49,353 / 51,200 |

The hit rate uses the same surrogate that guides speed selection. The uncertainty shown is the sample standard deviation over ten sampling seeds. Angle-fold generation conditions on power alone. Only [880 of 51,200 candidates](results/tables/T5_heldout_angle.csv) both entered the omitted angle range and met the three-speed target.

The [five generated impellers](docs/validation.md) were each evaluated at three speeds in Fluent. All 15 solutions passed the numerical checks. Nominal deviations ranged from +1.56% to +8.61%. Three of five designs met ±5% at nominal speed. Across speeds, 8 of 15 points met that tolerance, including all three speeds for S5. These selected designs cannot establish the overall hit rate.

## Figures and tables

Run each command from the repository root. Use `python reproduce.py --help` for all options.

| Material | Run separately | Source and scope |
|---|---|---|
| [Figure 1](figures/architecture.png) | Supplied diagram | [Geometry diffusion and speed selection](docs/method.md) |
| [Figure 2](figures/mechanisms.png) | `python reproduce.py fig2` | [Geometry effects and speed sensitivity](results/mechanisms/) |
| [Figure 3](figures/mechanism_fluent.png) | `python reproduce.py fig3` | [Six controlled studies and quantitative panels](docs/controlled.md) |
| [Figure 4](figures/cases_fluent.png) | `python reproduce.py fig4` | [Torque reconstruction, flow maps and power deviations](docs/validation.md) |
| [Figures S1–S2](figures/supplement/) | `python reproduce.py supplement` | [Miss counts and convergence](results/supplement/) |
| [Tables 1–5](results/tables/) | `python reproduce.py tables` | [Source database required](docs/data.md#source-simulations) for the additional label and split checks |
| [Table 3](results/tables/T3_timing.csv) | `python reproduce.py timing-records` | [Archived CPU and GPU measurements](docs/reproduction.md#timing) |
| [Tables S10–S14](results/controlled/) | `python reproduce.py controlled` | [45 base flows, 12 factorial corners and 15 matched-power cases](docs/controlled.md#study-design) |

## Data attribution

The training labels come from the [mixing-ann database](https://github.com/chaos-polymtl/mixing-ann) by Valérie Bibeau, Lucka Barbeau, Daria Camilla Boffito and Bruno Blais. Please cite the [upstream dataset](https://github.com/chaos-polymtl/mixing-ann/blob/46df52f0fbbfcf30b86935d6f3454454c93ba232/CITATION.cff) when using its simulations. The [data guide](docs/data.md) identifies the exact revision and checksum.

## Directory map

Expand a directory to explore its subfolders, key files and related guides. All paths are relative to the repository root.

<details>
<summary>data/ — Source simulations, geometry splits and coverage</summary>

[Open data/](data/) · [Source database](docs/data.md#source-simulations) · [Split definitions](docs/data.md#rows-and-split-definitions)

- [splits/](data/splits/) — [Assignments](data/splits/assignments.csv), [exclusions](data/splits/exclusions.csv) and [coverage](data/splits/coverage.csv).
- [Split diagnostics](data/splits/audit.csv) give the distances to training geometries. The [manifest](data/splits/manifest.json) records the database checksum and sample counts.

</details>

<details>
<summary>impellerdiff/ — Power prediction, geometry diffusion and speed selection</summary>

[Open impellerdiff/](impellerdiff/) · [Method guide](docs/method.md) · [Python examples](#python-interface)

- [inference.py](impellerdiff/inference.py) — Generate designs for a power target or evaluate a specified design.
- [forward.py](impellerdiff/forward.py) and [dimensional.py](impellerdiff/dimensional.py) — Predict the power number and convert it to shaft power.
- [diffusion.py](impellerdiff/diffusion.py) and [physics.py](impellerdiff/physics.py) — Train and sample the diffusion models and select rotational speeds.
- [inverse.py](impellerdiff/inverse.py) — Transform design coordinates and run the joint search baseline.

</details>

<details>
<summary>experiments/ — Training, comparison methods, ablations and analysis</summary>

[Open experiments/](experiments/) · [Reproduction guide](docs/reproduction.md) · [Training sequence](experiments/pipeline.py) · [Split construction](experiments/splits.py)

- [paper.py](experiments/paper.py) — Build the [offline report](experiments/report.html) and validate its file links.
- [ablation/](experiments/ablation/) — Compare geometry generation, speed selection and feasibility weighting in Table 4.
- [baselines/](experiments/baselines/) — Fit and evaluate the forward and inverse comparison methods.
- [analysis/](experiments/analysis/) — Recompute metrics, geometry sensitivities and feasible operating ranges.
- [validation/](experiments/validation/) — Construct CAD solids and recover shaft power from torque histories.
- [controlled/](experiments/controlled/) — Recompute the controlled experiments and Tables S10–S14.
- [figures/](experiments/figures/) — Plot quantitative comparisons for Figures 2–4, S1 and S2.

</details>

<details>
<summary>models/ — Pretrained predictors, diffusion models and calibration parameters</summary>

[Open models/](models/) · [Checkpoint guide](docs/data.md#checkpoints) · [Model identifiers](docs/method.md#model-identifiers)

Use the predictor, calibration parameters and conditional models from the same split.

- [primary/](models/primary/) — Geometry holdout.
- [angle_fold_1/](models/angle_fold_1/) — Blade angles from 0° to 12° withheld.
- [angle_fold_2/](models/angle_fold_2/) — Blade angles from 12° to 24° withheld.
- [angle_fold_3/](models/angle_fold_3/) — Blade angles from 24° to 36° withheld.
- [angle_fold_4/](models/angle_fold_4/) — Blade angles from 36° to 48° withheld.
- [angle_fold_5/](models/angle_fold_5/) — Blade angles from 48° to 60° withheld.

</details>

<details>
<summary>results/ — Benchmark tables, predictions and physical interpretation</summary>

[Open results/](results/) · [Numerical reproduction](docs/reproduction.md#reproduce-the-numerical-results) · [Sampling and aggregation](docs/reproduction.md#sampling-and-aggregation)

- [tables/](results/tables/) — [Split counts](results/tables/T1_splits.csv), [forward errors](results/tables/T2_forward.csv), [inverse design](results/tables/T2_inverse.csv), [CPU and GPU timing](results/tables/T3_timing.csv), [factorial ablation](results/tables/T4_factorial.csv), [weighting](results/tables/T4_weight.csv) and [angle coverage](results/tables/T5_heldout_angle.csv).
- [ablation/](results/ablation/) — Paired design samples and feasibility weighting comparisons.
- [baselines/](results/baselines/) — Forward predictions and inverse design scores.
- [controlled/](results/controlled/) — Tables S10–S14, model comparisons and transport diagnostics.
- [timing/](results/timing/) — Paired CPU and GPU measurements for Table 3.
- [mechanisms/](results/mechanisms/) — Geometry effects, feature attribution and speed sensitivity for Figure 2.
- [theory/](results/theory/) — Feasible mass across target powers.
- [supplement/](results/supplement/) — Training statistics, operating intervals and [miss counts for Figure S1](results/supplement/targets.csv).

**Predictions by split**

| Holdout | Ablations | Baselines |
|---|---|---|
| Geometry | [primary/](results/ablation/primary/) | [primary/](results/baselines/primary/) |
| Angle fold 1 | [angle_fold_1/](results/ablation/angle_fold_1/) | [angle_fold_1/](results/baselines/angle_fold_1/) |
| Angle fold 2 | [angle_fold_2/](results/ablation/angle_fold_2/) | [angle_fold_2/](results/baselines/angle_fold_2/) |
| Angle fold 3 | [angle_fold_3/](results/ablation/angle_fold_3/) | [angle_fold_3/](results/baselines/angle_fold_3/) |
| Angle fold 4 | [angle_fold_4/](results/ablation/angle_fold_4/) | [angle_fold_4/](results/baselines/angle_fold_4/) |
| Angle fold 5 | [angle_fold_5/](results/ablation/angle_fold_5/) | [angle_fold_5/](results/baselines/angle_fold_5/) |

</details>

<details>
<summary>validation/ — CAD geometry, mesh quality and Fluent measurements</summary>

[Open validation/](validation/) · [CFD validation guide](docs/validation.md) · [Power reconstruction](docs/validation.md#reconstruct-the-power)

- [controlled/](validation/controlled/) — The G1–G5 series, factorial corners, [STEP files](validation/controlled/cad/) and mixing study.
- [cad/](validation/cad/) — STEP solids, [design dimensions](validation/cad/case_parameters.csv) and [operating points](validation/cad/operating_points.csv).
- [mesh/](validation/mesh/) — [Mesh quality and near-wall resolution](validation/mesh/mesh.csv) for the five designs.
- [fluent/](validation/fluent/) — Nominal flow sections, [power at all 15 operating points](validation/fluent/power_15.csv) and [numerical checks](validation/fluent/evidence.json).
  - [torque/](validation/fluent/torque/) — Rotor and stationary-wall moments for each design and speed.

</details>

<details>
<summary>figures/ — Manuscript Figures 1–4 and supplementary Figures S1–S2</summary>

[Open figures/](figures/) · [Figure reproduction guide](docs/reproduction.md#figures)

- [Figure 1](figures/architecture.png) — ImpellerDiff architecture.
- [Figure 2](figures/mechanisms.png) — Geometry, power sensitivity and operating conditions.
- [Figure 3](figures/mechanism_fluent.png) — Controlled geometry, fluid transport and matched-power mixing.
- [Figure 4](figures/cases_fluent.png) — Fluent validation at three speeds.
- [supplement/](figures/supplement/) — [Figure S1](figures/supplement/SI_targets.pdf) shows robust misses by target and holdout. [Figure S2](figures/supplement/SI_convergence.pdf) shows convergence at perturbed speeds.

</details>

<details>
<summary>tests/ — Model, numerical and figure checks</summary>

[Open tests/](tests/) · [Environment and test commands](docs/reproduction.md#environment)

- [test_reproduction.py](tests/test_reproduction.py) — Reference comparisons, report links and guide navigation.
- [test_controlled.py](tests/test_controlled.py) — Controlled experiments and mixing diagnostics.
- [test_data.py](tests/test_data.py) — Verified imports, download errors and recovery of damaged caches.
- [test_inference_inputs.py](tests/test_inference_inputs.py) — Parameter types, ranges and device selection.
- [test_plot_fonts.py](tests/test_plot_fonts.py) — Portable figure labels.
- [test_models.py](tests/test_models.py) — Conditional distributions and diffusion checkpoints.
- [test_study.py](tests/test_study.py) — Physical units, design bounds, inference, torque histories and supplementary miss counts.

</details>

<details>
<summary>docs/ — Research guides and technical reference</summary>

[Open docs/](docs/)

- [method.md](docs/method.md) — Design variables, physical relations and conditional generation.
- [data.md](docs/data.md) — Source database, geometry splits, checkpoints and output columns.
- [controlled.md](docs/controlled.md) — Figure 3 and Tables S10–S14.
- [reproduction.md](docs/reproduction.md) — Environment, commands, numerical tables and figures.
- [validation.md](docs/validation.md) — Figure 4, representative designs, CFD setup and numerical criteria.

</details>

**Root files** · [Conda environment](environment.yml) · [PowerShell launcher](dev.ps1) · [Command-line entry point](reproduce.py) · [File checksums](checksums.json)
