# ImpellerDiff

**Physics-guided inverse design of four-blade impellers through conditional diffusion**

ImpellerDiff proposes impeller geometries and rotational speeds for a target shaft power. The same forward model can estimate power for a specified design. The reference system is an unbaffled cylindrical tank with four rectangular blades, a tank diameter of 0.30 m, a fluid density of 1,000 kg/m³ and a dynamic viscosity of 1 Pa·s.

[Design variables](docs/method.md) · [Data and models](docs/data.md) · [Reproduce the experiments](docs/reproduction.md) · [CFD validation](docs/validation.md)

![Feasibility-guided geometry diffusion followed by power-guided speed generation](figures/architecture.png)

## Generate designs for 1 W

Run the following commands from a terminal with Conda. The repository includes trained models for CPU inference. Generating designs requires neither the training database nor a CFD installation.

```bash
git clone https://github.com/xuzhizheng/ImpellerDiff.git
cd ImpellerDiff
conda env create -f environment.yml
conda activate impeller-dev
python reproduce.py verify
python reproduce.py generate --target 1 --count 32 --seed 103 --device cpu
```

Open `predictions.csv` in the printed `runs/` directory. Each row gives one candidate with dimensions in millimetres, blade angle in degrees, shaft speed in rpm and power estimates in watts. The `robust_surrogate` column flags designs that meet the ±5% target at all three speeds. The CSV includes every sample so that the denominator stays visible.

## Evaluate a specified design

```bash
python reproduce.py predict --design 2.5 1.2 3 3.5 0.15 0.523599 50
```

The seven values are `T/D`, `H/T`, `T/C`, `D/W`, `E/W`, blade angle **in radians** and Reynolds number. This example describes a 120 mm impeller at approximately 208.33 rpm. The primary model predicts a power number of 3.82016 and a nominal shaft power of 3.97933 W.

| Speed relative to nominal | 99% | 100% | 101% |
|---|---:|---:|---:|
| Predicted shaft power (W) | 3.87444 | 3.97933 | 4.08513 |

The Python interface returns pandas DataFrames.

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

Separate [Fluent calculations](docs/validation.md) cover five representative designs at three speeds. All 15 operating points met the numerical criteria. Fourteen fell within a post hoc ±10% power interval, and four designs met that interval at every speed. These selected cases do not estimate a population success rate.

## Repository guide

| Directory | Contents |
|---|---|
| [impellerdiff](impellerdiff/) | Forward prediction, geometry coordinates, diffusion, speed selection and Python inference |
| [experiments](experiments/) | Training, comparison methods, ablations, interpretation, CAD, torque checks and plotting |
| [data](data/) | Geometry assignments, exclusions, coverage statistics and database checksum |
| [models](models/) | Six sets of pretrained models and calibration parameters |
| [results](results/) | Per-design evaluations, seed summaries, numerical tables and sensitivity analyses |
| [validation](validation/) | STEP solids, mesh statistics, torque series and nominal flow sections |
| [figures](figures/) | [Figures 1–3 and S1–S2](docs/reproduction.md#figures) with links to the corresponding files and commands |
| [tests](tests/) | Offline numerical and model tests |

Run `python reproduce.py --help` for all commands. The [reproduction guide](docs/reproduction.md) lists the inputs and expected outputs for each experiment.

## Data attribution

The training labels come from the [mixing-ann database](https://github.com/chaos-polymtl/mixing-ann) by Valérie Bibeau, Lucka Barbeau, Daria Camilla Boffito and Bruno Blais. Please cite the [upstream dataset](https://github.com/chaos-polymtl/mixing-ann/blob/46df52f0fbbfcf30b86935d6f3454454c93ba232/CITATION.cff) when using its simulations. The [data guide](docs/data.md) identifies the exact revision and checksum.
