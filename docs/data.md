# Data and model reference

[Overview](../README.md) · [Method](method.md) · [Data](data.md) · [Reproduction](reproduction.md) · [Figure 3](controlled.md) · [Figure 4](validation.md)

## Source simulations

Valérie Bibeau, Lucka Barbeau, Daria Camilla Boffito and Bruno Blais provide the [mixing-ann simulations](https://github.com/chaos-polymtl/mixing-ann) and [citation metadata](https://github.com/chaos-polymtl/mixing-ann/blob/46df52f0fbbfcf30b86935d6f3454454c93ba232/CITATION.cff). Their Lethe calculations supply the power-number labels. The independent Fluent examples are stored separately under [validation](../validation/).

The repository references the source database by its [exact revision](https://github.com/chaos-polymtl/mixing-ann/tree/46df52f0fbbfcf30b86935d6f3454454c93ba232). To obtain the database, run

```bash
python reproduce.py fetch-data
```

To use a file you already have, substitute its path in

```bash
python reproduce.py fetch-data --source /path/to/mixer_database_0-99999.txt
```

Both commands verify the file before storing it under `data/raw/`. A matching local copy is reused. The expected SHA-256 is `ce0075d005eb5be7a4282323486122e3069cdba916b3da6f6d81993eb540e9bf`. Preserve the byte encoding and line endings when copying the file.

If a download fails, use the `--source` command with an existing copy of the pinned revision. If the local cache fails verification, a verified import backs up the damaged file under a unique `.bak` name in `data/raw/` before replacement. A failed checksum leaves the original file in place.

## Rows and split definitions

The tab-separated source has 100,000 rows. Each row contains a mixer identifier, eight named inputs and either a power number or a simulation failure flag. The [reader](../impellerdiff/forward.py) checks the field names, equal blade widths and numerical validity. The 299 explicitly failed simulations appear in [exclusions.csv](../data/splits/exclusions.csv). The remaining 99,701 rows have distinct geometries.

Join on `mixer_id`. The `filtered_index` in [assignments.csv](../data/splits/assignments.csv) counts valid rows from zero. The `geometry_id` groups identical geometries independently of rotational speed.

| Split | Training | Validation | Calibration | Test | Buffer | Outside pool |
|---|---:|---:|---:|---:|---:|---:|
| `primary` | 69,791 | 9,970 | 9,970 | 9,970 | 0 | 0 |
| `angle_fold_1` | 43,422 | 5,428 | 5,428 | 14,113 | 1,400 | 29,910 |
| `angle_fold_2` | 42,465 | 5,308 | 5,308 | 13,868 | 2,842 | 29,910 |
| `angle_fold_3` | 42,506 | 5,314 | 5,313 | 13,907 | 2,751 | 29,910 |
| `angle_fold_4` | 42,470 | 5,309 | 5,309 | 13,944 | 2,759 | 29,910 |
| `angle_fold_5` | 43,545 | 5,443 | 5,443 | 13,959 | 1,376 | 29,910 |

The primary split randomly partitions complete geometries. The angle folds use only the primary training pool. Each fold holds out a different 12° interval, starting at 0°, 12°, 24°, 36° or 48°. The upper endpoint belongs to the next interval except at 60°. An adjacent 1.2° buffer separates each test interval from the eligible pool. Every primary training row appears in exactly one angle test interval.

[Coverage](../data/splits/coverage.csv) lists feature and power quantiles by subset. [Split diagnostics](../data/splits/audit.csv) include distances to training geometries. [The manifest](../data/splits/manifest.json) records hashes and the label audit.

## Checkpoints

Each [model directory](../models/) represents one split. Use the files from the same directory together.

| File | Role |
|---|---|
| `predictor.json` and `xgboost.ubj` | Feature order, polynomial coefficients and residual trees |
| `calibration.json` | Fold-specific log-power range, error margins and weighting statistics |
| `geometry.pt` | Feasibility-weighted geometry diffusion used by ImpellerDiff |
| `joint.pt` | Joint geometry and Reynolds-number diffusion |
| `unweighted.pt` | Geometry diffusion with equal weights on feasible training pairs |
| `*.training.json` | Training parameters, validation losses and selected update |
| `cVAE.pt`, `cINN.pt`, `MDN.pt` | Conditional geometry baselines with separate zero-angle components |

The primary geometry network reached its lowest validation loss at update 6,000. Training ended at update 6,800. The forward MLP and direct XGBoost comparisons supply held-out predictions and [fitting code](../experiments/baselines/train.py).

## Output columns

| Column | Interpretation |
|---|---|
| `D_mm`, `H_mm`, `C_mm`, `W_mm`, `E_mm` | Geometry in millimetres using the [blade placement convention](method.md) |
| `theta`, `angle_deg` | Blade tilt in radians and degrees |
| `rpm`, `Re`, `Np` | Nominal speed, Reynolds number and predicted power number |
| `minus_W`, `nominal_W`, `plus_W` | Predicted power at 99%, 100% and 101% of nominal speed |
| `target_W`, `robust_surrogate` | Requested power and three-speed surrogate test for generated designs |

A blank power means that the perturbed Reynolds number is outside [1, 100]. It counts as a miss. The compressed benchmark files use `minus_ratio`, `nom_ratio` and `plus_ratio` for predicted power divided by target power. A row is identified by its fold, method, target index, sampling seed and slot. Target indices and slots start at zero.

The [result tables](../results/tables/) use percentages for columns ending in `_pct`. In the [baseline results](../results/baselines/) the hit columns are fractions.
