# Reproducing the experiments

[Overview](../README.md) · [Method](method.md) · [Data](data.md) · [Reproduction](reproduction.md) · [Figure 3](controlled.md) · [Figure 4](validation.md)

## Environment

Use Python 3.12 from the repository root. The [Conda environment](../environment.yml) includes PyTorch, XGBoost, SciPy, pandas, Matplotlib, CadQuery and the PDF inspection libraries. The reference models used PyTorch 2.10.0 with CUDA 12.8. CPU inference is the default. The model training functions select CUDA when available.

```bash
conda env create -f environment.yml
conda activate impeller-dev
python reproduce.py verify
python -m unittest discover -s tests -v
```

If `impeller-dev` already exists with the required packages, activate it directly. From an Anaconda PowerShell prompt, `.\dev.ps1 reproduce.py verify` and `python reproduce.py verify` in the activated environment perform the same check.

The integrity check uses only the Python standard library. It verifies the [checksums](../checksums.json) for the reference files and checks the database if present. The offline tests cover inference, bounds, physical units, conditional models, a small CPU training example and the torque records. Run with Python assertions enabled.

## Offline report

```bash
python reproduce.py paper
```

Open `index.html` in the printed folder. The report works without a web server. Keep the folder together when sharing it. The run verifies the input hashes, aggregates 614,400 method evaluations, reconstructs shaft power from the torque histories and rebuilds the controlled comparisons. Each of 22 benchmark and study CSV files is checked against its published reference. Figure 2 adds a separate check of the feature shares. The `replay.json` file lists the software versions, matched tables, input manifest digest and output hashes.

The report uses the archived splits, predictions, timing measurements and field extracts. It runs no new training or CFD calculation. To check the source labels and angle buffers against the original database as well, run the [source-data commands](#reproduce-the-numerical-results).

## Commands and inputs

Each computation writes to a separate `runs/<timestamp>_<command>/` directory and saves its arguments in `command.json`. The `verify` command is read-only. The `fetch-data` command stores the database under `data/raw/`. The equivalent module entry point is `python -m impellerdiff`.

| Command after `python reproduce.py` | Main output | Source database |
|---|---|---|
| `verify` | Check reference files and recompute 12 CSV files in a temporary directory | Optional |
| `paper` | Offline report, tables and quantitative figures | Optional |
| `fetch-data` or `fetch-data --source PATH` | [Verified database cache](data.md#source-simulations) | Download or local copy |
| `predict --design 2.5 1.2 3 3.5 0.15 0.523599 50` | One design evaluated at three speeds | Optional |
| `generate --target 1 --count 32 --seed 103` | Geometry and speed candidates | Optional |
| `cfd` | Recomputed torque windows and power comparisons | Optional |
| `cad` | Ten STEP solids, geometry and operating-point tables | Optional |
| `controlled` | [Six numerical studies](controlled.md) and Tables S10–S14 | Optional |
| `timing-records` | CPU and GPU medians in Table 3 | Optional |
| `fig2` | Geometry effects and feature shares | Optional |
| [`fig3`](controlled.md) | Recomputed controlled studies and quantitative panels | Optional |
| [`fig4`](validation.md) | Recomputed torque and power comparisons and verified figure exports | Optional |
| `supplement` | Figures S1–S2 | Optional |
| `split` | Rebuilt assignments, exclusions, diagnostics and coverage | Required |
| `models` | Forward replay errors and network loading checks | Required |
| `tables` | Benchmark and CFD tables from the reference predictions | Required |
| `theory` | Feasible-mass identities and training-pair diagnostics | Required |
| `analyze` | Geometry effects, feature attribution, speed sensitivity and coverage | Required |
| `train` | Fitted models, conditional samples, comparisons and interpretation | Required |
| `timing-smoke`, `timing` | Single-thread CPU latency measurements | Required |

## Reproduce the numerical results

```bash
python reproduce.py fetch-data
python reproduce.py split
python reproduce.py models
python reproduce.py theory
python reproduce.py tables
```

Use `models` to replay the six forward predictors on the corresponding test rows. It also checks the parameter shapes of 18 diffusion networks and 18 conditional baselines. Use `tables` to recompute the benchmark and controlled tables from the archived sample set and check label values, angle assignments and exclusion buffers against the source. The `paper` and `tables` commands use the same aggregation code.

| Question | Reference result |
|---|---|
| How many geometries are assigned to each subset? | [Split counts](../results/tables/T1_splits.csv) |
| How accurately is power predicted? | [Forward regression](../results/tables/T2_forward.csv) |
| How often do proposed designs meet the target? | [Inverse comparisons](../results/tables/T2_inverse.csv) |
| How do geometry generation and speed selection interact? | [Factorial ablation](../results/tables/T4_factorial.csv) |
| What changes with feasible-mass weighting? | [Weighting comparison](../results/tables/T4_weight.csv) |
| How often do designs enter an omitted angle interval? | [Angle coverage](../results/tables/T5_heldout_angle.csv) |
| How much time did generation take? | [Table 3](../results/tables/T3_timing.csv) |
| How do geometry and flow affect transport? | [Tables S10–S14](../results/controlled/) |
| How does CFD power compare with the target? | [Operating points](../results/tables/Fig4_Fluent.csv) |

### Sampling and aggregation

Each fold divides the interval between its training log-power 1st and 99th percentiles into 32 equal bins. The midpoints define its targets. The primary target grid ranges from approximately 0.003081 W to 29.90 W. Equal target indices in different folds can correspond to different powers.

Each method has 32 targets × 10 sampling seeds × 32 candidates per fold. The training seed is `20261205`. The sampling seeds are `103, 227, 397, 761, 1009, 1301, 1601, 1901, 2203, 2503`. Paired variants reuse geometry or speed components. The 614,400 evaluation rows include these shared samples and the unweighted control.

The primary result averages over sampling seeds. For the angle study, average the five folds equally within each seed, then report the mean and sample standard deviation across seeds. The [seed-level table](../results/tables/by_seed_pct.csv) supports paired comparisons. Sampling variation excludes variation from refitting the networks. Joint search uses more forward evaluations per proposal. The [fold-level results](../results/baselines/inverse_by_fold.csv) include the call counts.

## Train and analyze

```bash
python reproduce.py train
```

The [training sequence](../experiments/pipeline.py) fits the trend and residual trees, calibrates the speed selector, and trains joint, weighted and unweighted diffusion networks per fold. It evaluates paired variants, fits comparison methods, scores the candidates with a second predictor and computes the geometry and speed analyses. The fitted parameters and outputs remain under the new run directory. The second predictor shares the training observations with the main model. Subsequent CLI commands continue to use the bundled reference models and predictions.

Run `python reproduce.py analyze` to estimate sensitivities using the supplied models. The [mechanism results](../results/mechanisms/) include permutation importance, interventional Shapley values, accumulated local effects, local speed elasticity, feasible interval widths and angle coverage.

The geometry analysis reuses recorded weighted samples and draws the unweighted comparison again. For the published plots, `fig2` uses the archived analysis tables.

A single-target request draws a different random sequence from the full target batch. CPU and GPU outputs may also differ. To use a particular fold, run `python reproduce.py generate --target 1 --fold angle_fold_3 --count 32 --seed 103`. This selects the model trained without the 24° to 36° interval. It places no angle constraint on the generated geometry.

## Figures

| Figure | Subject | File | Command after `python reproduce.py` |
|---|---|---|---|
| 1 | ImpellerDiff architecture | [Architecture](../figures/architecture.png) | Supplied diagram |
| 2 | Geometry, power sensitivity and operating conditions | [Physical interpretation](../figures/mechanisms.png) | `fig2` |
| 3 | Controlled geometry, flow and mixing | [Six comparisons](../figures/mechanism_fluent.png) | `fig3` |
| 4 | Fluent validation of five designs at three speeds | [Fluent results](../figures/cases_fluent.png) | `fig4` |
| S1 | ImpellerDiff robust misses by target and holdout | [Miss counts](../figures/supplement/SI_targets.pdf) | `supplement` |
| S2 | Convergence at perturbed speeds | [Convergence](../figures/supplement/SI_convergence.pdf) | `supplement` |

Figure S1 counts designs that fail the three-speed criterion out of 320 submissions per target and holdout. Each row uses the target grid of its own training set. [Table 4](../results/tables/T4_factorial.csv) compares the four geometry and speed configurations across all targets.

```bash
python reproduce.py cad
python reproduce.py cfd
python reproduce.py fig2
python reproduce.py fig3
python reproduce.py fig4
python reproduce.py supplement
```

The repository supplies Figure 1 as a diagram. Figure 2 redraws the archived analysis with the repository layout. [Figure 3](controlled.md) exports three groups of quantitative panels, with the original schematics preserved in the supplied manuscript image. [Figure 4](validation.md) reconstructs the power table and checks embedded text, layout and numerical labels. Figures 2, 4, S1 and S2 use Arial where available and Matplotlib's bundled DejaVu Sans otherwise. Font metrics and file metadata can vary by platform.

## Timing

Run `python reproduce.py timing-records` to recreate [Table 3](../results/tables/T3_timing.csv) from the [recorded requests](../results/timing/). Each device configuration includes three batch measurements per method (10,240 designs per batch) and 960 individual requests per method (32 designs per request). The batch seed and target indices are −1. Compute each median before rounding, then report 100 × (1 − ImpellerDiff median / joint search median).

The measurements used one CPU thread on an Intel Core Ultra 9 275HX. In the GPU-assisted configuration, an NVIDIA GeForce RTX 5080 Laptop GPU handled XGBoost inference for both methods and diffusion sampling for ImpellerDiff. Timings include transfers and synchronization. The device configurations ran in separate sessions. The following commands measure performance locally on the CPU.

`python reproduce.py timing-smoke` checks both timing modes. `python reproduce.py timing` measures three repetitions with one CPU thread, 32 designs per target and alternating method order. Batch measurements aggregate 32 targets over ten seeds. Single-target measurements record individual requests. Model loading, search-index construction and subsequent scoring are excluded. Report timings with the corresponding hardware and thread configuration.
