"""Command-line interface for inference, evaluation, training and visualization."""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from .data import check_data, fetch
from .paths import ABLATION, FOLDS, MODELS, RAW, RESULTS, ROOT, SPLITS


def parser():
    app = argparse.ArgumentParser(description=__doc__)
    commands = app.add_subparsers(dest="command", required=True)
    for name, description in {
        "verify": "Check reference hashes and recompute 12 CSV files using only standard Python",
        "paper": "Recompute tables and plots offline and build a local HTML report",
        "models": "Replay the six forward predictors and load all comparison networks",
        "tables": "Recompute benchmark and CFD tables and audit the original database",
        "split": "Reconstruct grouped and buffered splits",
        "theory": "Check the feasible-mass identity at 32 targets",
        "train": "Fit and evaluate all models on six splits",
        "analyze": "Estimate geometry and speed effects with the reference models",
        "cad": "Construct the representative STEP solids and verify volumes",
        "cfd": "Recalculate shaft power from the recorded torque and speed",
        "fig2": "Plot the geometry and operating conditions in Figure 2",
        "controlled": "Recompute the six controlled studies and Tables S10-S14",
        "fig3": "Recompute Tables S10–S14 and plot the quantitative panels of Figure 3",
        "fig4": "Reconstruct power and plot the five designs at three speeds in Figure 4",
        "timing-records": "Rebuild Table 3 from archived CPU and GPU measurements",
        "supplement": "Plot miss counts (Figure S1) and convergence (Figure S2)",
        "timing": "Benchmark generation and joint search on one CPU thread",
        "timing-smoke": "Measure a single batch and request per method",
    }.items():
        commands.add_parser(name, help=description, description=description)
    data = commands.add_parser(
        "fetch-data", help="Download or import the SHA-256 verified mixer database"
    )
    data.add_argument("--source", type=Path, help="Path to an existing mixer_database_0-99999.txt")
    predict = commands.add_parser("predict", help="Predict power at nominal and perturbed speeds")
    predict.add_argument(
        "--design",
        type=float,
        nargs=7,
        required=True,
        metavar=("T/D", "H/T", "T/C", "D/W", "E/W", "theta_rad", "Re"),
    )
    generate = commands.add_parser("generate", help="Generate candidates at a target power")
    generate.add_argument("--target", type=float, required=True, help="Shaft power in watts")
    generate.add_argument("--count", type=int, default=32)
    generate.add_argument("--seed", type=int, default=103)
    generate.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    for cmd in (predict, generate):
        cmd.add_argument("--fold", choices=FOLDS, default="primary")
    return app


def execute(args, dest):
    cmd = args.command
    if cmd == "paper":
        from experiments.paper import build

        build(dest)
    elif cmd in {"predict", "generate"}:
        from .inference import generate, predict

        if cmd == "predict":
            table = predict(args.design, fold=args.fold)
        else:
            table = generate(
                args.target, count=args.count, seed=args.seed, device=args.device, fold=args.fold
            )
        table.to_csv(dest / "predictions.csv", index=False)
        print(table.head(5).to_string(index=False))
        if cmd == "generate":
            print(f"Three-speed surrogate hits: {table.robust_surrogate.sum()}/{len(table)}")
    elif cmd in {"tables", "models", "timing", "timing-smoke", "cfd"}:
        from experiments.analysis import metrics

        if cmd == "cfd":
            table = metrics.validate_flow(dest)
            print(metrics.power_summary(table))
        else:
            getattr(metrics, cmd.replace("-", "_"))(dest)
    elif cmd == "split":
        import pandas as pd

        from experiments.splits import build

        build(dest / "splits", RAW)
        for name in ("assignments", "exclusions", "audit", "coverage"):
            f = name + ".csv"
            pd.testing.assert_frame_equal(
                pd.read_csv(dest / "splits" / f),
                pd.read_csv(SPLITS / f),
                check_exact=False,
                rtol=1e-12,
                atol=1e-12,
            )
        print("Verified assignments, exclusions, distances and coverage.")
    elif cmd == "theory":
        from experiments.analysis.theory import verify

        verify(dest)
    elif cmd == "train":
        from experiments.pipeline import train

        train(dest)
    elif cmd == "analyze":
        from experiments.pipeline import analyze

        analyze(dest, MODELS, ABLATION)
    elif cmd == "cad":
        from experiments.validation.cad import build

        build(dest)
    elif cmd == "fig2":
        from experiments.figures.mechanisms import render

        render(RESULTS / "mechanisms", dest)
    elif cmd == "fig3":
        from experiments.controlled.study import plot

        plot(dest)
    elif cmd == "controlled":
        from experiments.controlled.study import run

        run(dest)
    elif cmd == "timing-records":
        from experiments.analysis.runtime import run

        run(RESULTS / "timing", dest)
        print((dest / "T3_timing.csv").read_text(encoding="utf8"))
    elif cmd == "fig4":
        from experiments.analysis.metrics import power_summary, validate_flow
        from experiments.paper import figure_four

        print(power_summary(validate_flow(dest)))
        figure_four(dest)
    elif cmd == "supplement":
        from experiments.figures.supplement import render

        render(dest)


def main(argv=None):
    app = parser()
    args = app.parse_args(argv)
    cmd = args.command
    if not __debug__:
        app.error("Run Python without -O so that scientific consistency checks are enabled.")
    try:
        if cmd == "fetch-data":
            return fetch(args.source)
        if cmd == "verify":
            from .integrity import verify

            return verify()
        if cmd in {
            "models",
            "tables",
            "split",
            "train",
            "analyze",
            "theory",
            "timing",
            "timing-smoke",
        }:
            check_data()
        if cmd.startswith("timing") or cmd in {"fig3", "fig4", "paper"}:
            for name in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "BLIS"):
                os.environ[name + "_NUM_THREADS"] = "1"
        os.environ.setdefault("MPLBACKEND", "Agg")
        dest = ROOT / "runs" / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + cmd)
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "command.json").write_text(
            json.dumps({"arguments": vars(args), "python": sys.version}, indent=2), encoding="utf8"
        )
        print("Output directory", dest, flush=True)
        execute(args, dest)
    except (ValueError, FileNotFoundError, PermissionError, ConnectionError) as err:
        app.error(str(err))
