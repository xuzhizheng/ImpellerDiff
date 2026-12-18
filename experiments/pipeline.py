"""Fit all six folds in a separate directory and evaluate the resulting samples."""

from .ablation import seeds, summarize
from .ablation.train import main as fit_diffusion
from .analysis import geometry, mechanisms, speed
from .baselines import report, secondary
from .baselines.train import main as fit_baselines
from .figures.mechanisms import render


def analyze(dest, models, ablation):
    dest.mkdir(exist_ok=True, parents=True)
    geometry.analyze(dest)
    mechanisms.analyze(dest, models, ablation)
    speed.analyze(dest, models, ablation)
    render(dest, dest)


def train(dest):
    models = dest / "models"
    ablation = dest / "results/ablation"
    baselines = dest / "results/baselines"
    fit_diffusion(ablation, models)
    summarize.summarize(ablation, models)
    seeds.summarize(ablation)
    fit_baselines(baselines, models, ablation)
    report.summarize(baselines, ablation)
    secondary.main(baselines, ablation)
    analyze(dest / "results/mechanisms", models, ablation)
