"""Repository resources and study constants."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/mixer_database_0-99999.txt"
SPLITS = ROOT / "data/splits"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
ABLATION = RESULTS / "ablation"
BASELINES = RESULTS / "baselines"
CAD = ROOT / "validation/cad"
FLUENT = ROOT / "validation/fluent"
CONTROLLED = ROOT / "validation/controlled"
FOLDS = ["primary", *(f"angle_fold_{i}" for i in range(1, 6))]
SEEDS = [103, 227, 397, 761, 1009, 1301, 1601, 1901, 2203, 2503]


def get(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def checkpoint(fold):
    if fold not in FOLDS:
        raise ValueError(f"Unknown fold {fold!r}. Choose from {', '.join(FOLDS)}.")
    return MODELS / fold
