"""Canonical paths for data, models, and outputs."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data"
PRODUCTS_DIR = DATA_DIR / "products"
TRAJECTORIES_DIR = DATA_DIR / "trajectories"
MODELS_DIR = DATA_DIR / "models"
METRICS_DIR = DATA_DIR / "metrics"

ALL_DIRS = [PRODUCTS_DIR, TRAJECTORIES_DIR, MODELS_DIR, METRICS_DIR]


def ensure_dirs() -> None:
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
