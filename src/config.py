"""Shared paths and experiment defaults for DACNTT."""
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
SEEDS = list(range(10))
RUL_CAP = 125
WINDOW_SIZE = 30
SMOOTH = 5
EPOCHS = 30
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
for _p in (PROCESSED_DATA_DIR, METRICS_DIR, FIGURES_DIR, CHECKPOINTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)
