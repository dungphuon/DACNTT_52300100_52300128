"""Metric helpers and safe output helpers."""
from pathlib import Path
import numpy as np
import pandas as pd

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))

def nasa_score(y_true, y_pred):
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1).sum())

def evaluate(y_true, y_pred):
    d = np.asarray(y_pred) - np.asarray(y_true)
    return {"RMSE": rmse(y_true, y_pred), "MAE": float(np.mean(np.abs(d))),
            "Score": nasa_score(y_true, y_pred), "Bias": float(d.mean())}

def save_metrics(df, path, index=True):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index); return path
