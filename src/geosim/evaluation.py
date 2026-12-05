from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    residual = predicted - actual
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "me": float(np.mean(residual)),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
    }


def metrics_table(prediction_frames: dict) -> pd.DataFrame:
    rows = []
    for method, frame in prediction_frames.items():
        metrics = regression_metrics(frame["actual_log_k"], frame["pred_log_k"])
        rows.append({"method": method, **metrics})
    return pd.DataFrame(rows)
