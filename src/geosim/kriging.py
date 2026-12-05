from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from .variogram import VariogramResult, _model_func


def _semivariogram_matrix(coords: np.ndarray, model: VariogramResult) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    gamma = _model_func(model.model)(dist, model.nugget, model.sill, model.range)
    np.fill_diagonal(gamma, 0.0)
    gamma = gamma + np.eye(len(coords)) * 1e-10
    return gamma


def ordinary_kriging(
    coords: np.ndarray,
    values: np.ndarray,
    target: np.ndarray,
    model: VariogramResult,
) -> Tuple[float, float]:
    coords = np.asarray(coords, dtype=float)
    values = np.asarray(values, dtype=float)
    target = np.asarray(target, dtype=float)
    gamma = _semivariogram_matrix(coords, model)
    diff = coords - target
    dist = np.sqrt((diff ** 2).sum(axis=1))
    gamma_t = _model_func(model.model)(dist, model.nugget, model.sill, model.range)
    n = len(values)
    a = np.zeros((n + 1, n + 1), dtype=float)
    a[:n, :n] = gamma
    a[:n, n] = 1.0
    a[n, :n] = 1.0
    regularization = max(1e-8, 0.01 * max(model.sill - model.nugget, 1e-12))
    a[:n, :n] += np.eye(n) * regularization
    b = np.zeros(n + 1, dtype=float)
    b[:n] = gamma_t
    b[n] = 1.0
    try:
        sol = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(a, b, rcond=None)[0]
    weights = sol[:n]
    mu = sol[n]
    pred = float(weights @ values)
    variance = float(weights @ gamma_t + mu)
    return pred, max(variance, 0.0)


def ordinary_kriging_grid(
    coords: np.ndarray,
    values: np.ndarray,
    model: VariogramResult,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for y in grid_y:
        for x in grid_x:
            pred, var = ordinary_kriging(coords, values, np.array([x, y]), model)
            rows.append(
                {
                    "easting": float(x),
                    "northing": float(y),
                    "pred_log_k": float(pred),
                    "pred_k_cm_s": float(10 ** pred),
                    "kriging_variance": float(var),
                    "kriging_std": float(np.sqrt(var)),
                }
            )
    return pd.DataFrame(rows)


def make_grid(coords: np.ndarray, n: int = 100, pad_fraction: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    x = coords[:, 0]
    y = coords[:, 1]
    x_pad = (x.max() - x.min()) * pad_fraction
    y_pad = (y.max() - y.min()) * pad_fraction
    grid_x = np.linspace(x.min() - x_pad, x.max() + x_pad, n)
    grid_y = np.linspace(y.min() - y_pad, y.max() + y_pad, n)
    return grid_x, grid_y
