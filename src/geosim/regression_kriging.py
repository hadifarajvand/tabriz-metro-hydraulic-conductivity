from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd

from .kriging import ordinary_kriging, ordinary_kriging_grid, make_grid
from .variogram import fit_variogram_models, VariogramResult


@dataclass
class RegressionTrend:
    intercept: float
    slope: float

    def predict(self, elevation: np.ndarray) -> np.ndarray:
        elevation = np.asarray(elevation, dtype=float)
        return self.intercept + self.slope * elevation


def fit_trend(elevation: np.ndarray, log_k: np.ndarray) -> RegressionTrend:
    x = np.asarray(elevation, dtype=float)
    y = np.asarray(log_k, dtype=float)
    a = np.column_stack([np.ones_like(x), x])
    coeffs, _, _, _ = np.linalg.lstsq(a, y, rcond=None)
    return RegressionTrend(float(coeffs[0]), float(coeffs[1]))


def fit_planar_elevation_surface(coords: np.ndarray, elevation: np.ndarray):
    x = np.asarray(coords[:, 0], dtype=float)
    y = np.asarray(coords[:, 1], dtype=float)
    z = np.asarray(elevation, dtype=float)
    a = np.column_stack([np.ones_like(x), x, y])
    coeffs, _, _, _ = np.linalg.lstsq(a, z, rcond=None)

    def predict(grid_xy: np.ndarray) -> np.ndarray:
        gx = np.asarray(grid_xy[:, 0], dtype=float)
        gy = np.asarray(grid_xy[:, 1], dtype=float)
        return coeffs[0] + coeffs[1] * gx + coeffs[2] * gy

    return predict


def regression_kriging_grid(
    coords: np.ndarray,
    elevation: np.ndarray,
    log_k: np.ndarray,
    n_lags: int = 6,
    grid_n: int = 100,
) -> Tuple[pd.DataFrame, VariogramResult, RegressionTrend, np.ndarray]:
    trend = fit_trend(elevation, log_k)
    trend_at_points = trend.predict(elevation)
    residuals = log_k - trend_at_points
    comparison, results, selected = fit_variogram_models(coords, residuals, n_lags=n_lags)
    grid_x, grid_y = make_grid(coords, n=grid_n)
    grid_rows = []
    elevation_surface = fit_planar_elevation_surface(coords, elevation)
    grid_coords = np.array([[x, y] for y in grid_y for x in grid_x], dtype=float)
    grid_elev = elevation_surface(grid_coords)
    for point, elev in zip(grid_coords, grid_elev):
        trend_pred = float(trend.predict(np.array([elev]))[0])
        resid_pred, resid_var = ordinary_kriging(coords, residuals, point, selected)
        final_pred = trend_pred + resid_pred
        grid_rows.append(
            {
                "easting": float(point[0]),
                "northing": float(point[1]),
                "elevation_m": float(elev),
                "trend_log_k": trend_pred,
                "residual_log_k": float(resid_pred),
                "final_log_k": float(final_pred),
                "final_k_cm_s": float(10 ** final_pred),
                "kriging_variance": float(resid_var),
                "kriging_std": float(np.sqrt(max(resid_var, 0.0))),
            }
        )
    return pd.DataFrame(grid_rows), selected, trend, comparison


def regression_kriging_loocv(
    coords: np.ndarray,
    elevation: np.ndarray,
    log_k: np.ndarray,
    n_lags: int = 6,
) -> pd.DataFrame:
    rows = []
    n = len(log_k)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        train_coords = coords[mask]
        train_elev = elevation[mask]
        train_log_k = log_k[mask]
        trend = fit_trend(train_elev, train_log_k)
        train_residual = train_log_k - trend.predict(train_elev)
        _, results, selected = fit_variogram_models(train_coords, train_residual, n_lags=n_lags)
        target = coords[i]
        trend_pred = float(trend.predict(np.array([elevation[i]]))[0])
        resid_pred, resid_var = ordinary_kriging(train_coords, train_residual, target, selected)
        final_pred = trend_pred + resid_pred
        rows.append(
            {
                "index": i,
                "method": "regression_kriging",
                "actual_log_k": float(log_k[i]),
                "pred_log_k": float(final_pred),
                "trend_log_k": trend_pred,
                "residual_log_k": float(resid_pred),
                "kriging_variance": float(resid_var),
            }
        )
    return pd.DataFrame(rows)
