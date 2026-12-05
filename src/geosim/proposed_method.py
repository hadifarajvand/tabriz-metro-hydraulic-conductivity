from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from .evaluation import regression_metrics
from .kriging import ordinary_kriging
from .regression_kriging import fit_trend
from .variogram import fit_variogram_models


@dataclass
class MethodFoldResult:
    method: str
    fold_index: int
    actual_log_k: float
    pred_log_k: float
    pred_k_cm_s: float
    residual_log_k: float
    uncertainty_proxy: float
    selected_variogram_model: str
    weights_json: str


def ce_metric(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ss_res = float(np.sum((actual - predicted) ** 2))
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def metric_bundle(actual_log: np.ndarray, pred_log: np.ndarray, pred_k: np.ndarray | None = None) -> Dict[str, float]:
    actual_log = np.asarray(actual_log, dtype=float)
    pred_log = np.asarray(pred_log, dtype=float)
    actual_k = np.power(10.0, actual_log)
    if pred_k is None:
        pred_k = np.power(10.0, pred_log)
    pred_k = np.asarray(pred_k, dtype=float)
    log_metrics = regression_metrics(actual_log, pred_log)
    k_metrics = regression_metrics(actual_k, pred_k)
    return {
        "RMSE_log": float(log_metrics["rmse"]),
        "MAE_log": float(log_metrics["mae"]),
        "ME_log": float(log_metrics["me"]),
        "R2_log": float(log_metrics["r2"]),
        "CE_log": float(log_metrics["r2"]),
        "RMSE_k_cm_s": float(k_metrics["rmse"]),
        "MAE_k_cm_s": float(k_metrics["mae"]),
        "ME_k_cm_s": float(k_metrics["me"]),
        "CE_k_cm_s": float(k_metrics["r2"]),
    }


def _ensure_positive(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.where(x > eps, x, eps)


def spatial_transform(coords: np.ndarray, angle_deg: float = 35.0, scaling: float = 0.55) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    theta = math.radians(angle_deg)
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=float)
    out = coords @ rot.T
    out[:, 1] *= scaling
    return out


def distance_features(train_coords: np.ndarray, target_coord: np.ndarray, k_neighbors: int = 3) -> Tuple[float, float]:
    train_coords = np.asarray(train_coords, dtype=float)
    target_coord = np.asarray(target_coord, dtype=float)
    d = np.sqrt(((train_coords - target_coord) ** 2).sum(axis=1))
    d_sorted = np.sort(d)
    nearest = float(d_sorted[0]) if len(d_sorted) else 0.0
    k = min(k_neighbors, len(d_sorted))
    mean_k = float(np.mean(d_sorted[:k])) if k else 0.0
    return nearest, mean_k


@dataclass
class PriorModels:
    coords: np.ndarray
    elevation: np.ndarray
    log_k: np.ndarray
    selected_variogram_model: object
    trend: object

    def predict_ok(self, point: np.ndarray) -> Tuple[float, float]:
        pred, var = ordinary_kriging(self.coords, self.log_k, point, self.selected_variogram_model)
        return float(pred), float(np.sqrt(max(var, 0.0)))

    def predict_rk(self, point: np.ndarray, elevation: float) -> Tuple[float, float]:
        residuals = self.log_k - self.trend.predict(self.elevation)
        pred_res, var = ordinary_kriging(self.coords, residuals, point, self.selected_variogram_model)
        trend_pred = float(self.trend.predict(np.array([float(elevation)]))[0])
        return float(trend_pred + pred_res), float(np.sqrt(max(var, 0.0)))


def fit_prior_models(train_df: pd.DataFrame, n_lags: int = 6) -> PriorModels:
    coords = train_df[["easting", "northing"]].to_numpy(dtype=float)
    elevation = train_df["elevation_m"].to_numpy(dtype=float)
    log_k = train_df["log_k"].to_numpy(dtype=float)
    _, _, selected = fit_variogram_models(coords, log_k, n_lags=n_lags, models=["spherical"])
    trend = fit_trend(elevation, log_k)
    return PriorModels(coords=coords, elevation=elevation, log_k=log_k, selected_variogram_model=selected, trend=trend)


def build_feature_row(train_df: pd.DataFrame, point: pd.Series, n_lags: int = 6) -> Dict[str, float]:
    prior = fit_prior_models(train_df, n_lags=n_lags)
    test_coord = np.array([float(point["easting"]), float(point["northing"])], dtype=float)
    ok_pred, ok_std = prior.predict_ok(test_coord)
    rk_pred, rk_std = prior.predict_rk(test_coord, float(point["elevation_m"]))
    nn, mean_k = distance_features(prior.coords, test_coord, k_neighbors=3)
    aniso = spatial_transform(np.vstack([test_coord]), angle_deg=35.0, scaling=0.55)[0]
    return {
        "ok_pred": ok_pred,
        "ok_std": ok_std,
        "rk_pred": rk_pred,
        "rk_std": rk_std,
        "easting": float(point["easting"]),
        "northing": float(point["northing"]),
        "elevation_m": float(point["elevation_m"]),
        "distance_to_nearest_training_borehole": nn,
        "mean_distance_to_k_nearest_training_boreholes": mean_k,
        "anisotropic_x": float(aniso[0]),
        "anisotropic_y": float(aniso[1]),
    }


def build_training_feature_frame(train_df: pd.DataFrame, n_lags: int = 6) -> pd.DataFrame:
    rows = []
    for idx in range(len(train_df)):
        subtrain = train_df.drop(train_df.index[idx]).reset_index(drop=True)
        row = build_feature_row(subtrain, train_df.iloc[idx], n_lags=n_lags)
        row["index"] = int(idx)
        rows.append(row)
    feat = pd.DataFrame(rows).sort_values("index").reset_index(drop=True)
    return feat.drop(columns=["index"])


def build_test_feature_row(train_df: pd.DataFrame, test_row: pd.Series, n_lags: int = 6) -> Dict[str, float]:
    return build_feature_row(train_df.reset_index(drop=True), test_row, n_lags=n_lags)


def fit_ml_model(method: str, X: np.ndarray, y: np.ndarray, random_state: int = 42):
    from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if method == "gbr":
        model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_depth=3,
            max_iter=180,
            min_samples_leaf=2,
            l2_regularization=0.1,
            random_state=random_state,
        )
        return Pipeline([("model", model)])
    if method == "rf":
        model = RandomForestRegressor(
            n_estimators=120,
            max_depth=4,
            min_samples_leaf=2,
            random_state=random_state,
            bootstrap=True,
        )
        return Pipeline([("model", model)])
    if method == "gpr":
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(X.shape[1]),
            length_scale_bounds=(1e-2, 1e3),
            nu=1.5,
        ) + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-6, 1e1))
        model = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=0,
            alpha=1e-8,
            random_state=random_state,
        )
        return Pipeline([("scaler", StandardScaler()), ("model", model)])
    raise ValueError(method)


def oof_predictions_ml(method: str, X: np.ndarray, y: np.ndarray, random_state: int = 42) -> np.ndarray:
    from sklearn.model_selection import LeaveOneOut

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    preds = np.zeros(len(y), dtype=float)
    loo = LeaveOneOut()
    for train_idx, test_idx in loo.split(X):
        model = fit_ml_model(method, X[train_idx], y[train_idx], random_state=random_state)
        model.fit(X[train_idx], y[train_idx])
        preds[test_idx[0]] = float(model.predict(X[test_idx])[0])
    return preds


def fit_residual_variogram(coords: np.ndarray, residuals: np.ndarray, n_lags: int = 6):
    _, _, selected = fit_variogram_models(coords, residuals, n_lags=n_lags, models=["spherical"])
    return selected


def predict_residual(coords_train: np.ndarray, residuals: np.ndarray, target: np.ndarray, variogram_model) -> Tuple[float, float]:
    pred, var = ordinary_kriging(coords_train, residuals, target, variogram_model)
    return float(pred), float(np.sqrt(max(var, 0.0)))


def outer_fold_predict(
    train_df: pd.DataFrame,
    test_row: pd.Series,
    method: str,
    random_state: int = 42,
    n_lags: int = 6,
) -> Dict[str, object]:
    coords = train_df[["easting", "northing"]].to_numpy(dtype=float)
    y = train_df["log_k"].to_numpy(dtype=float)
    feature_train = build_training_feature_frame(train_df, n_lags=n_lags)
    X_train = feature_train.to_numpy(dtype=float)
    ml_oof = oof_predictions_ml(method, X_train, y, random_state=random_state)
    ml_model = fit_ml_model(method, X_train, y, random_state=random_state)
    ml_model.fit(X_train, y)
    residuals = y - ml_oof
    res_vario = fit_residual_variogram(coords, residuals, n_lags=n_lags)
    test_features = build_test_feature_row(train_df, test_row, n_lags=n_lags)
    X_test = np.asarray([list(test_features.values())], dtype=float)
    ml_pred = float(ml_model.predict(X_test)[0])
    resid_pred, resid_std = predict_residual(coords, residuals, test_row[["easting", "northing"]].to_numpy(dtype=float), res_vario)
    final_pred = ml_pred + resid_pred
    return {
        "ml_pred_log_k": ml_pred,
        "residual_pred_log_k": resid_pred,
        "final_pred_log_k": final_pred,
        "residual_std_proxy": resid_std,
        "selected_variogram_model": res_vario.model,
        "ml_oof_rmse": float(np.sqrt(np.mean((y - ml_oof) ** 2))),
        "feature_train": feature_train,
        "ml_oof": ml_oof,
        "ml_model": ml_model,
        "residuals": residuals,
        "residual_variogram": res_vario,
        "test_features": test_features,
    }


def candidate_strict_loocv(real_df: pd.DataFrame, method: str, random_state: int = 42, n_lags: int = 6) -> pd.DataFrame:
    rows = []
    for i in range(len(real_df)):
        train_df = real_df.drop(real_df.index[i]).reset_index(drop=True)
        test_row = real_df.iloc[i]
        out = outer_fold_predict(train_df, test_row, method=method, random_state=random_state, n_lags=n_lags)
        rows.append(
            {
                "index": i,
                "method": method,
                "validation_protocol": "strict_nested_LOOCV",
                "actual_log_k": float(test_row["log_k"]),
                "pred_log_k": float(out["final_pred_log_k"]),
                "pred_k_cm_s": float(np.power(10.0, out["final_pred_log_k"])),
                "residual_log_k": float(test_row["log_k"] - out["final_pred_log_k"]),
                "uncertainty_proxy": float(out["residual_std_proxy"]),
                "selected_variogram_model": str(out["selected_variogram_model"]),
                "random_state": int(random_state),
                "ml_oof_rmse": float(out["ml_oof_rmse"]),
            }
        )
    df = pd.DataFrame(rows)
    metrics = metric_bundle(df["actual_log_k"].to_numpy(dtype=float), df["pred_log_k"].to_numpy(dtype=float), df["pred_k_cm_s"].to_numpy(dtype=float))
    for k, v in metrics.items():
        df[k] = v
    return df


def stacked_ensemble_strict_loocv(real_df: pd.DataFrame, component_frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    # Fixed nonnegative weights fitted from the inverse of the outer-fold ML OOF RMSE.
    methods = ["gbr", "rf", "gpr"]
    weights = {}
    for m in methods:
        rmse = float(component_frames[m]["ml_oof_rmse"].mean())
        weights[m] = 1.0 / max(rmse, 1e-12)
    norm = sum(weights.values())
    weights = {k: v / norm for k, v in weights.items()}
    final_pred = (
        weights["gbr"] * component_frames["gbr"]["pred_log_k"].to_numpy(dtype=float)
        + weights["rf"] * component_frames["rf"]["pred_log_k"].to_numpy(dtype=float)
        + weights["gpr"] * component_frames["gpr"]["pred_log_k"].to_numpy(dtype=float)
    )
    out = pd.DataFrame(
        {
            "index": np.arange(len(real_df)),
            "method": "stacked_spatial_ensemble",
            "validation_protocol": "strict_nested_LOOCV",
            "actual_log_k": real_df["log_k"].to_numpy(dtype=float),
            "pred_log_k": final_pred,
            "pred_k_cm_s": np.power(10.0, final_pred),
            "residual_log_k": real_df["log_k"].to_numpy(dtype=float) - final_pred,
            "uncertainty_proxy": np.mean(
                np.vstack([component_frames[m]["uncertainty_proxy"].to_numpy(dtype=float) for m in methods]),
                axis=0,
            ),
            "selected_variogram_model": "ensemble",
            "random_state": -1,
            "ml_oof_rmse": np.mean([float(component_frames[m]["ml_oof_rmse"].mean()) for m in methods]),
        }
    )
    metrics = metric_bundle(out["actual_log_k"].to_numpy(dtype=float), out["pred_log_k"].to_numpy(dtype=float), out["pred_k_cm_s"].to_numpy(dtype=float))
    for k, v in metrics.items():
        out[k] = v
    out["ensemble_weights_json"] = str(weights)
    return out


def compare_to_paper(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["paper_kriging_RMSE"] = 0.00022
    out["paper_kriging_CE"] = 0.52
    out["paper_cokriging_RMSE"] = 0.00013
    out["paper_cokriging_CE"] = 0.96
    out["beats_paper_kriging_RMSE"] = out["RMSE_k_cm_s"] < out["paper_kriging_RMSE"]
    out["beats_paper_kriging_CE"] = out["CE_k_cm_s"] > out["paper_kriging_CE"]
    out["beats_paper_cokriging_RMSE"] = out["RMSE_k_cm_s"] < out["paper_cokriging_RMSE"]
    out["beats_paper_cokriging_CE"] = out["CE_k_cm_s"] > out["paper_cokriging_CE"]
    return out
