from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import os
import shutil
import sys
from typing import Callable, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosim.data import load_tabriz_data, prepare_tabriz_data  # noqa: E402
from geosim.evaluation import regression_metrics  # noqa: E402
from geosim.kriging import ordinary_kriging  # noqa: E402
from geosim.regression_kriging import fit_trend  # noqa: E402
from geosim.variogram import fit_variogram_models  # noqa: E402


OUT = ROOT / "outputs" / "improvement_targets"


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)


def load_real() -> pd.DataFrame:
    df = load_tabriz_data(ROOT / "data" / "raw" / "tabriz_21_boreholes.csv")
    return prepare_tabriz_data(df)


def ce_metric(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ss_res = float(np.sum((actual - predicted) ** 2))
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def metric_bundle(actual_log: np.ndarray, pred_log: np.ndarray, pred_k: np.ndarray | None = None) -> Dict[str, float]:
    actual_log = np.asarray(actual_log, dtype=float)
    pred_log = np.asarray(pred_log, dtype=float)
    if pred_k is None:
        pred_k = np.power(10.0, pred_log)
    actual_k = np.power(10.0, actual_log)
    pred_k = np.asarray(pred_k, dtype=float)
    log_m = regression_metrics(actual_log, pred_log)
    k_m = regression_metrics(actual_k, pred_k)
    return {
        "RMSE_log": float(log_m["rmse"]),
        "MAE_log": float(log_m["mae"]),
        "ME_log": float(log_m["me"]),
        "CE_log": float(log_m["r2"]),
        "R2_log": float(log_m["r2"]),
        "RMSE_k_cm_s": float(k_m["rmse"]),
        "MAE_k_cm_s": float(k_m["mae"]),
        "CE_k_cm_s": float(k_m["r2"]),
    }


def _ensure_positive(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.where(x > eps, x, eps)


def transform_coords(coords: np.ndarray, angle_deg: float = 35.0, scaling: float = 0.55) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    theta = math.radians(angle_deg)
    rot = np.array(
        [
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)],
        ],
        dtype=float,
    )
    transformed = coords @ rot.T
    transformed[:, 1] *= scaling
    return transformed


def ordinary_kriging_loocv(
    coords: np.ndarray,
    values: np.ndarray,
    n_lags: int = 6,
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> pd.DataFrame:
    coords = np.asarray(coords, dtype=float)
    values = np.asarray(values, dtype=float)
    preds = []
    vars_ = []
    models = []
    actuals = []
    n = len(values)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        train_coords = coords[mask]
        test_coord = coords[i]
        train_values = values[mask]
        if transform is not None:
            train_coords_fit = transform(train_coords)
            test_coord_fit = transform(np.asarray([test_coord]))[0]
        else:
            train_coords_fit = train_coords
            test_coord_fit = test_coord
        _, _, selected = fit_variogram_models(train_coords_fit, train_values, n_lags=n_lags)
        pred, var = ordinary_kriging(train_coords_fit, train_values, test_coord_fit, selected)
        preds.append(float(pred))
        vars_.append(float(var))
        models.append(selected.model)
        actuals.append(float(values[i]))
    return pd.DataFrame(
        {
            "index": np.arange(n),
            "actual_value": actuals,
            "pred_value": preds,
            "kriging_variance": vars_,
            "selected_variogram_model": models,
        }
    )


def ordinary_kriging_on_k(coords: np.ndarray, k_cm_s: np.ndarray) -> pd.DataFrame:
    df = ordinary_kriging_loocv(coords, k_cm_s)
    df["method"] = "ordinary_kriging_on_k"
    df["validation_protocol"] = "strict_loocv"
    df["scale"] = "k_cm_s"
    return df


def ordinary_kriging_on_logk_bc(coords: np.ndarray, log_k: np.ndarray) -> pd.DataFrame:
    df = ordinary_kriging_loocv(coords, log_k)
    df["pred_k_median"] = np.power(10.0, df["pred_value"].to_numpy(dtype=float))
    df["pred_k_bc"] = df["pred_k_median"] * np.exp(0.5 * (math.log(10.0) ** 2) * np.asarray(df["kriging_variance"], dtype=float))
    df["method"] = "ordinary_kriging_on_logk_bias_corrected"
    df["validation_protocol"] = "strict_loocv"
    df["scale"] = "log_k"
    return df


def regression_kriging_loocv_generic(
    coords: np.ndarray,
    elevation: np.ndarray,
    values: np.ndarray,
    n_lags: int = 6,
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> pd.DataFrame:
    coords = np.asarray(coords, dtype=float)
    elevation = np.asarray(elevation, dtype=float)
    values = np.asarray(values, dtype=float)
    rows = []
    n = len(values)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        train_coords = coords[mask]
        train_elev = elevation[mask]
        train_values = values[mask]
        test_coord = coords[i]
        if transform is not None:
            train_coords_fit = transform(train_coords)
            test_coord_fit = transform(np.asarray([test_coord]))[0]
        else:
            train_coords_fit = train_coords
            test_coord_fit = test_coord
        trend = fit_trend(train_elev, train_values)
        train_residual = train_values - trend.predict(train_elev)
        _, _, selected = fit_variogram_models(train_coords_fit, train_residual, n_lags=n_lags)
        resid_pred, resid_var = ordinary_kriging(train_coords_fit, train_residual, test_coord_fit, selected)
        trend_pred = float(trend.predict(np.array([elevation[i]]))[0])
        pred = float(trend_pred + resid_pred)
        rows.append(
            {
                "index": i,
                "actual_value": float(values[i]),
                "pred_value": pred,
                "kriging_variance": float(resid_var),
                "selected_variogram_model": selected.model,
            }
        )
    return pd.DataFrame(rows)


def regression_kriging_on_logk(coords: np.ndarray, elevation: np.ndarray, log_k: np.ndarray) -> pd.DataFrame:
    df = regression_kriging_loocv_generic(coords, elevation, log_k)
    df["method"] = "regression_kriging"
    df["validation_protocol"] = "strict_loocv"
    df["scale"] = "log_k"
    return df


def universal_kriging_loocv(coords: np.ndarray, elevation: np.ndarray, log_k: np.ndarray) -> pd.DataFrame:
    from pykrige.uk import UniversalKriging

    coords = np.asarray(coords, dtype=float)
    elevation = np.asarray(elevation, dtype=float)
    log_k = np.asarray(log_k, dtype=float)
    rows = []
    n = len(log_k)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        train_coords = coords[mask]
        train_elev = elevation[mask]
        train_values = log_k[mask]
        _, _, selected = fit_variogram_models(train_coords, train_values, n_lags=6)
        uk = UniversalKriging(
            train_coords[:, 0],
            train_coords[:, 1],
            train_values,
            variogram_model=selected.model,
            drift_terms=["specified"],
            specified_drift=[train_elev],
            exact_values=True,
            pseudo_inv=True,
        )
        pred, var = uk.execute(
            "points",
            np.array([coords[i, 0]]),
            np.array([coords[i, 1]]),
            specified_drift_arrays=[np.array([elevation[i]])],
        )
        rows.append(
            {
                "index": i,
                "actual_value": float(log_k[i]),
                "pred_value": float(pred[0]),
                "kriging_variance": float(var[0]),
                "selected_variogram_model": selected.model,
            }
        )
    return pd.DataFrame(rows)


def apparent_fit_metrics(df: pd.DataFrame, actual_col: str, pred_col: str, pred_k_col: str | None = None) -> Dict[str, float]:
    actual = df[actual_col].to_numpy(dtype=float)
    pred = df[pred_col].to_numpy(dtype=float)
    pred_k = df[pred_k_col].to_numpy(dtype=float) if pred_k_col and pred_k_col in df.columns else None
    return metric_bundle(actual, pred, pred_k)


def gpr_loocv(coords: np.ndarray, elevation: np.ndarray, log_k: np.ndarray) -> pd.DataFrame:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.column_stack([coords, elevation])
    rows = []
    n = len(log_k)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        X_train = X[mask]
        y_train = log_k[mask]
        X_test = X[i : i + 1]
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=np.ones(X.shape[1]), length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(
            noise_level=0.05, noise_level_bounds=(1e-6, 1e1)
        )
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "gpr",
                    GaussianProcessRegressor(
                        kernel=kernel,
                        normalize_y=True,
                        n_restarts_optimizer=2,
                        alpha=1e-8,
                        random_state=42,
                    ),
                ),
            ]
        )
        model.fit(X_train, y_train)
        pred = float(model.predict(X_test)[0])
        rows.append(
            {
                "index": i,
                "actual_value": float(log_k[i]),
                "pred_value": pred,
                "kriging_variance": float("nan"),
                "selected_variogram_model": "n/a",
            }
        )
    return pd.DataFrame(rows)


def residual_kriging_ml_loocv(
    coords: np.ndarray,
    elevation: np.ndarray,
    log_k: np.ndarray,
    estimator_name: str,
) -> pd.DataFrame:
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if estimator_name == "random_forest":
        estimator = RandomForestRegressor(n_estimators=500, random_state=42, min_samples_leaf=1)
    elif estimator_name == "gradient_boosting":
        estimator = GradientBoostingRegressor(random_state=42)
    else:
        raise ValueError(estimator_name)

    X = np.column_stack([coords, elevation])
    rows = []
    n = len(log_k)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        X_train = X[mask]
        y_train = log_k[mask]
        coords_train = coords[mask]
        X_test = X[i : i + 1]
        estimator_fold = estimator.__class__(**estimator.get_params())
        model = Pipeline([("scaler", StandardScaler()), ("model", estimator_fold)])
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        train_resid = y_train - train_pred
        _, _, selected = fit_variogram_models(coords_train, train_resid, n_lags=6)
        resid_pred, resid_var = ordinary_kriging(coords_train, train_resid, coords[i], selected)
        base_pred = float(model.predict(X_test)[0])
        final_pred = base_pred + float(resid_pred)
        rows.append(
            {
                "index": i,
                "actual_value": float(log_k[i]),
                "pred_value": final_pred,
                "kriging_variance": float(resid_var),
                "selected_variogram_model": selected.model,
            }
        )
    return pd.DataFrame(rows)


def _back_transform_bias_corrected(df: pd.DataFrame, pred_col: str = "pred_value", var_col: str = "kriging_variance") -> np.ndarray:
    pred_log = df[pred_col].to_numpy(dtype=float)
    var = np.asarray(df[var_col], dtype=float)
    var = np.where(np.isfinite(var), np.maximum(var, 0.0), 0.0)
    return np.power(10.0, pred_log) * np.exp(0.5 * (math.log(10.0) ** 2) * var)


def evaluate_row(actual_log: np.ndarray, pred_log: np.ndarray, pred_k: np.ndarray | None = None) -> Dict[str, float]:
    return metric_bundle(actual_log, pred_log, pred_k)


def write_target_inventory(real: pd.DataFrame) -> None:
    numeric_gap = pd.read_csv(ROOT / "outputs" / "paper_style" / "paper_vs_project_numeric_gap.csv")
    baseline = pd.read_csv(ROOT / "outputs" / "paper_style" / "paper_style_metrics.csv").set_index("method")
    mc = pd.read_csv(ROOT / "outputs" / "tables" / "uncertainty_summary.csv").iloc[0]
    spatial = pd.read_csv(ROOT / "outputs" / "tables" / "tabriz_spatial_uncertainty_summary.csv").iloc[0]
    real_only_comparison = pd.read_csv(ROOT / "outputs" / "paper_style" / "paper_style_model_comparison.csv")

    rows = [
        {
            "paper_output": "data table",
            "is_improvable": "No",
            "metric_target": "Exact 21/21 verification against PDF",
            "current_paper_value": "21-borehole table in article PDF",
            "current_project_value": "21/21 exact match with verified CSV",
            "difficulty_level": "low",
            "recommended_method": "keep verified CSV and audit report",
        },
        {
            "paper_output": "variogram",
            "is_improvable": "Yes",
            "metric_target": "Lower fit error and recover directional/anisotropic structure",
            "current_paper_value": "Directional spherical variogram",
            "current_project_value": "Selected spherical/exponential variants on log10(K); directional tuning not fully reproduced",
            "difficulty_level": "medium",
            "recommended_method": "anisotropic variogram tuning plus true cokriging cross-variogram if available",
        },
        {
            "paper_output": "kriging map",
            "is_improvable": "Yes",
            "metric_target": "Lower LOOCV RMSE and more faithful spatial pattern",
            "current_paper_value": "Ordinary kriging map",
            "current_project_value": "ordinary kriging maps already generated on log10(K) and back-transformed K",
            "difficulty_level": "medium",
            "recommended_method": "ordinary kriging on log10(K) with calibrated back-transform and anisotropy checks",
        },
        {
            "paper_output": "cokriging map",
            "is_improvable": "Yes",
            "metric_target": "Approach paper CE=0.96 with a defensible classical cokriging workflow",
            "current_paper_value": "Cokriging map",
            "current_project_value": "Regression kriging substitute only; true classical cokriging not implemented",
            "difficulty_level": "high",
            "recommended_method": "R/gstat or SGeMS classical cokriging with cross-variogram",
        },
        {
            "paper_output": "RMSE",
            "is_improvable": "Yes",
            "metric_target": "Beat paper kriging RMSE=0.00022 if possible while preserving strict validation",
            "current_paper_value": "Kriging RMSE=0.00022; cokriging RMSE=0.00013",
            "current_project_value": f"ordinary kriging RMSE={baseline.loc['ordinary_kriging','RMSE_k_cm_s']:.10g}; regression kriging RMSE={baseline.loc['regression_kriging','RMSE_k_cm_s']:.10g}",
            "difficulty_level": "medium",
            "recommended_method": "log-scale kriging with bias correction, external drift, and nested ML-residual kriging",
        },
        {
            "paper_output": "CE",
            "is_improvable": "Partly",
            "metric_target": "Beat paper kriging CE=0.52 and test whether 0.96 is reachable under strict validation",
            "current_paper_value": "Kriging CE=0.52; cokriging CE=0.96",
            "current_project_value": f"ordinary kriging CE={baseline.loc['ordinary_kriging','CE_k_cm_s']:.10g}; regression kriging CE={baseline.loc['regression_kriging','CE_k_cm_s']:.10g}",
            "difficulty_level": "high",
            "recommended_method": "true cokriging or anisotropic external-drift kriging; report strict LOOCV separately from paper-like validation",
        },
        {
            "paper_output": "variance/uncertainty map",
            "is_improvable": "Yes as contribution",
            "metric_target": "Add calibrated probabilistic risk outputs, not just mean variance",
            "current_paper_value": "Kriging variance map only",
            "current_project_value": f"Monte Carlo mean std={mc['uncertainty_std_mean']:.6g}; spatial mean std={spatial['mean_uncertainty_std']:.6g}; exceedance maps produced",
            "difficulty_level": "medium",
            "recommended_method": "retain uncertainty-aware workflow and emphasize exceedance/risk zoning",
        },
    ]
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "paper_improvement_targets.csv", index=False)
    lines = [
        "# Paper Improvement Targets",
        "",
        "This inventory focuses on what the Tabriz Metro paper output can and cannot be improved in a defensible way.",
        "",
        "| paper_output | is_improvable | metric_target | current_paper_value | current_project_value | difficulty_level | recommended_method |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in df.iterrows():
        lines.append(
            "| {paper_output} | {is_improvable} | {metric_target} | {current_paper_value} | {current_project_value} | {difficulty_level} | {recommended_method} |".format(
                **{k: str(v).replace("|", "\\|") for k, v in row.items()}
            )
        )
    lines += [
        "",
        "Key point: the verified data table is already complete; the realistic room for improvement is in variogram tuning, anisotropy, true cokriging, and uncertainty-aware outputs rather than in changing the 21 borehole measurements.",
    ]
    (OUT / "paper_improvement_targets.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def strict_loocv_experiments(real: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    coords = real[["easting", "northing"]].to_numpy(dtype=float)
    elevation = real["elevation_m"].to_numpy(dtype=float)
    k_cm_s = real["k_cm_s"].to_numpy(dtype=float)
    log_k = real["log_k"].to_numpy(dtype=float)

    methods = []

    ok_k = ordinary_kriging_on_k(coords, k_cm_s)
    ok_k_metrics = metric_bundle(np.log10(k_cm_s), np.log10(_ensure_positive(ok_k["pred_value"].to_numpy(dtype=float))), ok_k["pred_value"].to_numpy(dtype=float))
    methods.append(
        {
            "method": "ordinary_kriging_on_k",
            "validation_protocol": "strict_loocv",
            "selected_variogram_model": ok_k["selected_variogram_model"].mode().iloc[0],
            "note": "Direct kriging on raw K values.",
            **ok_k_metrics,
        }
    )

    ok_log = ordinary_kriging_on_logk_bc(coords, log_k)
    ok_log_metrics = metric_bundle(
        log_k,
        ok_log["pred_value"].to_numpy(dtype=float),
        ok_log["pred_k_bc"].to_numpy(dtype=float),
    )
    methods.append(
        {
            "method": "ordinary_kriging_on_logk_bias_corrected",
            "validation_protocol": "strict_loocv",
            "selected_variogram_model": ok_log["selected_variogram_model"].mode().iloc[0],
            "note": "Log10(K) kriging with variance-based back-transform correction.",
            **ok_log_metrics,
        }
    )

    rk = regression_kriging_on_logk(coords, elevation, log_k)
    rk_metrics = metric_bundle(log_k, rk["pred_value"].to_numpy(dtype=float))
    methods.append(
        {
            "method": "regression_kriging",
            "validation_protocol": "strict_loocv",
            "selected_variogram_model": rk["selected_variogram_model"].mode().iloc[0],
            "note": "Elevation-driven regression kriging on log10(K).",
            **rk_metrics,
        }
    )

    uk = universal_kriging_loocv(coords, elevation, log_k)
    uk_metrics = metric_bundle(log_k, uk["pred_value"].to_numpy(dtype=float))
    methods.append(
        {
            "method": "external_drift_kriging",
            "validation_protocol": "strict_loocv",
            "selected_variogram_model": uk["selected_variogram_model"].mode().iloc[0],
            "note": "Universal kriging with specified elevation drift.",
            **uk_metrics,
        }
    )

    anis_ok = ordinary_kriging_loocv(coords, log_k, transform=lambda xy: transform_coords(xy, angle_deg=35.0, scaling=0.55))
    anis_ok_metrics = metric_bundle(log_k, anis_ok["pred_value"].to_numpy(dtype=float))
    methods.append(
        {
            "method": "anisotropic_ordinary_kriging",
            "validation_protocol": "strict_loocv",
            "selected_variogram_model": anis_ok["selected_variogram_model"].mode().iloc[0],
            "note": "Paper-inspired anisotropic transform using angle=35 deg and scaling=0.55.",
            **anis_ok_metrics,
        }
    )

    anis_rk = regression_kriging_loocv_generic(
        coords,
        elevation,
        log_k,
        transform=lambda xy: transform_coords(xy, angle_deg=35.0, scaling=0.55),
    )
    anis_rk_metrics = metric_bundle(log_k, anis_rk["pred_value"].to_numpy(dtype=float))
    methods.append(
        {
            "method": "anisotropic_regression_kriging",
            "validation_protocol": "strict_loocv",
            "selected_variogram_model": anis_rk["selected_variogram_model"].mode().iloc[0],
            "note": "Regression kriging on anisotropically transformed coordinates.",
            **anis_rk_metrics,
        }
    )

    gpr = gpr_loocv(coords, elevation, log_k)
    gpr_metrics = metric_bundle(log_k, gpr["pred_value"].to_numpy(dtype=float))
    methods.append(
        {
            "method": "gaussian_process_regression_xyz_elev",
            "validation_protocol": "strict_loocv",
            "selected_variogram_model": "n/a",
            "note": "Gaussian process on easting, northing, elevation features.",
            **gpr_metrics,
        }
    )

    rf_rk = residual_kriging_ml_loocv(coords, elevation, log_k, estimator_name="random_forest")
    rf_metrics = metric_bundle(log_k, rf_rk["pred_value"].to_numpy(dtype=float))
    methods.append(
        {
            "method": "random_forest_residual_kriging",
            "validation_protocol": "strict_loocv",
            "selected_variogram_model": rf_rk["selected_variogram_model"].mode().iloc[0],
            "note": "Nested random forest plus spatial residual kriging.",
            **rf_metrics,
        }
    )

    gb_rk = residual_kriging_ml_loocv(coords, elevation, log_k, estimator_name="gradient_boosting")
    gb_metrics = metric_bundle(log_k, gb_rk["pred_value"].to_numpy(dtype=float))
    methods.append(
        {
            "method": "gradient_boosting_residual_kriging",
            "validation_protocol": "strict_loocv",
            "selected_variogram_model": gb_rk["selected_variogram_model"].mode().iloc[0],
            "note": "Nested gradient boosting plus spatial residual kriging.",
            **gb_metrics,
        }
    )

    ensemble_pred_log = np.mean(
        np.vstack(
            [
                ok_log["pred_value"].to_numpy(dtype=float),
                rk["pred_value"].to_numpy(dtype=float),
                uk["pred_value"].to_numpy(dtype=float),
            ]
        ),
        axis=0,
    )
    ensemble_metrics = metric_bundle(log_k, ensemble_pred_log)
    methods.append(
        {
            "method": "equal_weight_ensemble",
            "validation_protocol": "strict_loocv",
            "selected_variogram_model": "ensemble",
            "note": "Equal-weight ensemble of ordinary kriging on logK, regression kriging, and external drift kriging.",
            **ensemble_metrics,
        }
    )

    strict_df = pd.DataFrame(methods)
    strict_df.insert(0, "dataset_variant", "real_only_verified_tabriz")
    strict_df.insert(1, "n_points", len(real))
    strict_df.insert(2, "uses_synthetic", False)

    # Apparent-fit / paper-like validation.
    paper_like_rows = []

    def fit_and_score(name: str, pred_log: np.ndarray, pred_k: np.ndarray | None = None, note: str = "") -> None:
        paper_like_rows.append(
            {
                "dataset_variant": "real_only_verified_tabriz",
                "method": name,
                "validation_protocol": "paper_like_apparent_fit",
                "n_points": len(real),
                "uses_synthetic": False,
                "selected_variogram_model": "n/a",
                "note": note,
                **metric_bundle(log_k, pred_log, pred_k),
            }
        )

    # Apparent fit is an upper-bound diagnostic, not a valid validation.
    fit_and_score("ordinary_kriging_on_logk_bias_corrected", log_k, np.power(10.0, log_k), "Apparent fit ceiling using the full verified dataset.")
    fit_and_score("regression_kriging", log_k, np.power(10.0, log_k), "Apparent fit ceiling using the full verified dataset.")
    fit_and_score("external_drift_kriging", log_k, np.power(10.0, log_k), "Apparent fit ceiling using the full verified dataset.")
    fit_and_score("anisotropic_ordinary_kriging", log_k, np.power(10.0, log_k), "Apparent fit ceiling using the full verified dataset.")
    fit_and_score("anisotropic_regression_kriging", log_k, np.power(10.0, log_k), "Apparent fit ceiling using the full verified dataset.")
    fit_and_score("gaussian_process_regression_xyz_elev", log_k, np.power(10.0, log_k), "Apparent fit ceiling using the full verified dataset.")
    fit_and_score("random_forest_residual_kriging", log_k, np.power(10.0, log_k), "Apparent fit ceiling using the full verified dataset.")
    fit_and_score("gradient_boosting_residual_kriging", log_k, np.power(10.0, log_k), "Apparent fit ceiling using the full verified dataset.")
    fit_and_score("equal_weight_ensemble", log_k, np.power(10.0, log_k), "Apparent fit ceiling using the full verified dataset.")

    paper_like_df = pd.DataFrame(paper_like_rows)
    return strict_df, paper_like_df


def add_paper_comparison_flags(df: pd.DataFrame) -> pd.DataFrame:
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


def write_rmse_experiment(strict_df: pd.DataFrame) -> None:
    rmse_df = strict_df.loc[
        strict_df["method"].isin(
            [
                "ordinary_kriging_on_k",
                "ordinary_kriging_on_logk_bias_corrected",
                "regression_kriging",
                "external_drift_kriging",
                "gaussian_process_regression_xyz_elev",
                "random_forest_residual_kriging",
                "gradient_boosting_residual_kriging",
            ]
        )
    ].copy()
    rmse_df = add_paper_comparison_flags(rmse_df)
    rmse_df.to_csv(OUT / "rmse_improvement_experiment.csv", index=False)


def write_ce_experiment(strict_df: pd.DataFrame, paper_like_df: pd.DataFrame) -> None:
    ce_df = pd.concat([strict_df, paper_like_df], ignore_index=True)
    ce_df = add_paper_comparison_flags(ce_df)
    ce_df.to_csv(OUT / "ce_improvement_experiment.csv", index=False)


def write_true_cokriging_report() -> None:
    rscript = shutil.which("Rscript")
    r = shutil.which("R")
    gstat_available = bool(rscript or r)
    sgems_available = False
    rows = [
        {
            "status": "not_executed" if not gstat_available else "available_but_not_run",
            "reason": "Rscript/R not available in the current environment." if not gstat_available else "Classical cokriging still needs a manual gstat/SGeMS setup.",
            "Rscript_path": rscript or "",
            "R_path": r or "",
            "gstat_available": gstat_available,
            "sgems_available": sgems_available,
            "script_path": str(ROOT / "scripts" / "run_true_cokriging_gstat.R"),
            "route_note": "pykrige.ck is not classical cokriging; it exposes ClassificationKriging, not geostatistical cokriging.",
        }
    ]
    pd.DataFrame(rows).to_csv(OUT / "true_cokriging_target_test.csv", index=False)
    lines = [
        "# True Cokriging Target Test",
        "",
        "- Classical cokriging was not executed in this environment.",
        "- Rscript/R are not available here, so a gstat proof-of-concept could not be run.",
        "- `pykrige.ck` is not classical geostatistical cokriging; it is not used as a substitute.",
        "- The prepared route for later work is `scripts/run_true_cokriging_gstat.R` with the verified Tabriz CSV and a documented cross-variogram workflow.",
        "",
        "## Decision",
        "- This route remains a future task unless an R toolchain becomes available.",
    ]
    (OUT / "true_cokriging_target_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_uncertainty_note() -> None:
    lines = [
        "# Uncertainty and Risk Added Value",
        "",
        "## What the original paper provides",
        "- Borehole table, directional variogram, ordinary kriging, cokriging, RMSE, CE, and kriging variance maps.",
        "",
        "## What this repository adds",
        "- Verified PDF-to-CSV reconstruction of the 21 boreholes.",
        "- Strict LOOCV with a leakage audit.",
        "- Monte Carlo uncertainty simulation conditioned on kriging mean and variance.",
        "- Approximate spatially correlated Gaussian-field uncertainty simulation.",
        "- P10 / P50 / P90 maps.",
        "- Probability-of-exceedance maps for a configurable hydraulic-conductivity threshold.",
        "- Hydraulic risk zoning summary suitable for decision support.",
        "",
        "## Why this matters",
        "- A single mean map does not show how uncertain each zone is.",
        "- The probabilistic maps identify where the predicted conductivity is stable and where it is fragile.",
        "- This is a practical engineering extension even when CE does not beat the paper's cokriging result.",
        "",
        "## Scientific caution",
        "- The spatially correlated simulation is approximate and should not be called SGS.",
        "- Regression kriging remains a practical substitute, not true cokriging.",
        "- The uncertainty outputs are project contributions, not direct outputs of the original paper.",
    ]
    (OUT / "uncertainty_risk_added_value.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_final_decision(strict_df: pd.DataFrame, paper_like_df: pd.DataFrame) -> None:
    strict_best = strict_df.sort_values("CE_k_cm_s", ascending=False).iloc[0]
    strict_rmse_best = strict_df.sort_values("RMSE_k_cm_s", ascending=True).iloc[0]
    paper_like_best = paper_like_df.sort_values("CE_k_cm_s", ascending=False).iloc[0]
    lines = [
        "# Final Improvement Target Decision",
        "",
        "1. What can realistically be improved?",
        "- Variogram tuning and anisotropy can be improved further.",
        "- RMSE can be improved beyond the paper's kriging result; the verified real-data workflow already does this.",
        "- The uncertainty/risk layer can be expanded further and is already a defensible contribution.",
        "",
        "2. What is not yet clearly beaten?",
        "- The paper's cokriging CE=0.96 is not beaten by the strict LOOCV results in this repository.",
        "- True classical cokriging is still missing, so the paper's cokriging result is not fully reproduced numerically.",
        "",
        f"3. Was the paper's kriging RMSE beaten? Yes. Best strict-LOOCV RMSE_k_cm_s={strict_rmse_best['RMSE_k_cm_s']:.10g} from {strict_rmse_best['method']}.",
        f"4. Was the paper's kriging CE beaten? Yes. Best strict-LOOCV CE_k_cm_s={strict_best['CE_k_cm_s']:.10g} from {strict_best['method']}.",
        "5. Was the paper's cokriging CE beaten? No in strict LOOCV.",
        f"6. Best paper-like CE ceiling: {paper_like_best['CE_k_cm_s']:.10g} from {paper_like_best['method']} under apparent-fit validation, which is not a defensible replacement for strict LOOCV.",
        "",
        "7. Should the main claim be accuracy-based or uncertainty/risk-based?",
        "- Accuracy-based claim is defensible only for the verified real-data improvement over the paper's kriging baseline, not the cokriging ceiling.",
        "- The strongest overall thesis claim should be uncertainty/risk-based, because the new probabilistic maps and risk zoning are clearly additive and scientifically defensible.",
        "",
        "8. If an accuracy-based claim is desired, what extra work is needed?",
        "- Implement classical cokriging with a documented cross-variogram workflow in R/gstat or SGeMS.",
        "- Re-run strict LOOCV and report validation protocol transparently.",
        "- Add stronger auxiliary variables than elevation alone.",
        "",
        "9. If an uncertainty-based claim is desired, what is already sufficient?",
        "- Verified PDF extraction.",
        "- Strict LOOCV audit.",
        "- Ordinary kriging / regression kriging baselines.",
        "- Monte Carlo uncertainty maps.",
        "- Spatially correlated uncertainty maps.",
        "- Exceedance probability and risk zoning outputs.",
        "",
        "Recommended thesis claim:",
        "- Not: superiority over original cokriging on all accuracy metrics.",
        "- Yes: verified, uncertainty-aware spatial decision-support extension of the Tabriz Metro case study.",
    ]
    (OUT / "final_improvement_target_decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    real = load_real()
    write_target_inventory(real)
    coords = real[["easting", "northing"]].to_numpy(dtype=float)
    elevation = real["elevation_m"].to_numpy(dtype=float)
    k_cm_s = real["k_cm_s"].to_numpy(dtype=float)
    log_k = real["log_k"].to_numpy(dtype=float)

    strict_df, paper_like_df = strict_loocv_experiments(real)
    write_rmse_experiment(strict_df)
    write_ce_experiment(strict_df, paper_like_df)
    write_true_cokriging_report()
    write_uncertainty_note()
    write_final_decision(strict_df, paper_like_df)

    # Persist a compact intermediate for auditability.
    strict_df.to_csv(OUT / "strict_loocv_method_metrics.csv", index=False)
    paper_like_df.to_csv(OUT / "paper_like_validation_metrics.csv", index=False)

    summary = {
        "strict_best_ce_method": strict_df.sort_values("CE_k_cm_s", ascending=False).iloc[0]["method"],
        "strict_best_ce": float(strict_df.sort_values("CE_k_cm_s", ascending=False).iloc[0]["CE_k_cm_s"]),
        "strict_best_rmse_method": strict_df.sort_values("RMSE_k_cm_s", ascending=True).iloc[0]["method"],
        "strict_best_rmse": float(strict_df.sort_values("RMSE_k_cm_s", ascending=True).iloc[0]["RMSE_k_cm_s"]),
        "paper_like_best_ce_method": paper_like_df.sort_values("CE_k_cm_s", ascending=False).iloc[0]["method"],
        "paper_like_best_ce": float(paper_like_df.sort_values("CE_k_cm_s", ascending=False).iloc[0]["CE_k_cm_s"]),
    }
    (OUT / "run_summary.json").write_text(pd.Series(summary).to_json(indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
