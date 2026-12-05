from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from .kriging import ordinary_kriging
from .regression_kriging import fit_trend
from .variogram import fit_variogram_models


@dataclass
class AugmentedDataset:
    name: str
    frame: pd.DataFrame
    n_real: int
    n_synth: int
    synthetic_method: str


def _ensure_dirs(root: Path) -> None:
    for rel in [
        "data/processed/augmentation",
        "outputs/augmentation",
        "scripts",
    ]:
        (root / rel).mkdir(parents=True, exist_ok=True)


def _fit_elevation_plane(coords: np.ndarray, elevation: np.ndarray):
    x = np.asarray(coords[:, 0], dtype=float)
    y = np.asarray(coords[:, 1], dtype=float)
    z = np.asarray(elevation, dtype=float)
    a = np.column_stack([np.ones_like(x), x, y])
    coeffs, _, _, _ = np.linalg.lstsq(a, z, rcond=None)

    def predict(xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        return coeffs[0] + coeffs[1] * xy[:, 0] + coeffs[2] * xy[:, 1]

    return predict


def _bounds_envelope(coords: np.ndarray, rng: np.random.Generator, n: int, buffer_fraction: float = 0.0) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    center = coords.mean(axis=0)
    centered = coords - center
    cov = np.cov(centered.T)
    cov = cov + np.eye(2) * 1e-8
    samples = []
    lower = coords.min(axis=0)
    upper = coords.max(axis=0)
    pad = (upper - lower) * buffer_fraction
    lower = lower - pad
    upper = upper + pad
    attempts = 0
    while len(samples) < n and attempts < n * 500:
        cand = rng.multivariate_normal(center, cov)
        attempts += 1
        if np.all(cand >= lower) and np.all(cand <= upper):
            samples.append(cand)
    if len(samples) < n:
        extra = rng.uniform(lower, upper, size=(n - len(samples), 2))
        samples.extend(extra.tolist())
    return np.asarray(samples, dtype=float)


def _empirical_quantile_map(samples: np.ndarray, target_standardized: np.ndarray) -> np.ndarray:
    samples = np.asarray(samples, dtype=float)
    target_standardized = np.asarray(target_standardized, dtype=float)
    samples = np.sort(samples)
    probs = np.linspace(0.0, 1.0, len(samples), endpoint=False) + 0.5 / len(samples)
    return np.interp(target_standardized, norm.ppf(probs), samples, left=samples[0], right=samples[-1])


def _fit_spatial_sampler(coords: np.ndarray, values: np.ndarray, variogram_model: str = "spherical"):
    comparison, results, selected = fit_variogram_models(coords, values, n_lags=6, models=[variogram_model])
    try:
        import gstools as gs

        if selected.model == "spherical":
            model = gs.Spherical(dim=2, var=max(float(np.var(values, ddof=1)), 1e-12), len_scale=float(selected.range))
        elif selected.model == "exponential":
            model = gs.Exponential(dim=2, var=max(float(np.var(values, ddof=1)), 1e-12), len_scale=float(selected.range) / 3.0)
        else:
            model = gs.Gaussian(dim=2, var=max(float(np.var(values, ddof=1)), 1e-12), len_scale=float(selected.range) / 3.0)
        return selected, model
    except Exception:
        return selected, None


def _generate_correlated_field(coords: np.ndarray, variogram_model: str, variogram_range: float, seed: int) -> np.ndarray:
    import gstools as gs

    coords = np.asarray(coords, dtype=float)
    if variogram_model == "spherical":
        model = gs.Spherical(dim=2, var=1.0, len_scale=float(variogram_range))
    elif variogram_model == "exponential":
        model = gs.Exponential(dim=2, var=1.0, len_scale=float(variogram_range) / 3.0)
    else:
        model = gs.Gaussian(dim=2, var=1.0, len_scale=float(variogram_range) / 3.0)
    srf = gs.SRF(model, seed=int(seed))
    field = np.asarray(srf(coords.T, mesh_type="unstructured"), dtype=float)
    field = field - field.mean()
    std = field.std(ddof=0)
    if std > 0:
        field = field / std
    return field


def build_augmented_dataset(
    real_df: pd.DataFrame,
    synthetic_method: str,
    n_synth: int,
    seed: int,
    usgs_df: Optional[pd.DataFrame] = None,
) -> AugmentedDataset:
    rng = np.random.default_rng(seed)
    real = real_df.copy().reset_index(drop=True)
    coords = real[["easting", "northing"]].to_numpy(dtype=float)
    elevations = real["elevation_m"].to_numpy(dtype=float)
    log_k = real["log_k"].to_numpy(dtype=float)
    trend = fit_trend(elevations, log_k)
    elev_surface = _fit_elevation_plane(coords, elevations)
    synth_coords = _bounds_envelope(coords, rng, n_synth)
    synth_elev = elev_surface(synth_coords)
    synth_elev = synth_elev + rng.normal(0.0, float(np.std(elevations, ddof=1) * 0.02), size=n_synth)

    if synthetic_method == "synthetic_geostatistical":
        selected, _ = _fit_spatial_sampler(coords, log_k, variogram_model="spherical")
        field = _generate_correlated_field(synth_coords, selected.model, selected.range, seed=seed)
        real_z = (log_k - np.mean(log_k)) / max(np.std(log_k, ddof=1), 1e-12)
        q_values = np.sort(real_z)
        mapped_z = _empirical_quantile_map(q_values, norm.cdf(field))
        synth_log_k = np.mean(log_k) + np.std(log_k, ddof=1) * mapped_z
    elif synthetic_method == "synthetic_usgs_informed":
        if usgs_df is None or usgs_df.empty:
            raise ValueError("USGS-informed synthetic generation requires a non-empty USGS subset.")
        usgs_log = np.log10(usgs_df["k_horizontal"].to_numpy(dtype=float))
        usgs_z = (usgs_log - np.mean(usgs_log)) / max(np.std(usgs_log, ddof=1), 1e-12)
        selected, _ = _fit_spatial_sampler(coords, log_k, variogram_model="spherical")
        field = _generate_correlated_field(synth_coords, selected.model, selected.range, seed=seed)
        q_values = np.sort(usgs_z)
        mapped_z = _empirical_quantile_map(q_values, norm.cdf(field))
        synth_log_k = np.mean(log_k) + np.std(log_k, ddof=1) * mapped_z
    else:
        raise ValueError(f"Unknown synthetic_method: {synthetic_method}")

    real_k = real["k_cm_s"].to_numpy(dtype=float)
    synth_k = np.power(10.0, synth_log_k)
    min_k, max_k = float(real_k.min()), float(real_k.max())
    clipped_k = np.clip(synth_k, min_k * 0.7, max_k * 1.3)
    quality_flag = np.where((synth_k < min_k * 0.7) | (synth_k > max_k * 1.3), "clipped", "ok")
    synth = pd.DataFrame(
        {
            "point_id": [f"{synthetic_method[:8]}_{i:04d}" for i in range(n_synth)],
            "borehole_id": ["" for _ in range(n_synth)],
            "easting": synth_coords[:, 0],
            "northing": synth_coords[:, 1],
            "elevation_m": synth_elev,
            "k_cm_s": clipped_k,
            "log_k": np.log10(clipped_k),
            "source": synthetic_method,
            "is_original": False,
            "is_synthetic": True,
            "synthetic_method": synthetic_method,
            "quality_flag": quality_flag,
        }
    )
    real_out = real.copy()
    real_out["point_id"] = real_out["borehole_id"].apply(lambda x: f"tabriz_{int(x):02d}")
    real_out["source"] = "tabriz_real_pdf_verified"
    real_out["is_original"] = True
    real_out["is_synthetic"] = False
    real_out["synthetic_method"] = ""
    real_out["quality_flag"] = "verified"
    real_out["borehole_id"] = real_out["borehole_id"].astype(str)
    real_out = real_out[
        [
            "point_id",
            "borehole_id",
            "easting",
            "northing",
            "elevation_m",
            "k_cm_s",
            "log_k",
            "source",
            "is_original",
            "is_synthetic",
            "synthetic_method",
            "quality_flag",
        ]
    ]
    synth = synth[real_out.columns]
    combined = pd.concat([real_out, synth], ignore_index=True)
    return AugmentedDataset(
        name=f"real_plus_{synthetic_method}_{n_synth}" if n_synth else "real_only",
        frame=combined,
        n_real=len(real_out),
        n_synth=n_synth,
        synthetic_method=synthetic_method,
    )


def _k_metrics(actual_log: np.ndarray, pred_log: np.ndarray) -> Dict[str, float]:
    actual_log = np.asarray(actual_log, dtype=float)
    pred_log = np.asarray(pred_log, dtype=float)
    actual_k = np.power(10.0, actual_log)
    pred_k = np.power(10.0, pred_log)
    from .evaluation import regression_metrics

    log_m = regression_metrics(actual_log, pred_log)
    k_m = regression_metrics(actual_k, pred_k)
    return {
        "RMSE_log": float(log_m["rmse"]),
        "MAE_log": float(log_m["mae"]),
        "ME_log": float(log_m["me"]),
        "R2_log": float(log_m["r2"]),
        "CE_log": float(log_m["r2"]),
        "RMSE_k_cm_s": float(k_m["rmse"]),
        "MAE_k_cm_s": float(k_m["mae"]),
        "CE_k_cm_s": float(k_m["r2"]),
    }


def _predict_ok(train: pd.DataFrame, test_row: pd.Series, value_col: str = "log_k") -> Tuple[float, str]:
    coords = train[["easting", "northing"]].to_numpy(dtype=float)
    values = train[value_col].to_numpy(dtype=float)
    comparison, results, selected = fit_variogram_models(coords, values, n_lags=6)
    pred, _ = ordinary_kriging(coords, values, test_row[["easting", "northing"]].to_numpy(dtype=float), selected)
    return float(pred), selected.model


def _predict_rk(train: pd.DataFrame, test_row: pd.Series, value_col: str = "log_k") -> Tuple[float, str]:
    coords = train[["easting", "northing"]].to_numpy(dtype=float)
    elevations = train["elevation_m"].to_numpy(dtype=float)
    values = train[value_col].to_numpy(dtype=float)
    trend = fit_trend(elevations, values)
    residuals = values - trend.predict(elevations)
    comparison, results, selected = fit_variogram_models(coords, residuals, n_lags=6)
    resid_pred, _ = ordinary_kriging(coords, residuals, test_row[["easting", "northing"]].to_numpy(dtype=float), selected)
    trend_pred = float(trend.predict(np.array([float(test_row["elevation_m"])]))[0])
    return float(trend_pred + resid_pred), selected.model


def _predict_uk(train: pd.DataFrame, test_row: pd.Series, value_col: str = "log_k") -> Tuple[float, str]:
    from pykrige.uk import UniversalKriging

    coords = train[["easting", "northing"]].to_numpy(dtype=float)
    values = train[value_col].to_numpy(dtype=float)
    elev = train["elevation_m"].to_numpy(dtype=float)
    comparison, results, selected = fit_variogram_models(coords, values, n_lags=6)
    uk = UniversalKriging(
        coords[:, 0],
        coords[:, 1],
        values,
        variogram_model=selected.model,
        drift_terms=["specified"],
        specified_drift=[elev],
        exact_values=True,
        pseudo_inv=True,
    )
    pred, _ = uk.execute(
        "points",
        np.array([float(test_row["easting"])]),
        np.array([float(test_row["northing"])]),
        specified_drift_arrays=[np.array([float(test_row["elevation_m"])])],
    )
    return float(pred[0]), selected.model


def evaluate_dataset(
    dataset: pd.DataFrame,
    validation_type: str = "real_only_validation",
    methods: Iterable[str] = ("ordinary_kriging", "regression_kriging", "universal_kriging"),
) -> pd.DataFrame:
    real_mask = dataset["source"] == "tabriz_real_pdf_verified"
    real_rows = dataset.loc[real_mask].reset_index(drop=True)
    synth_rows = dataset.loc[~real_mask].reset_index(drop=True)
    rows: List[Dict[str, object]] = []
    for method in methods:
        preds = []
        actuals = []
        selected_models = []
        for i in range(len(real_rows)):
            train = pd.concat([real_rows.drop(index=i), synth_rows], ignore_index=True)
            test_row = real_rows.iloc[i]
            if method == "ordinary_kriging":
                pred, selected_model = _predict_ok(train, test_row, value_col="log_k")
            elif method == "regression_kriging":
                pred, selected_model = _predict_rk(train, test_row, value_col="log_k")
            elif method == "universal_kriging":
                pred, selected_model = _predict_uk(train, test_row, value_col="log_k")
            else:
                raise ValueError(method)
            preds.append(pred)
            actuals.append(float(test_row["log_k"]))
            selected_models.append(selected_model)
        met = _k_metrics(np.asarray(actuals), np.asarray(preds))
        rows.append(
            {
                "dataset_variant": dataset.attrs.get("dataset_variant", "unknown"),
                "method": method,
                "validation_type": validation_type,
                "uses_synthetic": bool(len(synth_rows) > 0),
                "n_real_points": int(len(real_rows)),
                "n_synthetic_points": int(len(synth_rows)),
                "train_points_total": int(len(dataset) - 1 if len(real_rows) > 0 else len(dataset)),
                "selected_variogram_model": pd.Series(selected_models).mode().iloc[0] if selected_models else "",
                "synthetic_used_in_training": bool(len(synth_rows) > 0),
                "validation_real_only": True,
                **met,
            }
        )
    return pd.DataFrame(rows)


def build_sanity_summary(dataset: pd.DataFrame) -> Dict[str, object]:
    real = dataset[dataset["source"] == "tabriz_real_pdf_verified"]
    synth = dataset[dataset["is_synthetic"] == True]
    clip_fraction = float((synth["quality_flag"] == "clipped").mean()) if len(synth) else 0.0
    suspicious = False
    reasons = []
    if len(synth):
        if clip_fraction > 0.10:
            suspicious = True
            reasons.append(f"clip_fraction={clip_fraction:.2f}")
        if abs(float(synth["log_k"].mean()) - float(real["log_k"].mean())) > float(real["log_k"].std(ddof=1)):
            suspicious = True
            reasons.append("synthetic_log_k_mean_far_from_real")
        if float(synth["log_k"].std(ddof=1)) < 0.5 * float(real["log_k"].std(ddof=1)):
            suspicious = True
            reasons.append("synthetic_log_k_variability_too_low")
        if float(synth["log_k"].std(ddof=1)) > 1.8 * float(real["log_k"].std(ddof=1)):
            suspicious = True
            reasons.append("synthetic_log_k_variability_too_high")
    return {
        "dataset_variant": dataset.attrs.get("dataset_variant", ""),
        "n_real": int(len(real)),
        "n_synthetic": int(len(synth)),
        "clip_fraction": clip_fraction,
        "suspicious_flag": suspicious,
        "suspicious_reason": "; ".join(reasons),
        "real_log_k_min": float(real["log_k"].min()),
        "real_log_k_mean": float(real["log_k"].mean()),
        "real_log_k_std": float(real["log_k"].std(ddof=1)),
        "real_log_k_max": float(real["log_k"].max()),
        "synthetic_log_k_min": float(synth["log_k"].min()) if len(synth) else np.nan,
        "synthetic_log_k_mean": float(synth["log_k"].mean()) if len(synth) else np.nan,
        "synthetic_log_k_std": float(synth["log_k"].std(ddof=1)) if len(synth) > 1 else np.nan,
        "synthetic_log_k_max": float(synth["log_k"].max()) if len(synth) else np.nan,
        "real_k_min": float(real["k_cm_s"].min()),
        "real_k_mean": float(real["k_cm_s"].mean()),
        "real_k_std": float(real["k_cm_s"].std(ddof=1)),
        "real_k_max": float(real["k_cm_s"].max()),
        "synthetic_k_min": float(synth["k_cm_s"].min()) if len(synth) else np.nan,
        "synthetic_k_mean": float(synth["k_cm_s"].mean()) if len(synth) else np.nan,
        "synthetic_k_std": float(synth["k_cm_s"].std(ddof=1)) if len(synth) > 1 else np.nan,
        "synthetic_k_max": float(synth["k_cm_s"].max()) if len(synth) else np.nan,
    }
