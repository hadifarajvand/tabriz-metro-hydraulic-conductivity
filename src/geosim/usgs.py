from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import linregress, pearsonr

from .evaluation import regression_metrics
from .kriging import ordinary_kriging
from .regression_kriging import fit_trend
from .variogram import fit_variogram_models


@dataclass
class UsgsPaths:
    root: Path
    raw_txt: Path
    schema_xml: Path
    processed_dir: Path
    output_dir: Path


def get_usgs_paths(root: Path) -> UsgsPaths:
    return UsgsPaths(
        root=root,
        raw_txt=root / "data" / "raw" / "Pleistocene_Sediments_1.txt",
        schema_xml=root / "data" / "raw" / "Aquifer_Texture_Data_v3.xml",
        processed_dir=root / "data" / "processed",
        output_dir=root / "outputs" / "usgs",
    )


def ensure_usgs_dirs(paths: UsgsPaths) -> None:
    for rel in ["figures", "maps", "tables", "reports"]:
        (paths.output_dir / rel).mkdir(parents=True, exist_ok=True)
    paths.processed_dir.mkdir(parents=True, exist_ok=True)


def locate_local_usgs_file(root: Path) -> Optional[Path]:
    candidates = list(root.glob("data/raw/**/*Pleistocene_Sediments_1.txt"))
    if candidates:
        return candidates[0]
    candidates = list(root.glob("data/raw/**/Pleistocene_Sediments_1.txt"))
    return candidates[0] if candidates else None


def build_usgs_subset(
    paths: UsgsPaths,
    bbox: Tuple[float, float, float, float],
    chunksize: int = 200000,
) -> pd.DataFrame:
    xmin, xmax, ymin, ymax = bbox
    usecols = ["Id", "X", "Y", "Z", "Kh", "Kv", "SiltClay", "Lignite", "Pyrite", "Unit", "Row", "Col", "Layer"]
    kept = []
    for chunk in pd.read_csv(paths.raw_txt, sep=",", skipinitialspace=True, usecols=usecols, chunksize=chunksize):
        sub = chunk[
            chunk["X"].between(xmin, xmax)
            & chunk["Y"].between(ymin, ymax)
            & chunk["Kh"].notna()
            & chunk["X"].notna()
            & chunk["Y"].notna()
            & chunk["Z"].notna()
        ].copy()
        if not sub.empty:
            kept.append(sub)
    if not kept:
        raise RuntimeError("No USGS records matched the requested spatial subset.")
    df = pd.concat(kept, ignore_index=True)
    df = df.rename(
        columns={
            "Id": "point_id",
            "X": "easting",
            "Y": "northing",
            "Z": "z",
            "Kh": "k_horizontal",
            "Kv": "k_vertical",
        }
    )
    df["point_id"] = df["point_id"].astype(int)
    df["k_horizontal"] = pd.to_numeric(df["k_horizontal"], errors="coerce")
    df["k_vertical"] = pd.to_numeric(df["k_vertical"], errors="coerce")
    df["log_k"] = np.log10(df["k_horizontal"].astype(float))
    subset = df[["point_id", "easting", "northing", "z", "k_horizontal", "k_vertical", "log_k"]].copy()
    subset = subset.sort_values("point_id").reset_index(drop=True)
    subset.to_csv(paths.processed_dir / "usgs_pleistocene_subset.csv", index=False, float_format="%.10g")
    return subset


def usgs_schema_report(paths: UsgsPaths, subset: pd.DataFrame, bbox: Tuple[float, float, float, float]) -> Path:
    xmin, xmax, ymin, ymax = bbox
    lines = [
        "# USGS Schema Report",
        "",
        f"- Raw file: `{paths.raw_txt}`",
        f"- XML metadata: `{paths.schema_xml}`",
        f"- Subset rows: {len(subset)}",
        f"- Bounding box: xmin={xmin}, xmax={xmax}, ymin={ymin}, ymax={ymax}",
        "",
        "## Columns",
        "- `point_id`: original record Id",
        "- `easting`: X coordinate in feet, NAD27 datum",
        "- `northing`: Y coordinate in feet, NAD27 datum",
        "- `z`: altitude in feet, NAVD88 datum",
        "- `k_horizontal`: horizontal hydraulic conductivity (Kh)",
        "- `k_vertical`: vertical hydraulic conductivity (Kv)",
        "- `log_k`: log10 of `k_horizontal`",
        "",
        "## Notes",
        "- The file is comma-delimited and large (~454 MB), so it is read in chunks.",
        "- Rows with missing coordinates or horizontal conductivity are dropped.",
        "- The subset is a spatial window, not a random sample.",
    ]
    out = paths.output_dir / "reports" / "usgs_schema_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def usgs_qc_report(paths: UsgsPaths, subset: pd.DataFrame) -> Path:
    issues = []
    if subset["point_id"].duplicated().any():
        issues.append(f"Duplicate point_id count: {int(subset['point_id'].duplicated().sum())}")
    if (subset["k_horizontal"] <= 0).any():
        issues.append(f"Non-positive k_horizontal rows: {int((subset['k_horizontal'] <= 0).sum())}")
    if subset[["easting", "northing", "z", "k_horizontal", "k_vertical", "log_k"]].isna().any().any():
        na_counts = subset[["easting", "northing", "z", "k_horizontal", "k_vertical", "log_k"]].isna().sum()
        issues.append("Missing values:\n" + na_counts.to_string())
    lines = [
        "# USGS Data Quality Report",
        "",
        f"- Rows checked: {len(subset)}",
        f"- Unique point_id: {subset['point_id'].nunique()}",
        f"- k_horizontal positive: {bool((subset['k_horizontal'] > 0).all())}",
        "",
    ]
    if issues:
        lines.append("Issues:")
        lines.extend(f"- {x}" for x in issues)
    else:
        lines.append("No QC issues found in the subset.")
    out = paths.output_dir / "reports" / "usgs_data_quality_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _local_kriging_predictions(
    coords: np.ndarray,
    values: np.ndarray,
    targets: np.ndarray,
    model,
    n_neighbors: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(coords)
    preds = np.empty(len(targets), dtype=float)
    vars_ = np.empty(len(targets), dtype=float)
    k = min(n_neighbors, len(coords))
    for i, target in enumerate(targets):
        _, idx = tree.query(target, k=k)
        idx = np.atleast_1d(idx)
        pred, var = ordinary_kriging(coords[idx], values[idx], target, model)
        preds[i] = pred
        vars_[i] = var
    return preds, vars_


def _make_grid(coords: np.ndarray, n: int = 60, pad_fraction: float = 0.03) -> Tuple[np.ndarray, np.ndarray]:
    x = coords[:, 0]
    y = coords[:, 1]
    x_pad = max(1.0, (x.max() - x.min()) * pad_fraction)
    y_pad = max(1.0, (y.max() - y.min()) * pad_fraction)
    return np.linspace(x.min() - x_pad, x.max() + x_pad, n), np.linspace(y.min() - y_pad, y.max() + y_pad, n)


def run_usgs_pipeline(paths: UsgsPaths, subset: pd.DataFrame, use_regression: bool = False) -> Dict[str, Path]:
    ensure_usgs_dirs(paths)
    coords = subset[["easting", "northing"]].to_numpy(dtype=float)
    z = subset["z"].to_numpy(dtype=float)
    log_k = subset["log_k"].to_numpy(dtype=float)

    # Spatial holdout: use the upper-right quadrant as test.
    xcut = np.median(coords[:, 0])
    ycut = np.median(coords[:, 1])
    test_mask = (coords[:, 0] >= xcut) & (coords[:, 1] >= ycut)
    train_mask = ~test_mask
    train_coords = coords[train_mask]
    train_z = z[train_mask]
    train_log_k = log_k[train_mask]
    test_coords = coords[test_mask]
    test_z = z[test_mask]
    test_log_k = log_k[test_mask]

    comparison, results, selected = fit_variogram_models(train_coords, train_log_k, n_lags=7)
    comparison = comparison.copy()
    comparison["selected"] = comparison["model"] == selected.model
    comparison.to_csv(paths.output_dir / "tables" / "usgs_variogram_model_comparison.csv", index=False)

    grid_x, grid_y = _make_grid(coords, n=60)
    grid_points = np.array([(x, y) for y in grid_y for x in grid_x], dtype=float)
    grid_pred, grid_var = _local_kriging_predictions(train_coords, train_log_k, grid_points, selected, n_neighbors=64)

    grid_df = pd.DataFrame(
        {
            "easting": grid_points[:, 0],
            "northing": grid_points[:, 1],
            "pred_log_k": grid_pred,
            "pred_k_horizontal": np.power(10.0, grid_pred),
            "kriging_variance": grid_var,
            "kriging_std": np.sqrt(np.maximum(grid_var, 0.0)),
        }
    )
    grid_df.to_csv(paths.output_dir / "tables" / "usgs_ordinary_kriging_grid.csv", index=False)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=170)
    sc = ax.scatter(grid_df["easting"], grid_df["northing"], c=grid_df["pred_k_horizontal"], s=8, cmap="viridis")
    ax.set_title("USGS ordinary kriging: k_horizontal")
    ax.set_xlabel("Easting")
    ax.set_ylabel("Northing")
    fig.colorbar(sc, ax=ax, label="k_horizontal")
    fig.tight_layout()
    fig.savefig(paths.output_dir / "maps" / "usgs_ordinary_kriging_k.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=170)
    sc = ax.scatter(grid_df["easting"], grid_df["northing"], c=grid_df["kriging_std"], s=8, cmap="magma")
    ax.set_title("USGS ordinary kriging uncertainty")
    ax.set_xlabel("Easting")
    ax.set_ylabel("Northing")
    fig.colorbar(sc, ax=ax, label="kriging_std")
    fig.tight_layout()
    fig.savefig(paths.output_dir / "maps" / "usgs_ordinary_kriging_uncertainty.png")
    plt.close(fig)

    # Holdout validation.
    ok_test_pred, ok_test_var = _local_kriging_predictions(train_coords, train_log_k, test_coords, selected, n_neighbors=64)
    ok_metrics = regression_metrics(test_log_k, ok_test_pred)
    ok_k_metrics = regression_metrics(np.power(10.0, test_log_k), np.power(10.0, ok_test_pred))

    metrics_rows = [
        {
            "method": "ordinary_kriging",
            "rmse_log": ok_metrics["rmse"],
            "mae_log": ok_metrics["mae"],
            "me_log": ok_metrics["me"],
            "r2_log": ok_metrics["r2"],
            "rmse_k_cm_s": ok_k_metrics["rmse"],
            "mae_k_cm_s": ok_k_metrics["mae"],
            "me_k_cm_s": ok_k_metrics["me"],
            "r2_k_cm_s": ok_k_metrics["r2"],
            "holdout_n": int(len(test_log_k)),
            "train_n": int(len(train_log_k)),
            "selected_variogram_model": selected.model,
        }
    ]

    if use_regression:
        trend = fit_trend(train_z, train_log_k)
        train_residual = train_log_k - trend.predict(train_z)
        res_comp, res_results, res_selected = fit_variogram_models(train_coords, train_residual, n_lags=7)
        res_pred_train, _ = _local_kriging_predictions(train_coords, train_residual, train_coords, res_selected, n_neighbors=64)
        # Holdout predictions
        test_trend_pred = trend.predict(test_z)
        test_res_pred, test_res_var = _local_kriging_predictions(train_coords, train_residual, test_coords, res_selected, n_neighbors=64)
        rk_test_pred = test_trend_pred + test_res_pred
        rk_metrics = regression_metrics(test_log_k, rk_test_pred)
        rk_k_metrics = regression_metrics(np.power(10.0, test_log_k), np.power(10.0, rk_test_pred))
        metrics_rows.append(
            {
                "method": "regression_kriging",
                "rmse_log": rk_metrics["rmse"],
                "mae_log": rk_metrics["mae"],
                "me_log": rk_metrics["me"],
                "r2_log": rk_metrics["r2"],
                "rmse_k_cm_s": rk_k_metrics["rmse"],
                "mae_k_cm_s": rk_k_metrics["mae"],
                "me_k_cm_s": rk_k_metrics["me"],
                "r2_k_cm_s": rk_k_metrics["r2"],
                "holdout_n": int(len(test_log_k)),
                "train_n": int(len(train_log_k)),
                "selected_variogram_model": res_selected.model,
                "trend_slope_z": trend.slope,
                "trend_intercept_z": trend.intercept,
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(paths.output_dir / "tables" / "usgs_model_metrics.csv", index=False)

    # Additional audit plots on holdout.
    fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=170)
    ax.scatter(test_log_k, ok_test_pred, s=16, alpha=0.7)
    lo = float(min(test_log_k.min(), ok_test_pred.min()))
    hi = float(max(test_log_k.max(), ok_test_pred.max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_title("USGS observed vs predicted: ordinary kriging")
    ax.set_xlabel("Observed log10(K)")
    ax.set_ylabel("Predicted log10(K)")
    fig.tight_layout()
    fig.savefig(paths.output_dir / "figures" / "usgs_observed_vs_predicted_ok.png")
    plt.close(fig)

    if use_regression:
        fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=170)
        ax.scatter(test_log_k, rk_test_pred, s=16, alpha=0.7)
        lo = float(min(test_log_k.min(), rk_test_pred.min()))
        hi = float(max(test_log_k.max(), rk_test_pred.max()))
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_title("USGS observed vs predicted: regression kriging")
        ax.set_xlabel("Observed log10(K)")
        ax.set_ylabel("Predicted log10(K)")
        fig.tight_layout()
        fig.savefig(paths.output_dir / "figures" / "usgs_observed_vs_predicted_rk.png")
        plt.close(fig)

    corr_r, corr_p = pearsonr(z, log_k)
    slope = linregress(z, log_k).slope
    sim_lines = [
        "# USGS Simulation Report",
        "",
        f"- Subset rows: {len(subset)}",
        f"- Train rows: {len(train_log_k)}",
        f"- Holdout rows: {len(test_log_k)}",
        f"- Selected variogram model: {selected.model}",
        f"- Elevation/log_k Pearson r: {corr_r:.4f}, p: {corr_p:.4g}, slope: {slope:.6g}",
        "",
        "## Holdout Metrics",
    ]
    for _, row in metrics_df.iterrows():
        sim_lines.append(
            f"- {row['method']}: RMSE_log={row['rmse_log']:.4f}, MAE_log={row['mae_log']:.4f}, ME_log={row['me_log']:.4f}, R2_log={row['r2_log']:.4f}"
        )
    sim_lines += [
        "",
        "## Notes",
        "- Ordinary kriging used local neighborhoods to make the large subset computationally feasible.",
        "- Regression kriging was only used when the elevation trend was included in the run request.",
    ]
    (paths.output_dir / "reports" / "usgs_simulation_report.md").write_text("\n".join(sim_lines) + "\n", encoding="utf-8")

    return {
        "subset": paths.processed_dir / "usgs_pleistocene_subset.csv",
        "schema": paths.output_dir / "reports" / "usgs_schema_report.md",
        "qc": paths.output_dir / "reports" / "usgs_data_quality_report.md",
        "simulation": paths.output_dir / "reports" / "usgs_simulation_report.md",
        "metrics": paths.output_dir / "tables" / "usgs_model_metrics.csv",
        "variogram": paths.output_dir / "tables" / "usgs_variogram_model_comparison.csv",
        "map_k": paths.output_dir / "maps" / "usgs_ordinary_kriging_k.png",
        "map_unc": paths.output_dir / "maps" / "usgs_ordinary_kriging_uncertainty.png",
    }
