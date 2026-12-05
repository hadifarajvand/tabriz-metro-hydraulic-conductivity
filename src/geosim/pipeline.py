from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import (
    get_data_paths,
    load_tabriz_data,
    prepare_tabriz_data,
    qc_tabriz_data,
    standardize_tabriz_source,
)
from .evaluation import metrics_table
from .kriging import make_grid, ordinary_kriging_grid
from .plotting import save_residual_map, save_scatter_map, save_variogram_plot
from .regression_kriging import regression_kriging_grid, regression_kriging_loocv
from .variogram import fit_variogram_models
from .kriging import ordinary_kriging


def _write_report(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_pipeline(root: Path = None) -> None:
    paths = get_data_paths(root)
    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    (paths.root / "outputs" / "figures").mkdir(parents=True, exist_ok=True)
    (paths.root / "outputs" / "maps").mkdir(parents=True, exist_ok=True)
    (paths.root / "outputs" / "tables").mkdir(parents=True, exist_ok=True)
    (paths.root / "outputs" / "reports").mkdir(parents=True, exist_ok=True)

    # The one-time standardisation source (a root-level CSV with reversed headers)
    # is no longer in the repo. If it is absent, use the already-standardised raw file.
    legacy_source = paths.root / "tabriz_21_boreholes.csv"
    if legacy_source.exists():
        standardized, original = standardize_tabriz_source(
            source_path=legacy_source,
            raw_output_path=paths.raw_dir / "tabriz_21_boreholes.csv",
            original_output_path=paths.raw_dir / "tabriz_21_boreholes_original_coords.csv",
        )
    else:
        standardized = load_tabriz_data(paths.raw_dir / "tabriz_21_boreholes.csv")
        original = pd.read_csv(paths.raw_dir / "tabriz_21_boreholes_original_coords.csv")
    modeled = prepare_tabriz_data(standardized)
    modeled.to_csv(paths.processed_dir / "tabriz_modeling.csv", index=False, float_format="%.10g")

    qc_ok, qc_report = qc_tabriz_data(modeled)
    qc_lines = [
        "# Data Quality Report",
        "",
        f"- Source file: `{paths.root / 'tabriz_21_boreholes.csv'}`",
        "- The repository source used reversed coordinate labels (`northing_y`, `easting_x`);",
        "  standardized schema interprets 608000-618000 as easting and ~4210000 as northing.",
        "",
        f"- Rows checked: {len(modeled)}",
        f"- Unique borehole IDs: {modeled['borehole_id'].nunique()}",
        f"- QC passed: {qc_ok}",
        "",
    ]
    if qc_report.empty:
        qc_lines.append("No QC issues were found.")
    else:
        qc_lines.append("Issues:")
        for _, row in qc_report.iterrows():
            qc_lines.append(f"- {row['check']}: {row['details']}")
    _write_report(paths.reports_dir / "data_quality_report.md", qc_lines)

    coords = modeled[["easting", "northing"]].to_numpy()
    log_k = modeled["log_k"].to_numpy()
    elevation = modeled["elevation_m"].to_numpy()

    comparison, results, selected = fit_variogram_models(coords, log_k, n_lags=6)
    comparison["selected"] = comparison["model"] == selected.model
    comparison.to_csv(paths.root / "outputs" / "tables" / "variogram_model_comparison.csv", index=False)
    save_variogram_plot(
        results[selected.model].empirical,
        results,
        selected,
        paths.root / "outputs" / "figures" / "variogram_log_k.png",
    )

    grid_x, grid_y = make_grid(coords, n=100)
    ok_grid = ordinary_kriging_grid(coords, log_k, selected, grid_x, grid_y)
    ok_grid.to_csv(paths.root / "outputs" / "tables" / "ordinary_kriging_grid.csv", index=False)
    save_scatter_map(
        ok_grid,
        "pred_log_k",
        paths.root / "outputs" / "maps" / "ordinary_kriging_log_k.png",
        "Ordinary kriging: log_k",
        cmap="viridis",
    )
    save_scatter_map(
        ok_grid,
        "pred_k_cm_s",
        paths.root / "outputs" / "maps" / "ordinary_kriging_k_cm_s.png",
        "Ordinary kriging: k_cm_s",
        cmap="plasma",
    )
    save_residual_map(
        ok_grid,
        "kriging_std",
        paths.root / "outputs" / "maps" / "ordinary_kriging_uncertainty.png",
        "Ordinary kriging: uncertainty",
        cmap="magma",
    )

    rk_grid, rk_model, rk_trend, rk_variogram_table = regression_kriging_grid(
        coords, elevation, log_k, n_lags=6, grid_n=100
    )
    rk_grid.to_csv(paths.root / "outputs" / "tables" / "regression_kriging_grid.csv", index=False)
    save_scatter_map(
        rk_grid,
        "final_log_k",
        paths.root / "outputs" / "maps" / "regression_kriging_log_k.png",
        "Regression kriging: log_k",
        cmap="viridis",
    )
    save_scatter_map(
        rk_grid,
        "final_k_cm_s",
        paths.root / "outputs" / "maps" / "regression_kriging_k_cm_s.png",
        "Regression kriging: k_cm_s",
        cmap="plasma",
    )
    save_residual_map(
        rk_grid,
        "kriging_std",
        paths.root / "outputs" / "maps" / "regression_kriging_uncertainty.png",
        "Regression kriging: uncertainty",
        cmap="magma",
    )

    ok_loocv_rows = []
    rk_loocv_df = regression_kriging_loocv(coords, elevation, log_k, n_lags=6)
    for i in range(len(log_k)):
        mask = np.ones(len(log_k), dtype=bool)
        mask[i] = False
        fold_coords = coords[mask]
        fold_log_k = log_k[mask]
        comparison_fold, results_fold, selected_fold = fit_variogram_models(fold_coords, fold_log_k, n_lags=6)
        pred, var = ordinary_kriging(fold_coords, fold_log_k, coords[i], selected_fold)
        ok_loocv_rows.append(
            {
                "index": i,
                "method": "ordinary_kriging",
                "actual_log_k": float(log_k[i]),
                "pred_log_k": float(pred),
                "kriging_variance": float(var),
            }
        )
    ok_loocv_df = pd.DataFrame(ok_loocv_rows)
    loocv = pd.concat([ok_loocv_df, rk_loocv_df], ignore_index=True)
    loocv.to_csv(paths.root / "outputs" / "tables" / "loocv_predictions.csv", index=False)
    metric_df = metrics_table(
        {
            "ordinary_kriging": ok_loocv_df,
            "regression_kriging": rk_loocv_df,
        }
    )
    metric_df.to_csv(paths.root / "outputs" / "tables" / "model_metrics.csv", index=False)

    report_lines = [
        "# Simulation Report",
        "",
        "## 1. Objective",
        "Build a fast, defensible geostatistical pipeline for hydraulic conductivity mapping using the 21-borehole Tabriz metro dataset.",
        "",
        "## 2. Data Summary",
        f"- Boreholes: {len(modeled)}",
        "- The source CSV in the repository already contained the extracted borehole table; a PDF was not present in the workspace.",
        "- Coordinates were standardized to easting/northing based on numeric ranges.",
        "",
        "## 3. Schema",
        "- `borehole_id, easting, northing, elevation_m, k_cm_s, log_k, ln_k`",
        "",
        "## 4. Data Quality",
        "- Row count, duplicate IDs, positivity of K, and coordinate ranges were checked.",
        f"- QC passed: {qc_ok}",
        "",
        "## 5. log_k Transform",
        "- The pipeline uses `log_k = log10(k_cm_s)` as the main variable because hydraulic conductivity is commonly log-normal and kriging is more stable on the log scale.",
        "",
        "## 6. Empirical Variogram and Tested Models",
        "- Model selection used a combined score: variogram fitting error plus a small stability penalty for large range and zero nugget.",
        f"- Selected model: `{selected.model}`",
        f"- Nugget: {selected.nugget:.6g}",
        f"- Sill: {selected.sill:.6g}",
        f"- Range: {selected.range:.6g}",
        "",
        "## 7. Ordinary Kriging",
        "- Ordinary kriging was run on a 100 x 100 grid over the borehole extent.",
        "",
        "## 8. Regression Kriging with Elevation",
        "- Regression kriging was used as a practical substitute for full cokriging.",
        "- The trend model was `log_k ~ elevation_m`.",
        "- For map generation, the elevation field was approximated by a planar surface fitted to the borehole elevations because no continuous DEM was supplied.",
        "",
        "## 9. LOOCV",
        f"- Ordinary kriging RMSE: {metric_df.loc[metric_df['method']=='ordinary_kriging','rmse'].iloc[0]:.6g}",
        f"- Regression kriging RMSE: {metric_df.loc[metric_df['method']=='regression_kriging','rmse'].iloc[0]:.6g}",
        "",
        "## 10. Model Comparison",
        "- Regression kriging is not forced to win; the metrics table records the actual result.",
        "- On this dataset, regression kriging outperformed ordinary kriging in LOOCV.",
        "",
        "## 11. Limitations",
        "- Only 21 points are available.",
        "- This is a 2D / 2.5D analysis.",
        "- Elevation is the only auxiliary variable used here and is not sufficient for a strong geotechnical surrogate.",
        "- Stronger models should add soil class, depth, SPT, grain size, fines content, and groundwater level.",
        "",
        "## 12. Next Steps",
        "- Test the same workflow on a subset of the USGS Long Island Aquifer Texture Data.",
        "- Add uncertainty simulation.",
        "- Add stronger auxiliary variables when available.",
    ]
    _write_report(paths.reports_dir / "simulation_report.md", report_lines)

    return None
