from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


def _gstools_model_from_variogram(model_name: str, variance: float, range_: float):
    import gstools as gs

    model_name = model_name.lower()
    if model_name == "spherical":
        len_scale = range_
        return gs.Spherical(dim=2, var=variance, len_scale=len_scale)
    if model_name == "exponential":
        len_scale = range_ / 3.0
        return gs.Exponential(dim=2, var=variance, len_scale=len_scale)
    if model_name == "gaussian":
        len_scale = range_ / 3.0
        return gs.Gaussian(dim=2, var=variance, len_scale=len_scale)
    raise ValueError(f"Unsupported variogram model: {model_name}")


def simulate_spatially_correlated_uncertainty(
    grid_df: pd.DataFrame,
    variogram_model_name: str,
    variogram_range: float,
    threshold_k_cm_s: float,
    n_realizations: int = 500,
    random_seed: int = 123,
    predicted_log_col: str = "pred_log_k",
    predicted_k_col: Optional[str] = None,
    std_col: str = "kriging_std",
) -> Dict[str, object]:
    """Approximate spatially correlated uncertainty simulation.

    This is an approximate correlated Gaussian field method. It is not a full
    SGS / conditional simulation implementation. The field preserves spatial
    continuity through a GSTools random field with the selected variogram.
    """

    grid = grid_df.copy()
    coords = grid[["easting", "northing"]].to_numpy(dtype=float)
    mean_log = grid[predicted_log_col].to_numpy(dtype=float)
    std_log = np.maximum(grid[std_col].to_numpy(dtype=float), 1e-10)

    if predicted_k_col and predicted_k_col in grid.columns:
        predicted_k = grid[predicted_k_col].to_numpy(dtype=float)
    else:
        predicted_k = np.power(10.0, mean_log)

    model = _gstools_model_from_variogram(
        variogram_model_name,
        variance=1.0,
        range_=float(variogram_range),
    )

    import gstools as gs

    sim_log_list = []
    sim_k_list = []
    rng = np.random.default_rng(random_seed)
    # Deterministic per-realization seeds keep the ensemble reproducible.
    seeds = rng.integers(0, 2**31 - 1, size=n_realizations, dtype=np.int64)
    for seed in seeds:
        srf = gs.SRF(model, seed=int(seed))
        field = np.asarray(srf(coords.T, mesh_type="unstructured"), dtype=float)
        field = field - np.mean(field)
        field_std = np.std(field, ddof=0)
        if field_std > 0:
            field = field / field_std
        sim_log = mean_log + std_log * field
        sim_k = np.power(10.0, sim_log)
        sim_log_list.append(sim_log)
        sim_k_list.append(sim_k)

    sim_log_arr = np.asarray(sim_log_list, dtype=float)
    sim_k_arr = np.asarray(sim_k_list, dtype=float)

    p10 = np.quantile(sim_k_arr, 0.10, axis=0)
    p50 = np.quantile(sim_k_arr, 0.50, axis=0)
    p90 = np.quantile(sim_k_arr, 0.90, axis=0)
    sim_mean = np.mean(sim_k_arr, axis=0)
    sim_std = np.std(sim_k_arr, axis=0, ddof=1)
    exceed_prob = np.mean(sim_k_arr > float(threshold_k_cm_s), axis=0)

    out = grid.copy()
    out["sim_p10_k_cm_s"] = p10
    out["sim_p50_k_cm_s"] = p50
    out["sim_p90_k_cm_s"] = p90
    out["sim_mean_k_cm_s"] = sim_mean
    out["sim_std_k_cm_s"] = sim_std
    out["prob_exceedance"] = exceed_prob
    out["threshold_k_cm_s"] = float(threshold_k_cm_s)
    out["method"] = "spatial_correlated_approx"

    summary = pd.DataFrame(
        [
            {
                "method": "spatial_correlated_approx",
                "number_of_realizations": int(n_realizations),
                "threshold_k_cm_s": float(threshold_k_cm_s),
                "p_exceed_gt_0_5_percent": float(np.mean(exceed_prob > 0.5) * 100.0),
                "p_exceed_gt_0_8_percent": float(np.mean(exceed_prob > 0.8) * 100.0),
                "mean_uncertainty_std": float(np.mean(sim_std)),
                "min_simulated_mean": float(np.min(sim_mean)),
                "max_simulated_mean": float(np.max(sim_mean)),
                "spatial_correlation_used": True,
                "notes": (
                    f"Approximate spatially correlated Gaussian field using GSTools {variogram_model_name} "
                    f"model; not a full SGS / conditional simulation."
                ),
                "kriging_prediction_min": float(np.min(predicted_k)),
                "kriging_prediction_mean": float(np.mean(predicted_k)),
                "kriging_prediction_max": float(np.max(predicted_k)),
                "simulated_mean_min": float(np.min(sim_mean)),
                "simulated_mean_mean": float(np.mean(sim_mean)),
                "simulated_mean_max": float(np.max(sim_mean)),
                "uncertainty_std_min": float(np.min(sim_std)),
                "uncertainty_std_mean": float(np.mean(sim_std)),
                "uncertainty_std_max": float(np.max(sim_std)),
            }
        ]
    )
    return {
        "grid": out,
        "summary": summary,
        "sim_log": sim_log_arr,
        "sim_k": sim_k_arr,
        "gstools_model": model,
    }


def write_spatial_uncertainty_outputs(
    grid_with_uncertainty: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
    prefix: str = "tabriz_spatial",
    title_prefix: Optional[str] = None,
) -> Dict[str, Path]:
    from .plotting import save_scatter_map

    title_prefix = title_prefix or prefix
    output_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = output_dir / "maps"
    tables_dir = output_dir / "tables"
    reports_dir = output_dir / "reports"
    for d in [maps_dir, tables_dir, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    grid_path = tables_dir / f"{prefix}_uncertainty_grid.csv"
    grid_with_uncertainty.to_csv(grid_path, index=False)

    summary_path = tables_dir / f"{prefix}_uncertainty_summary.csv"
    summary.to_csv(summary_path, index=False)

    save_scatter_map(
        grid_with_uncertainty,
        "sim_p10_k_cm_s",
        maps_dir / f"{prefix}_sim_p10_k_cm_s.png",
        f"{title_prefix}: P10 K",
        cmap="viridis",
    )
    save_scatter_map(
        grid_with_uncertainty,
        "sim_p50_k_cm_s",
        maps_dir / f"{prefix}_sim_p50_k_cm_s.png",
        f"{title_prefix}: P50 K",
        cmap="viridis",
    )
    save_scatter_map(
        grid_with_uncertainty,
        "sim_p90_k_cm_s",
        maps_dir / f"{prefix}_sim_p90_k_cm_s.png",
        f"{title_prefix}: P90 K",
        cmap="viridis",
    )
    save_scatter_map(
        grid_with_uncertainty,
        "sim_mean_k_cm_s",
        maps_dir / f"{prefix}_sim_mean_k_cm_s.png",
        f"{title_prefix}: mean simulated K",
        cmap="plasma",
    )
    save_scatter_map(
        grid_with_uncertainty,
        "sim_std_k_cm_s",
        maps_dir / f"{prefix}_sim_std_k_cm_s.png",
        f"{title_prefix}: simulated std",
        cmap="magma",
    )
    save_scatter_map(
        grid_with_uncertainty,
        "prob_exceedance",
        maps_dir / f"{prefix}_probability_k_exceedance.png",
        f"{title_prefix}: P(K > threshold)",
        cmap="cividis",
    )

    report_lines = [
        "# Spatially Correlated Uncertainty Simulation Report",
        "",
        "## Objective",
        "Add spatial continuity to the uncertainty ensemble so the realizations are not cell-independent.",
        "",
        "## Monte Carlo vs spatially correlated simulation",
        "- Monte Carlo uncertainty perturbs each grid cell independently using kriging mean and variance.",
        "- This method uses a spatial random field so neighboring cells move together, which is closer to geostatistical realism.",
        "",
        "## Method used",
        "- Approximate spatially correlated Gaussian field generated with GSTools.",
        "- The field is combined with kriging mean/std on the log10(K) scale.",
        "- This is explicitly not a full SGS / conditional simulation implementation.",
        "",
        "## Variogram model",
        "- The selected Tabriz variogram model is used as the spatial correlation template.",
        "",
        f"## Realizations\n- `{int(summary['number_of_realizations'].iloc[0])}`",
        f"- Threshold K: `{summary['threshold_k_cm_s'].iloc[0]:.6g}` cm/s",
        "",
        "## P10 / P50 / P90 comparison",
        "- Compared to cell-independent Monte Carlo, the spatially correlated maps should appear smoother and more geologically plausible.",
        "- The center tendency remains controlled by the kriging mean.",
        "",
        "## Probability exceedance comparison",
        "- The exceedance map preserves spatial patches rather than isolated noisy pixels.",
        "",
        "## Limitations",
        "- This is approximate spatial correlation, not SGS.",
        "- The result is conditioned only by kriging mean and variance; hard conditioning at boreholes is not enforced pointwise in the simulation field.",
        "- With only 21 boreholes, the spatial structure is still weakly constrained.",
        "",
        "## Engineering interpretation",
        "- The method is more realistic than cell-independent Monte Carlo for identifying coherent uncertainty zones.",
        "- It is better suited for risk-aware borehole placement than a purely independent pixel simulation.",
        "",
        "## Next use",
        "- Use the highest-uncertainty and mid-exceedance zones to prioritize new boreholes.",
    ]
    report_path = reports_dir / "spatial_uncertainty_simulation_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "grid": grid_path,
        "summary": summary_path,
        "report": report_path,
    }
