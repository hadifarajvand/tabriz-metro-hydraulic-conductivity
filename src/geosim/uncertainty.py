from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


def simulate_kriging_uncertainty(
    grid_df: pd.DataFrame,
    predicted_log_col: str = "pred_log_k",
    predicted_k_col: Optional[str] = None,
    std_col: str = "kriging_std",
    threshold_k_cm_s: Optional[float] = None,
    n_realizations: int = 100,
    random_seed: int = 42,
) -> Dict[str, object]:
    """Monte Carlo uncertainty simulation based on kriging mean and std.

    The simulation is performed on the log10(K) scale and then back-transformed
    to K in cm/s for summary maps and exceedance probabilities.
    """

    if threshold_k_cm_s is None:
        raise ValueError("threshold_k_cm_s must be provided.")

    grid = grid_df.copy()
    mean_log = grid[predicted_log_col].to_numpy(dtype=float)
    std_log = np.maximum(grid[std_col].to_numpy(dtype=float), 1e-10)
    rng = np.random.default_rng(random_seed)

    sim_log = rng.normal(loc=mean_log[None, :], scale=std_log[None, :], size=(n_realizations, len(grid)))
    sim_k = np.power(10.0, sim_log)

    p10 = np.quantile(sim_k, 0.10, axis=0)
    p50 = np.quantile(sim_k, 0.50, axis=0)
    p90 = np.quantile(sim_k, 0.90, axis=0)
    sim_mean = np.mean(sim_k, axis=0)
    sim_std = np.std(sim_k, axis=0, ddof=1)
    exceed_prob = np.mean(sim_k > float(threshold_k_cm_s), axis=0)

    out = grid.copy()
    out["sim_p10_k_cm_s"] = p10
    out["sim_p50_k_cm_s"] = p50
    out["sim_p90_k_cm_s"] = p90
    out["sim_mean_k_cm_s"] = sim_mean
    out["sim_std_k_cm_s"] = sim_std
    out["prob_exceedance"] = exceed_prob
    out["threshold_k_cm_s"] = float(threshold_k_cm_s)

    if predicted_k_col and predicted_k_col in grid.columns:
        predicted_k = grid[predicted_k_col].to_numpy(dtype=float)
    else:
        predicted_k = np.power(10.0, mean_log)

    summary = pd.DataFrame(
        [
            {
                "threshold_k_cm_s": float(threshold_k_cm_s),
                "n_realizations": int(n_realizations),
                "kriging_prediction_min": float(np.min(predicted_k)),
                "kriging_prediction_mean": float(np.mean(predicted_k)),
                "kriging_prediction_max": float(np.max(predicted_k)),
                "simulated_mean_min": float(np.min(sim_mean)),
                "simulated_mean_mean": float(np.mean(sim_mean)),
                "simulated_mean_max": float(np.max(sim_mean)),
                "uncertainty_std_min": float(np.min(sim_std)),
                "uncertainty_std_mean": float(np.mean(sim_std)),
                "uncertainty_std_max": float(np.max(sim_std)),
                "prob_exceed_gt_0p5_pct": float(np.mean(exceed_prob > 0.5) * 100.0),
                "prob_exceed_gt_0p8_pct": float(np.mean(exceed_prob > 0.8) * 100.0),
            }
        ]
    )
    return {
        "grid": out,
        "summary": summary,
        "sim_log": sim_log,
        "sim_k": sim_k,
    }


def write_uncertainty_outputs(
    grid_with_uncertainty: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
    prefix: str,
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
    summary_path = tables_dir / "uncertainty_summary.csv"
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
        "# Uncertainty Simulation Report",
        "",
        "## Objective",
        "Shift from a single best-estimate map to a probabilistic characterization of hydraulic conductivity.",
        "",
        "## Why mean-only maps are insufficient",
        "- The kriging mean does not describe spatial risk or decision uncertainty.",
        "- Two locations with the same mean can have very different spread and exceedance probability.",
        "",
        "## Method",
        "- Monte Carlo simulation on the log10(K) kriging mean and standard deviation.",
        "- Back-transformed each realization to K in cm/s.",
        "- P10/P50/P90, simulated mean, simulated standard deviation, and exceedance probability were derived from the ensemble.",
        "",
        f"## Realizations\n- `{int(summary['n_realizations'].iloc[0])}`",
        f"- Threshold K: `{summary['threshold_k_cm_s'].iloc[0]:.6g}` cm/s",
        "",
        "## Interpretation",
        "- P10/P50/P90 summarize lower, median, and upper plausible conductivity values.",
        "- Exceedance probability highlights zones where K is likely above the chosen threshold.",
        "- High simulated standard deviation indicates areas where the model is least certain.",
        "",
        "## Limitations",
        "- Only 21 boreholes are available for Tabriz, so uncertainty is conditioned on a sparse dataset.",
        "- The simulation is Monte Carlo conditional on kriging mean and variance, not a full sequential Gaussian simulation.",
        "- The chosen threshold is a workflow test value, not a design criterion.",
        "",
        "## Suggested high-uncertainty zones",
        "- Use the exceedance and std maps to prioritize new boreholes in areas where probability is near 0.5 and spatial spread is largest.",
    ]
    report_path = reports_dir / f"{prefix}_uncertainty_simulation_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "grid": grid_path,
        "summary": summary_path,
        "report": report_path,
    }
