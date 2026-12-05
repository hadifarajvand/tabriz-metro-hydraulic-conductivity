from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd

from geosim.spatial_uncertainty import simulate_spatially_correlated_uncertainty, write_spatial_uncertainty_outputs


def main(root: Path) -> None:
    grid = pd.read_csv(root / "outputs" / "tables" / "ordinary_kriging_grid.csv")
    variogram = pd.read_csv(root / "outputs" / "tables" / "variogram_model_comparison.csv")
    selected = variogram.loc[variogram["selected"]].iloc[0]
    threshold = float(pd.read_csv(root / "data" / "raw" / "tabriz_21_boreholes.csv")["k_cm_s"].median())
    selected_model = str(selected["model"])
    selected_range = float(selected["range"])
    selected_sill = float(selected["sill"])
    sim = simulate_spatially_correlated_uncertainty(
        grid,
        variogram_model_name=selected_model,
        variogram_range=selected_range,
        threshold_k_cm_s=threshold,
        n_realizations=500,
        random_seed=20240623,
        predicted_log_col="pred_log_k",
        predicted_k_col="pred_k_cm_s",
        std_col="kriging_std",
    )
    outputs = write_spatial_uncertainty_outputs(
        sim["grid"],
        sim["summary"],
        root / "outputs",
        prefix="tabriz_spatial",
        title_prefix="Tabriz spatially correlated",
    )

    mc_summary = pd.read_csv(root / "outputs" / "tables" / "uncertainty_summary.csv").iloc[0]
    mc_grid = pd.read_csv(root / "outputs" / "tables" / "tabriz_uncertainty_grid.csv")
    spatial_summary = pd.read_csv(outputs["summary"]).iloc[0]
    spatial_grid = pd.read_csv(outputs["grid"])

    comparison = pd.DataFrame(
        [
            {
                "method": "monte_carlo_cell_independent",
                "number_of_realizations": int(mc_summary["n_realizations"]),
                "threshold_k_cm_s": float(mc_summary["threshold_k_cm_s"]),
                "p_exceed_gt_0_5_percent": float(mc_summary["prob_exceed_gt_0p5_pct"]),
                "p_exceed_gt_0_8_percent": float(mc_summary["prob_exceed_gt_0p8_pct"]),
                "mean_uncertainty_std": float(mc_summary["uncertainty_std_mean"]),
                "min_simulated_mean": float(mc_summary["simulated_mean_min"]),
                "max_simulated_mean": float(mc_summary["simulated_mean_max"]),
                "spatial_correlation_used": False,
                "notes": "Cell-independent Monte Carlo from kriging mean/std.",
                "p10_mean": float(mc_grid["sim_p10_k_cm_s"].mean()),
                "p50_mean": float(mc_grid["sim_p50_k_cm_s"].mean()),
                "p90_mean": float(mc_grid["sim_p90_k_cm_s"].mean()),
            },
            {
                "method": spatial_summary["method"],
                "number_of_realizations": int(spatial_summary["number_of_realizations"]),
                "threshold_k_cm_s": float(spatial_summary["threshold_k_cm_s"]),
                "p_exceed_gt_0_5_percent": float(spatial_summary["p_exceed_gt_0_5_percent"]),
                "p_exceed_gt_0_8_percent": float(spatial_summary["p_exceed_gt_0_8_percent"]),
                "mean_uncertainty_std": float(spatial_summary["mean_uncertainty_std"]),
                "min_simulated_mean": float(spatial_summary["min_simulated_mean"]),
                "max_simulated_mean": float(spatial_summary["max_simulated_mean"]),
                "spatial_correlation_used": bool(spatial_summary["spatial_correlation_used"]),
                "notes": (
                    f"{spatial_summary['notes']} Selected variogram: {selected_model} "
                    f"(range={selected_range:.3f}, sill={selected_sill:.6f})."
                ),
                "p10_mean": float(spatial_grid["sim_p10_k_cm_s"].mean()),
                "p50_mean": float(spatial_grid["sim_p50_k_cm_s"].mean()),
                "p90_mean": float(spatial_grid["sim_p90_k_cm_s"].mean()),
            },
        ]
    )
    comparison.to_csv(root / "outputs" / "tables" / "uncertainty_method_comparison.csv", index=False)

    report_path = outputs["report"]
    report_text = report_path.read_text(encoding="utf-8")
    extra = [
        "",
        "## Variogram model details",
        f"- Selected model: `{selected_model}`",
        f"- Range: `{selected_range:.3f}`",
        f"- Sill: `{selected_sill:.6f}`",
        f"- Threshold K: `{threshold:.6g}` cm/s",
        "",
        "## Quantitative comparison to cell-independent Monte Carlo",
        f"- Monte Carlo P10/P50/P90 mean values: {mc_grid['sim_p10_k_cm_s'].mean():.6g} / {mc_grid['sim_p50_k_cm_s'].mean():.6g} / {mc_grid['sim_p90_k_cm_s'].mean():.6g}",
        f"- Spatial P10/P50/P90 mean values: {spatial_grid['sim_p10_k_cm_s'].mean():.6g} / {spatial_grid['sim_p50_k_cm_s'].mean():.6g} / {spatial_grid['sim_p90_k_cm_s'].mean():.6g}",
        f"- Monte Carlo exceedance >0.5 / >0.8: {mc_summary['prob_exceed_gt_0p5_pct']:.2f}% / {mc_summary['prob_exceed_gt_0p8_pct']:.2f}%",
        f"- Spatial exceedance >0.5 / >0.8: {spatial_summary['p_exceed_gt_0_5_percent']:.2f}% / {spatial_summary['p_exceed_gt_0_8_percent']:.2f}%",
        "- The spatially correlated method is more realistic spatially because neighboring cells co-move, but it remains an approximation and not a full SGS implementation.",
    ]
    report_path.write_text(report_text + "\n".join(extra) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(ROOT)
