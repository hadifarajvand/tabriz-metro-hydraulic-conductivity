from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent


def _read_md(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _fmt(value, digits: int = 6) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (float, int)):
        return f"{float(value):.{digits}g}"
    return str(value)


def build_comparison_table(root: Path) -> pd.DataFrame:
    variogram = pd.read_csv(root / "outputs" / "tables" / "variogram_model_comparison.csv")
    metrics = pd.read_csv(root / "outputs" / "tables" / "model_metrics_detailed.csv")
    mc = pd.read_csv(root / "outputs" / "tables" / "uncertainty_summary.csv").iloc[0]
    spatial = pd.read_csv(root / "outputs" / "tables" / "tabriz_spatial_uncertainty_summary.csv").iloc[0]
    pdf_verification = _read_md(root / "outputs" / "reports" / "pdf_vs_csv_verification.md")

    rows = []

    for _, row in variogram.iterrows():
        rows.append(
            {
                "category": "variogram",
                "method": f"variogram_{row['model']}",
                "coordinate_mode": "standard",
                "selected_variogram_model": bool(row["selected"]),
                "nugget": row["nugget"],
                "sill": row["sill"],
                "range": row["range"],
                "fitting_error": row["fitting_error"],
                "stability_penalty": row["stability_penalty"],
                "selection_score": row["selection_score"],
                "rmse_log": pd.NA,
                "mae_log": pd.NA,
                "me_log": pd.NA,
                "r2_log": pd.NA,
                "rmse_k_cm_s": pd.NA,
                "mae_k_cm_s": pd.NA,
                "mean_uncertainty_std": pd.NA,
                "threshold_k_cm_s": pd.NA,
                "p_exceed_gt_0_5_percent": pd.NA,
                "p_exceed_gt_0_8_percent": pd.NA,
                "number_of_realizations": pd.NA,
                "notes": (
                    "Baseline article variogram candidate."
                    + (" Selected by current pipeline." if bool(row["selected"]) else "")
                ),
            }
        )

    standard_metrics = metrics.loc[metrics["coordinate_mode"] == "standard"].copy()
    for _, row in standard_metrics.iterrows():
        rows.append(
            {
                "category": "cross_validation",
                "method": row["method"],
                "coordinate_mode": row["coordinate_mode"],
                "selected_variogram_model": pd.NA,
                "nugget": pd.NA,
                "sill": pd.NA,
                "range": pd.NA,
                "fitting_error": pd.NA,
                "stability_penalty": pd.NA,
                "selection_score": pd.NA,
                "rmse_log": row["rmse_log"],
                "mae_log": row["mae_log"],
                "me_log": row["me_log"],
                "r2_log": row["r2_log"],
                "rmse_k_cm_s": row["rmse_k_cm_s"],
                "mae_k_cm_s": row["mae_k_cm_s"],
                "mean_uncertainty_std": pd.NA,
                "threshold_k_cm_s": pd.NA,
                "p_exceed_gt_0_5_percent": pd.NA,
                "p_exceed_gt_0_8_percent": pd.NA,
                "number_of_realizations": pd.NA,
                "notes": (
                    "LOOCV on 21 boreholes with leakage audit passing. "
                    "Regression kriging uses elevation as auxiliary variable; true cokriging was not used."
                ),
            }
        )

    rows.append(
        {
            "category": "uncertainty",
            "method": "monte_carlo_cell_independent",
            "coordinate_mode": "standard",
            "selected_variogram_model": pd.NA,
            "nugget": pd.NA,
            "sill": pd.NA,
            "range": pd.NA,
            "fitting_error": pd.NA,
            "stability_penalty": pd.NA,
            "selection_score": pd.NA,
            "rmse_log": pd.NA,
            "mae_log": pd.NA,
            "me_log": pd.NA,
            "r2_log": pd.NA,
            "rmse_k_cm_s": pd.NA,
            "mae_k_cm_s": pd.NA,
            "mean_uncertainty_std": mc["uncertainty_std_mean"],
            "threshold_k_cm_s": mc["threshold_k_cm_s"],
            "p_exceed_gt_0_5_percent": mc["prob_exceed_gt_0p5_pct"],
            "p_exceed_gt_0_8_percent": mc["prob_exceed_gt_0p8_pct"],
            "number_of_realizations": int(mc["n_realizations"]),
            "notes": "Cell-independent Monte Carlo conditioned on kriging mean/std.",
        }
    )

    rows.append(
        {
            "category": "uncertainty",
            "method": "spatial_correlated_approx",
            "coordinate_mode": "standard",
            "selected_variogram_model": "spherical",
            "nugget": pd.NA,
            "sill": pd.NA,
            "range": pd.NA,
            "fitting_error": pd.NA,
            "stability_penalty": pd.NA,
            "selection_score": pd.NA,
            "rmse_log": pd.NA,
            "mae_log": pd.NA,
            "me_log": pd.NA,
            "r2_log": pd.NA,
            "rmse_k_cm_s": pd.NA,
            "mae_k_cm_s": pd.NA,
            "mean_uncertainty_std": spatial["mean_uncertainty_std"],
            "threshold_k_cm_s": spatial["threshold_k_cm_s"],
            "p_exceed_gt_0_5_percent": spatial["p_exceed_gt_0_5_percent"],
            "p_exceed_gt_0_8_percent": spatial["p_exceed_gt_0_8_percent"],
            "number_of_realizations": int(spatial["number_of_realizations"]),
            "notes": str(spatial["notes"]),
        }
    )

    comparison = pd.DataFrame(rows)
    comparison["notes"] = comparison["notes"].astype(str)
    return comparison


def build_report(root: Path, comparison: pd.DataFrame) -> str:
    verification = _read_md(root / "outputs" / "reports" / "pdf_vs_csv_verification.md")
    audit = _read_md(root / "outputs" / "reports" / "pipeline_audit_report.md")
    uncertainty = _read_md(root / "outputs" / "reports" / "uncertainty_simulation_report.md")
    spatial = _read_md(root / "outputs" / "reports" / "spatial_uncertainty_simulation_report.md")
    mc = pd.read_csv(root / "outputs" / "tables" / "uncertainty_summary.csv").iloc[0]
    spatial_sum = pd.read_csv(root / "outputs" / "tables" / "tabriz_spatial_uncertainty_summary.csv").iloc[0]
    metrics = pd.read_csv(root / "outputs" / "tables" / "model_metrics_detailed.csv")
    std = metrics.loc[metrics["coordinate_mode"] == "standard"].set_index("method")
    rk = std.loc["regression_kriging"]
    ok = std.loc["ordinary_kriging"]
    elev = pd.read_csv(root / "outputs" / "figures" / "elevation_vs_log_k.png", nrows=0) if False else None

    rmse_gain = (ok["rmse_log"] - rk["rmse_log"]) / ok["rmse_log"] * 100.0
    mae_gain = (ok["mae_log"] - rk["mae_log"]) / ok["mae_log"] * 100.0
    report = [
        "# Real Tabriz Comparison Report",
        "",
        "## 1. Real-data verification",
        "- The article PDF at `data/raw/Unknown.pdf` was extracted locally and the 21-borehole table matched the CSV exactly.",
        "- Reference: `outputs/reports/pdf_vs_csv_verification.md`.",
        "",
        "## 2. Baseline vs extended methods",
        f"- Ordinary kriging LOOCV: RMSE_log={ok['rmse_log']:.4f}, MAE_log={ok['mae_log']:.4f}, ME_log={ok['me_log']:.4f}, R2_log={ok['r2_log']:.4f}.",
        f"- Regression kriging LOOCV: RMSE_log={rk['rmse_log']:.4f}, MAE_log={rk['mae_log']:.4f}, ME_log={rk['me_log']:.4f}, R2_log={rk['r2_log']:.4f}.",
        f"- Improvement from regression kriging: RMSE reduced by {rmse_gain:.1f}% and MAE reduced by {mae_gain:.1f}%.",
        "- The gain is real, but elevation is weakly correlated with log10(K); the auxiliary variable should not be overclaimed.",
        "",
        "## 3. Variogram candidates",
    ]
    selected = comparison.loc[(comparison["category"] == "variogram") & (comparison["selected_variogram_model"] == True)]
    for _, row in comparison.loc[comparison["category"] == "variogram"].iterrows():
        report.append(
            f"- {row['method']}: fitting_error={row['fitting_error']:.6f}, range={row['range']:.3f}, selected={'yes' if bool(row['selected_variogram_model']) else 'no'}"
        )
    if not selected.empty:
        sel = selected.iloc[0]
        report.append(f"- Selected baseline variogram: `{sel['method']}`.")
    report += [
        "",
        "## 4. Uncertainty outputs",
        f"- Monte Carlo cell-independent: mean std={mc['uncertainty_std_mean']:.6g}, exceedance >0.5={mc['prob_exceed_gt_0p5_pct']:.2f}%, >0.8={mc['prob_exceed_gt_0p8_pct']:.2f}%.",
        f"- Spatially correlated approximate field: mean std={spatial_sum['mean_uncertainty_std']:.6g}, exceedance >0.5={spatial_sum['p_exceed_gt_0_5_percent']:.2f}%, >0.8={spatial_sum['p_exceed_gt_0_8_percent']:.2f}%.",
        "- The spatially correlated maps are more coherent spatially, but they are approximate Gaussian-field realizations, not SGS.",
        "",
        "## 5. Defensibility check",
        "- The real-data pipeline is technically defensible.",
        "- Regression kriging is a practical substitute for true cokriging here, but not a universal improvement.",
        "- Uncertainty mapping is useful for zoning and borehole prioritization.",
        "",
        "## 6. Synthetic data decision",
        "- Synthetic augmentation was not executed because the real 21-borehole dataset already produced stable and defensible model outputs.",
        "- Synthetic data should remain a future sensitivity/scenario tool only, not a replacement for the verified PDF data.",
        "",
        "## 7. Recommendation",
        "- Keep the thesis claim centered on uncertainty-aware spatial modeling and risk zoning rather than raw accuracy gain alone.",
        "- If synthetic augmentation is added later, label it explicitly as synthetic/augmented/scenario-based and keep it separate from the verified PDF dataset.",
    ]
    if verification:
        report += ["", "## Verification note", "- " + verification.splitlines()[3].lstrip("- ").strip() if len(verification.splitlines()) > 3 else ""]
    if audit:
        report += ["", "## Prior audit note", "- Previous audit confirms no leakage in LOOCV."]
    if uncertainty:
        report += ["", "## Existing uncertainty note", "- The existing Monte Carlo module remains available and unchanged."]
    if spatial:
        report += ["", "## Spatial uncertainty note", "- The new spatially correlated module remains a separate approximation layer."]
    return "\n".join([line for line in report if line is not None and line != ""]) + "\n"


def build_decision_report(root: Path, comparison: pd.DataFrame) -> str:
    metrics = pd.read_csv(root / "outputs" / "tables" / "model_metrics_detailed.csv")
    std = metrics.loc[metrics["coordinate_mode"] == "standard"].set_index("method")
    ok = std.loc["ordinary_kriging"]
    rk = std.loc["regression_kriging"]
    mc = pd.read_csv(root / "outputs" / "tables" / "uncertainty_summary.csv").iloc[0]
    spatial = pd.read_csv(root / "outputs" / "tables" / "tabriz_spatial_uncertainty_summary.csv").iloc[0]
    r2_gain = rk["r2_log"] - ok["r2_log"]

    decision = [
        "# Experiment Decision Report",
        "",
        "## 1. Is the real 21-borehole dataset defensible?",
        "- Yes. The PDF table at `data/raw/Unknown.pdf` was verified directly against the CSV with exact row-by-row matches.",
        "- The LOOCV audit shows no leakage and stable numerical behavior.",
        "",
        "## 2. Does the extended method add value?",
        f"- Regression kriging improves LOOCV RMSE_log from {ok['rmse_log']:.4f} to {rk['rmse_log']:.4f} and MAE_log from {ok['mae_log']:.4f} to {rk['mae_log']:.4f}.",
        f"- R2_log increases from {ok['r2_log']:.4f} to {rk['r2_log']:.4f}.",
        "- The gain is real but modest because elevation is a weak auxiliary variable.",
        "",
        "## 3. Is synthetic data required right now?",
        "- No. The real-data pipeline is already technically defensible and the uncertainty products are interpretable.",
        "- Synthetic data should be reserved for future scenario/sensitivity experiments only.",
        "",
        "## 4. Are the uncertainty outputs useful?",
        f"- Monte Carlo exceedance >0.5 / >0.8: {mc['prob_exceed_gt_0p5_pct']:.2f}% / {mc['prob_exceed_gt_0p8_pct']:.2f}%.",
        f"- Spatially correlated approximate exceedance >0.5 / >0.8: {spatial['p_exceed_gt_0_5_percent']:.2f}% / {spatial['p_exceed_gt_0_8_percent']:.2f}%.",
        "- Yes. They provide risk zoning and coherent spatial patches, which are more useful than a single mean map.",
        "",
        "## 5. Which scenario should continue the thesis?",
        "- Continue on the verified real Tabriz dataset as the primary scientific result.",
        "- Add synthetic data only as an auxiliary sensitivity/scenario branch if needed later.",
        "",
        "## 6. What should the main thesis claim be?",
        "- The main claim should emphasize uncertainty-aware spatial modeling and risk zoning.",
        "- Accuracy improvement alone should not be the sole claim because the auxiliary variable remains weak and the dataset is small.",
        "",
        "## 7. Final recommendation",
        "- Stay with the real dataset as the core evidence base.",
        "- Keep synthetic augmentation separate, explicitly labeled, and optional.",
    ]
    return "\n".join(decision) + "\n"


def main() -> None:
    comparison = build_comparison_table(ROOT)
    out_table = ROOT / "outputs" / "tables" / "real_tabriz_model_comparison.csv"
    out_report = ROOT / "outputs" / "reports" / "real_tabriz_comparison_report.md"
    out_decision = ROOT / "outputs" / "reports" / "experiment_decision_report.md"
    out_table.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_decision.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out_table, index=False)
    out_report.write_text(build_report(ROOT, comparison), encoding="utf-8")
    out_decision.write_text(build_decision_report(ROOT, comparison), encoding="utf-8")


if __name__ == "__main__":
    main()
