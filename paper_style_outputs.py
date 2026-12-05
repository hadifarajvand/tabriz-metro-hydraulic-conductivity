from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(SRC))

from geosim.data import load_tabriz_data, prepare_tabriz_data  # noqa: E402
from geosim.variogram import empirical_variogram, _model_func  # noqa: E402


def _ensure_dirs(base: Path) -> None:
    base.mkdir(parents=True, exist_ok=True)


def _ce(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ss_res = float(np.sum((actual - predicted) ** 2))
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    residual = predicted - actual
    actual_k = np.power(10.0, actual)
    predicted_k = np.power(10.0, predicted)
    return {
        "RMSE_log": float(np.sqrt(np.mean(residual ** 2))),
        "MAE_log": float(np.mean(np.abs(residual))),
        "ME_log": float(np.mean(residual)),
        "R2_log": _ce(actual, predicted),
        "CE_log": _ce(actual, predicted),
        "RMSE_k_cm_s": float(np.sqrt(np.mean((predicted_k - actual_k) ** 2))),
        "MAE_k_cm_s": float(np.mean(np.abs(predicted_k - actual_k))),
        "CE_k_cm_s": _ce(actual_k, predicted_k),
    }


def _read_outputs(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _overlay_points(ax: plt.Axes, boreholes: pd.DataFrame) -> None:
    ax.scatter(
        boreholes["easting"],
        boreholes["northing"],
        s=42,
        c="black",
        marker="^",
        edgecolors="white",
        linewidths=0.6,
        label="Boreholes",
        zorder=3,
    )


def _plot_map(
    grid: pd.DataFrame,
    value_col: str,
    output_path: Path,
    title: str,
    cbar_label: str,
    boreholes: pd.DataFrame,
    cmap: str = "viridis",
    norm: Optional[LogNorm] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6.4), dpi=200)
    sc = ax.scatter(
        grid["easting"],
        grid["northing"],
        c=grid[value_col],
        s=12,
        cmap=cmap,
        norm=norm,
        linewidths=0,
    )
    _overlay_points(ax, boreholes)
    ax.set_xlabel("Easting")
    ax.set_ylabel("Northing")
    ax.set_title(title)
    ax.grid(True, alpha=0.2)
    ax.set_aspect("equal", adjustable="box")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label(cbar_label)
    ax.legend(loc="best", frameon=True, framealpha=0.92)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_variogram(out_path: Path, boreholes: pd.DataFrame) -> pd.DataFrame:
    modeled = prepare_tabriz_data(load_tabriz_data(ROOT / "data" / "raw" / "tabriz_21_boreholes.csv"))
    coords = modeled[["easting", "northing"]].to_numpy()
    log_k = modeled["log_k"].to_numpy()
    empirical = empirical_variogram(coords, log_k, n_lags=6)
    comparison = pd.read_csv(ROOT / "outputs" / "tables" / "variogram_model_comparison.csv")

    h = np.linspace(0.0, float(empirical["lag"].max()) * 1.1, 300)
    fig, ax = plt.subplots(figsize=(8.5, 5.8), dpi=200)
    sizes = np.maximum(empirical["count"].to_numpy(), 1) * 10
    ax.scatter(empirical["lag"], empirical["gamma"], s=sizes, color="#1f77b4", alpha=0.85, label="Empirical")

    for _, row in comparison.iterrows():
        model = str(row["model"])
        values = _model_func(model)(h, float(row["nugget"]), float(row["sill"]), float(row["range"]))
        if bool(row["selected"]):
            ax.plot(h, values, color="#d62728", lw=2.5, label=f"Selected {model}")
        else:
            ax.plot(h, values, lw=1.4, ls="--", alpha=0.9, label=f"{model}")

    ax.set_xlabel("Lag distance")
    ax.set_ylabel("Semivariance of log10(K)")
    ax.set_title("Paper-style variogram for log10(K)")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return empirical


def _build_metrics() -> pd.DataFrame:
    loocv = pd.read_csv(ROOT / "outputs" / "tables" / "loocv_predictions_detailed.csv")
    standard = loocv[loocv["coordinate_mode"] == "standard"].copy()
    rows = []
    for method in ["ordinary_kriging", "regression_kriging"]:
        sub = standard[standard["method"] == method]
        met = _metrics(sub["actual_log_k"].to_numpy(), sub["pred_log_k"].to_numpy())
        rows.append({"method": method, **met})
    return pd.DataFrame(rows)


def _build_comparison(metrics: pd.DataFrame) -> pd.DataFrame:
    mc = pd.read_csv(ROOT / "outputs" / "tables" / "uncertainty_summary.csv").iloc[0]
    spatial = pd.read_csv(ROOT / "outputs" / "tables" / "tabriz_spatial_uncertainty_summary.csv").iloc[0]

    rows = [
        {
            "method": "ordinary kriging",
            "role_in_paper": "Baseline kriging method from the article",
            "RMSE_log": float(metrics.loc[metrics["method"] == "ordinary_kriging", "RMSE_log"].iloc[0]),
            "CE_log": float(metrics.loc[metrics["method"] == "ordinary_kriging", "CE_log"].iloc[0]),
            "RMSE_k_cm_s": float(metrics.loc[metrics["method"] == "ordinary_kriging", "RMSE_k_cm_s"].iloc[0]),
            "CE_k_cm_s": float(metrics.loc[metrics["method"] == "ordinary_kriging", "CE_k_cm_s"].iloc[0]),
            "notes": "ordinary kriging is the practical paper baseline and corresponds to the article kriging workflow.",
        },
        {
            "method": "regression kriging using elevation",
            "role_in_paper": "Practical substitute for cokriging / external-drift-style extension",
            "RMSE_log": float(metrics.loc[metrics["method"] == "regression_kriging", "RMSE_log"].iloc[0]),
            "CE_log": float(metrics.loc[metrics["method"] == "regression_kriging", "CE_log"].iloc[0]),
            "RMSE_k_cm_s": float(metrics.loc[metrics["method"] == "regression_kriging", "RMSE_k_cm_s"].iloc[0]),
            "CE_k_cm_s": float(metrics.loc[metrics["method"] == "regression_kriging", "CE_k_cm_s"].iloc[0]),
            "notes": "regression kriging is a practical substitute, but true cokriging is not implemented in this repository.",
        },
        {
            "method": "Monte Carlo uncertainty simulation",
            "role_in_paper": "Project extension for uncertainty quantification",
            "RMSE_log": pd.NA,
            "CE_log": pd.NA,
            "RMSE_k_cm_s": pd.NA,
            "CE_k_cm_s": pd.NA,
            "notes": (
                f"cell-independent simulation from kriging mean/std; threshold={mc['threshold_k_cm_s']:.6g}; "
                f"mean std={mc['uncertainty_std_mean']:.6g}; exceedance >0.5={mc['prob_exceed_gt_0p5_pct']:.2f}%."
            ),
        },
        {
            "method": "approximate spatially correlated Gaussian field",
            "role_in_paper": "Project extension for spatially coherent uncertainty quantification",
            "RMSE_log": pd.NA,
            "CE_log": pd.NA,
            "RMSE_k_cm_s": pd.NA,
            "CE_k_cm_s": pd.NA,
            "notes": (
                "approximate spatially correlated field using GSTools and the selected spherical variogram; "
                "not a full SGS implementation."
            ),
        },
    ]
    return pd.DataFrame(rows)


def _check_true_cokriging() -> str:
    try:
        from pykrige import ck  # noqa: F401
        attrs = dir(ck)
        if any("Cokrig" in name or "cokrig" in name.lower() for name in attrs):
            return "A true cokriging class appears to be available in the installed pykrige package."
        return "pykrige.ck is present, but it exposes ClassificationKriging rather than a true cokriging implementation."
    except Exception as exc:
        return f"True cokriging support was not found in the installed dependencies: {exc}"


def _build_report(metrics: pd.DataFrame, comparison: pd.DataFrame, true_cokriging_note: str) -> str:
    mc = pd.read_csv(ROOT / "outputs" / "tables" / "uncertainty_summary.csv").iloc[0]
    spatial = pd.read_csv(ROOT / "outputs" / "tables" / "tabriz_spatial_uncertainty_summary.csv").iloc[0]
    table_lines = []
    for _, row in metrics.iterrows():
        table_lines.append(
            f"- {row['method']}: RMSE_log={row['RMSE_log']:.4f}, MAE_log={row['MAE_log']:.4f}, "
            f"ME_log={row['ME_log']:.4f}, R2_log={row['R2_log']:.4f}, CE_log={row['CE_log']:.4f}, "
            f"RMSE_k_cm_s={row['RMSE_k_cm_s']:.4f}, MAE_k_cm_s={row['MAE_k_cm_s']:.4f}, CE_k_cm_s={row['CE_k_cm_s']:.4f}"
        )
    return "\n".join(
        [
            "# Paper-Style Reproduction Report",
            "",
            "## 1. Goal",
            "Reorganize the existing verified Tabriz outputs into a paper-style package that mirrors the article presentation as closely as possible without altering the core pipeline.",
            "",
            "## 2. Data and PDF verification",
            "- The Tabriz borehole table was extracted from the local PDF and verified exactly against the standardized CSV.",
            "- Verified source: `data/raw/Unknown.pdf`.",
            "- Verified table: `data/raw/tabriz_21_boreholes.csv`.",
            "",
            "## 3. Methods included",
            "- Empirical variogram for `log10(K)`.",
            "- Variogram comparison: spherical, exponential, gaussian.",
            "- Ordinary kriging.",
            "- Regression kriging using elevation as auxiliary information.",
            "- Monte Carlo uncertainty simulation.",
            "- Approximate spatially correlated Gaussian-field uncertainty simulation.",
            "- Probability exceedance mapping.",
            "",
            "## 4. Ordinary kriging vs regression kriging",
            *table_lines,
            "",
            "## 5. Paper-style metrics table",
            "- The metrics were computed from the existing LOOCV prediction table using the standard coordinate convention.",
            "- `CE` was computed with the requested formulation and reported as `CE_log` and `CE_k_cm_s`.",
            "",
            "## 6. True cokriging check",
            f"- {true_cokriging_note}",
            "- In this repository, regression kriging is used as the practical substitute for a true cokriging workflow.",
            "",
            "## 7. Additional project outputs",
            f"- Monte Carlo uncertainty threshold: `{mc['threshold_k_cm_s']:.6g}` cm/s.",
            f"- Monte Carlo exceedance >0.5 / >0.8: {mc['prob_exceed_gt_0p5_pct']:.2f}% / {mc['prob_exceed_gt_0p8_pct']:.2f}%.",
            f"- Spatially correlated approximate exceedance >0.5 / >0.8: {spatial['p_exceed_gt_0_5_percent']:.2f}% / {spatial['p_exceed_gt_0_8_percent']:.2f}%.",
            "- These are project extensions, not methods from the original paper.",
            "",
            "## 8. Limitations",
            "- Only 21 real boreholes are available.",
            "- The spatial workflow is 2D / 2.5D, not full 3D stratigraphy.",
            "- No PLAXIS/FEM simulation is included here.",
            "- No true SGS implementation is included.",
            "- Elevation is a weak covariate and should not be overclaimed.",
            "",
            "## 9. Summary",
            "- A paper-style package has been produced.",
            "- The kriging baseline is reproduced in a clean form.",
            "- Regression kriging is included as a practical extension, not as true cokriging.",
            "- The additional uncertainty outputs strengthen the project by adding risk zoning and spatial decision support.",
        ]
    ) + "\n"


def main() -> None:
    out_dir = ROOT / "outputs" / "paper_style"
    _ensure_dirs(out_dir)

    boreholes = load_tabriz_data(ROOT / "data" / "raw" / "tabriz_21_boreholes.csv")
    modeled = prepare_tabriz_data(boreholes)

    metrics = _build_metrics()
    metrics_path = out_dir / "paper_style_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    comparison = _build_comparison(metrics)
    comparison_path = out_dir / "paper_style_model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    ok_grid = pd.read_csv(ROOT / "outputs" / "tables" / "ordinary_kriging_grid.csv")
    rk_grid = pd.read_csv(ROOT / "outputs" / "tables" / "regression_kriging_grid.csv")
    mc_grid = pd.read_csv(ROOT / "outputs" / "tables" / "tabriz_uncertainty_grid.csv")
    spatial_grid = pd.read_csv(ROOT / "outputs" / "tables" / "tabriz_spatial_uncertainty_grid.csv")

    _plot_map(
        ok_grid,
        "pred_k_cm_s",
        out_dir / "paper_style_ordinary_kriging_k_cm_s.png",
        "Ordinary kriging: K (cm/s)",
        "K (cm/s)",
        boreholes,
        cmap="viridis",
        norm=LogNorm(vmin=max(float(ok_grid["pred_k_cm_s"].min()), 1e-8), vmax=float(ok_grid["pred_k_cm_s"].max())),
    )
    _plot_map(
        rk_grid,
        "final_k_cm_s",
        out_dir / "paper_style_regression_kriging_k_cm_s.png",
        "Regression kriging using elevation: K (cm/s)",
        "K (cm/s)",
        boreholes,
        cmap="viridis",
        norm=LogNorm(vmin=max(float(rk_grid["final_k_cm_s"].min()), 1e-8), vmax=float(rk_grid["final_k_cm_s"].max())),
    )
    _plot_map(
        ok_grid,
        "kriging_std",
        out_dir / "paper_style_ordinary_kriging_uncertainty.png",
        "Ordinary kriging uncertainty: std. dev. of log10(K)",
        "Std. dev. of log10(K)",
        boreholes,
        cmap="magma",
    )
    _plot_map(
        rk_grid,
        "kriging_std",
        out_dir / "paper_style_regression_kriging_uncertainty.png",
        "Regression kriging uncertainty: std. dev. of residual log10(K)",
        "Std. dev. of residual log10(K)",
        boreholes,
        cmap="magma",
    )
    _plot_map(
        mc_grid,
        "prob_exceedance",
        out_dir / "paper_style_probability_exceedance.png",
        "Monte Carlo probability of K exceedance",
        "P(K > threshold)",
        boreholes,
        cmap="cividis",
    )
    _plot_map(
        spatial_grid,
        "prob_exceedance",
        out_dir / "paper_style_spatial_probability_exceedance.png",
        "Spatially correlated approximate probability of K exceedance",
        "P(K > threshold)",
        boreholes,
        cmap="cividis",
    )

    _plot_variogram(out_dir / "paper_style_variogram_log_k.png", boreholes)

    true_cokriging_note = _check_true_cokriging()
    report = _build_report(metrics, comparison, true_cokriging_note)
    (out_dir / "paper_style_reproduction_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
