from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosim.data import load_tabriz_data, prepare_tabriz_data
from geosim.kriging import ordinary_kriging
from geosim.regression_kriging import fit_trend
from geosim.variogram import fit_variogram_models


@dataclass
class MethodResult:
    method: str
    actual: np.ndarray
    predicted: np.ndarray
    scale: str


def _ensure_positive(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.where(x > eps, x, eps)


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
    actual_k = _ensure_positive(np.asarray(actual if np.all(actual > 0) else np.power(10.0, actual), dtype=float))
    predicted_k = _ensure_positive(np.asarray(predicted if np.all(predicted > 0) else np.power(10.0, predicted), dtype=float))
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


def _back_transform(values: np.ndarray, scale: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if scale == "log":
        return np.power(10.0, values)
    return values


def _fit_variant(
    coords: np.ndarray,
    elevation: np.ndarray,
    values: np.ndarray,
    method: str,
    scale: str,
    n_lags: int = 6,
    variogram_models: Tuple[str, ...] = ("spherical", "exponential", "gaussian"),
    fixed_variogram: Optional[str] = None,
) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    n = len(values)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        train_coords = coords[mask]
        train_elev = elevation[mask]
        train_values = values[mask]
        target = coords[i]
        if method == "ordinary_kriging":
            if fixed_variogram:
                _, results, selected = fit_variogram_models(train_coords, train_values, n_lags=n_lags, models=[fixed_variogram])
            else:
                _, results, selected = fit_variogram_models(train_coords, train_values, n_lags=n_lags)
            pred, var = ordinary_kriging(train_coords, train_values, target, selected)
            rows.append(
                {
                    "index": i,
                    "method": method,
                    "scale": scale,
                    "selected_variogram_model": selected.model,
                    "actual_value": float(values[i]),
                    "pred_value": float(pred),
                    "kriging_variance": float(var),
                }
            )
        elif method == "regression_kriging":
            trend = fit_trend(train_elev, train_values)
            train_trend = trend.predict(train_elev)
            train_residual = train_values - train_trend
            if fixed_variogram:
                _, results, selected = fit_variogram_models(train_coords, train_residual, n_lags=n_lags, models=[fixed_variogram])
            else:
                _, results, selected = fit_variogram_models(train_coords, train_residual, n_lags=n_lags)
            resid_pred, var = ordinary_kriging(train_coords, train_residual, target, selected)
            trend_pred = float(trend.predict(np.array([elevation[i]]))[0])
            pred = float(trend_pred + resid_pred)
            rows.append(
                {
                    "index": i,
                    "method": method,
                    "scale": scale,
                    "selected_variogram_model": selected.model,
                    "actual_value": float(values[i]),
                    "pred_value": float(pred),
                    "kriging_variance": float(var),
                }
            )
        else:
            raise ValueError(method)
    return pd.DataFrame(rows)


def _run_scale_sensitivity(coords: np.ndarray, elevation: np.ndarray, k_cm_s: np.ndarray, log_k: np.ndarray) -> pd.DataFrame:
    configs = [
        ("ordinary_kriging", "raw_k", k_cm_s),
        ("ordinary_kriging", "log_k", log_k),
        ("regression_kriging", "raw_k", k_cm_s),
        ("regression_kriging", "log_k", log_k),
    ]
    rows = []
    for method, scale, values in configs:
        df = _fit_variant(coords, elevation, values, method=method, scale=scale)
        if scale == "log_k":
            actual_log = df["actual_value"].to_numpy()
            pred_log = df["pred_value"].to_numpy()
            actual_k = np.power(10.0, actual_log)
            pred_k = np.power(10.0, pred_log)
        else:
            actual_k = _ensure_positive(df["actual_value"].to_numpy())
            pred_k = _ensure_positive(df["pred_value"].to_numpy())
            actual_log = np.log10(actual_k)
            pred_log = np.log10(pred_k)
        met = _metrics(actual_log, pred_log)
        rows.append(
            {
                "method": method,
                "scale": scale,
                **met,
            }
        )
    return pd.DataFrame(rows)


def _run_variogram_sensitivity(coords: np.ndarray, elevation: np.ndarray, log_k: np.ndarray) -> pd.DataFrame:
    rows = []
    for variogram in ("spherical", "exponential", "gaussian"):
        for method in ("ordinary_kriging", "regression_kriging"):
            df = _fit_variant(coords, elevation, log_k, method=method, scale="log_k", fixed_variogram=variogram)
            actual_log = df["actual_value"].to_numpy()
            pred_log = df["pred_value"].to_numpy()
            actual_k = np.power(10.0, actual_log)
            pred_k = np.power(10.0, pred_log)
            met = _metrics(actual_log, pred_log)
            rows.append(
                {
                    "method": method,
                    "variogram_model": variogram,
                    "selected_variogram_model": variogram,
                    **met,
                }
            )
    return pd.DataFrame(rows)


def _extract_article_numbers() -> Dict[str, Dict[str, object]]:
    # The local PDF text is partially OCR-like. These values are read from the
    # narrative comparison and the model-combination tables on pages 7-8.
    return {
        "ordinary_kriging": {
            "paper_method": "kriging",
            "paper_RMSE_k_cm_s": 0.00022,
            "paper_CE": 0.52,
            "variogram_model": "directional spherical",
            "variogram_notes": "Directional variogram reported with azimuth 308 and spherical model; exact anisotropic parameters are given in the paper text.",
            "validation_protocol": "Ambiguous in the text; results are reported as a comparison of kriging and cokriging maps, with leave-one-out style discussion implied but not fully formalized.",
        },
        "regression_kriging": {
            "paper_method": "cokriging",
            "paper_RMSE_k_cm_s": 0.00013,
            "paper_CE": 0.96,
            "variogram_model": "primary spherical + covariate gaussian + cross spherical",
            "variogram_notes": "Table 2 on page 8 lists primary variate, covariate, and cross variograms; the stated combination is spherical/gaussian/spherical.",
            "validation_protocol": "Ambiguous in the text; the paper appears to report map-based comparison rather than a fully documented LOOCV protocol.",
        },
    }


def _project_summary() -> Dict[str, Dict[str, float]]:
    metrics = pd.read_csv(ROOT / "outputs" / "paper_style" / "paper_style_metrics.csv").set_index("method")
    return {
        "ordinary_kriging": {
            "RMSE_k_cm_s": float(metrics.loc["ordinary_kriging", "RMSE_k_cm_s"]),
            "CE_k_cm_s": float(metrics.loc["ordinary_kriging", "CE_k_cm_s"]),
            "RMSE_log": float(metrics.loc["ordinary_kriging", "RMSE_log"]),
            "CE_log": float(metrics.loc["ordinary_kriging", "CE_log"]),
        },
        "regression_kriging": {
            "RMSE_k_cm_s": float(metrics.loc["regression_kriging", "RMSE_k_cm_s"]),
            "CE_k_cm_s": float(metrics.loc["regression_kriging", "CE_k_cm_s"]),
            "RMSE_log": float(metrics.loc["regression_kriging", "RMSE_log"]),
            "CE_log": float(metrics.loc["regression_kriging", "CE_log"]),
        },
    }


def _gap_table(article: Dict[str, Dict[str, object]], project: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    rows = []
    mappings = [
        ("ordinary kriging", "kriging", "ordinary_kriging"),
        ("regression kriging using elevation", "cokriging", "regression_kriging"),
    ]
    for method_mapping, paper_method, project_method in mappings:
        paper = article[project_method]
        proj = project[project_method]
        rmse_abs = abs(proj["RMSE_k_cm_s"] - float(paper["paper_RMSE_k_cm_s"]))
        ce_abs = abs(proj["CE_k_cm_s"] - float(paper["paper_CE"]))
        rmse_pct = ((proj["RMSE_k_cm_s"] - float(paper["paper_RMSE_k_cm_s"])) / float(paper["paper_RMSE_k_cm_s"])) * 100.0
        rows.append(
            {
                "method_mapping": method_mapping,
                "paper_method": paper_method,
                "project_method": project_method,
                "paper_RMSE_k_cm_s": float(paper["paper_RMSE_k_cm_s"]),
                "project_RMSE_k_cm_s": proj["RMSE_k_cm_s"],
                "RMSE_abs_difference": rmse_abs,
                "RMSE_percent_difference": rmse_pct,
                "paper_CE": float(paper["paper_CE"]),
                "project_CE_k_cm_s": proj["CE_k_cm_s"],
                "CE_abs_difference": ce_abs,
                "project_CE_log": proj["CE_log"],
                "notes": (
                    f"paper variogram: {paper['variogram_model']}; project uses verified PDF data and LOOCV. "
                    f"paper protocol: {paper['validation_protocol']}"
                ),
            }
        )
    return pd.DataFrame(rows)


def _write_report(
    article: Dict[str, Dict[str, object]],
    project: Dict[str, Dict[str, float]],
    gap: pd.DataFrame,
    scale_sens: pd.DataFrame,
    variogram_sens: pd.DataFrame,
    true_cokriging_note: str,
) -> str:
    ok = project["ordinary_kriging"]
    rk = project["regression_kriging"]
    rows = [
        "# Numeric Gap Audit Report",
        "",
        "## 1. Article numbers",
        f"- Kriging (paper): RMSE_k_cm_s={article['ordinary_kriging']['paper_RMSE_k_cm_s']:.6f}, CE={article['ordinary_kriging']['paper_CE']:.2f}.",
        f"- Cokriging (paper): RMSE_k_cm_s={article['regression_kriging']['paper_RMSE_k_cm_s']:.6f}, CE={article['regression_kriging']['paper_CE']:.2f}.",
        f"- Kriging variogram: {article['ordinary_kriging']['variogram_model']}.",
        f"- Cokriging variogram combination: {article['regression_kriging']['variogram_model']}.",
        f"- Validation protocol: {article['ordinary_kriging']['validation_protocol']}",
        "",
        "## 2. Project numbers",
        f"- Ordinary kriging: RMSE_log={ok['RMSE_log']:.4f}, CE_log={ok['CE_log']:.4f}, RMSE_k_cm_s={ok['RMSE_k_cm_s']:.6f}, CE_k_cm_s={ok['CE_k_cm_s']:.4f}.",
        f"- Regression kriging: RMSE_log={rk['RMSE_log']:.4f}, CE_log={rk['CE_log']:.4f}, RMSE_k_cm_s={rk['RMSE_k_cm_s']:.6f}, CE_k_cm_s={rk['CE_k_cm_s']:.4f}.",
        "",
        "## 3. What the gap suggests",
        "- The project reproduces the verified Tabriz dataset and uses LOOCV on the 21 boreholes.",
        "- The paper reports better CE for cokriging, while the project regression kriging uses a weak elevation covariate and does not implement true cokriging.",
        "- The numeric gap is therefore likely driven by a combination of scale, validation protocol, and model class differences.",
        "- The paper appears to use anisotropic/directional variogram tuning, whereas the current project uses an isotropic fitting workflow.",
        "",
        "## 4. Scale sensitivity",
    ]
    for _, row in scale_sens.iterrows():
        rows.append(
            f"- {row['method']} / {row['scale']}: RMSE_log={row['RMSE_log']:.4f}, CE_log={row['CE_log']:.4f}, "
            f"RMSE_k_cm_s={row['RMSE_k_cm_s']:.6f}, CE_k_cm_s={row['CE_k_cm_s']:.4f}"
        )
    rows += [
        "",
        "## 5. Variogram sensitivity",
    ]
    for _, row in variogram_sens.iterrows():
        rows.append(
            f"- {row['method']} / {row['variogram_model']}: RMSE_log={row['RMSE_log']:.4f}, CE_log={row['CE_log']:.4f}, "
            f"RMSE_k_cm_s={row['RMSE_k_cm_s']:.6f}, CE_k_cm_s={row['CE_k_cm_s']:.4f}"
        )
    rows += [
        "",
        "## 6. True cokriging check",
        f"- {true_cokriging_note}",
        "- Because Rscript is not available in this environment, a gstat proof-of-concept was not executed.",
        "- If a full classical cokriging audit is needed later, the practical route is R/gstat or SGeMS, using the verified Tabriz CSV and a documented cross-variogram workflow.",
        "",
        "## 7. Conclusion",
        "- The main gap is not evidence of a faulty Tabriz dataset.",
        "- The gap is consistent with the absence of a true cokriging implementation and with a different validation/model-selection setup.",
        "- The project contribution remains valid, but it should be framed as verified geostatistical reproduction plus uncertainty-aware spatial modeling, not as a full numerical replication of the paper's cokriging result.",
    ]
    return "\n".join(rows) + "\n"


def main() -> None:
    out_dir = ROOT / "outputs" / "paper_style"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = prepare_tabriz_data(load_tabriz_data(ROOT / "data" / "raw" / "tabriz_21_boreholes.csv"))
    coords = data[["easting", "northing"]].to_numpy(dtype=float)
    elevation = data["elevation_m"].to_numpy(dtype=float)
    k_cm_s = data["k_cm_s"].to_numpy(dtype=float)
    log_k = data["log_k"].to_numpy(dtype=float)

    # Sensitivity 1: scale
    scale_sens = _run_scale_sensitivity(coords, elevation, k_cm_s, log_k)
    scale_sens.to_csv(out_dir / "scale_sensitivity_metrics.csv", index=False)

    # Sensitivity 2: variogram model
    variogram_sens = _run_variogram_sensitivity(coords, elevation, log_k)
    variogram_sens.to_csv(out_dir / "variogram_sensitivity_metrics.csv", index=False)

    article = _extract_article_numbers()
    project = _project_summary()
    gap = _gap_table(article, project)
    gap.to_csv(out_dir / "paper_vs_project_numeric_gap.csv", index=False)

    true_cokriging_note = (
        "True cokriging is not implemented here. pykrige.ck exposes ClassificationKriging, not classical geostatistical cokriging."
    )

    report = _write_report(article, project, gap, scale_sens, variogram_sens, true_cokriging_note)
    (out_dir / "numeric_gap_audit_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
