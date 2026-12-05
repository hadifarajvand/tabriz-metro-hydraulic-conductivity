from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class VariogramResult:
    model: str
    nugget: float
    sill: float
    range: float
    fitting_error: float
    empirical: pd.DataFrame


def pairwise_distances(coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = len(coords)
    dists = []
    pairs = []
    for i in range(n - 1):
        diff = coords[i + 1 :] - coords[i]
        dist = np.sqrt((diff ** 2).sum(axis=1))
        dists.append(dist)
        pairs.append(np.full(len(dist), i, dtype=int))
    return np.concatenate(dists), np.concatenate(pairs)


def empirical_variogram(
    coords: np.ndarray,
    values: np.ndarray,
    n_lags: int = 6,
) -> pd.DataFrame:
    values = np.asarray(values, dtype=float)
    coords = np.asarray(coords, dtype=float)
    try:
        from skgstat import Variogram

        maxlag = float(np.sqrt(((coords[None, :, :] - coords[:, None, :]) ** 2).sum(axis=2)).max())
        V = Variogram(
            coords,
            values,
            n_lags=n_lags,
            maxlag=maxlag,
            normalize=False,
            fit_method=None,
        )
        rows = []
        for lag, gamma, count in zip(V.bins, V.experimental, V.bin_count):
            if count > 0:
                rows.append({"lag": float(lag), "gamma": float(gamma), "count": int(count)})
        if rows:
            return pd.DataFrame(rows)
    except Exception:
        pass

    n = len(values)
    dists = []
    semis = []
    for i in range(n - 1):
        diff = coords[i + 1 :] - coords[i]
        dist = np.sqrt((diff ** 2).sum(axis=1))
        semi = 0.5 * (values[i + 1 :] - values[i]) ** 2
        dists.append(dist)
        semis.append(semi)
    dists = np.concatenate(dists)
    semis = np.concatenate(semis)
    max_dist = float(np.max(dists))
    bins = np.linspace(0.0, max_dist, n_lags + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    rows = []
    for left, right, center in zip(bins[:-1], bins[1:], centers):
        if right == bins[-1]:
            mask = (dists >= left) & (dists <= right)
        else:
            mask = (dists >= left) & (dists < right)
        if not np.any(mask):
            continue
        rows.append(
            {
                "lag": center,
                "gamma": float(np.mean(semis[mask])),
                "count": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)


def spherical_model(h: np.ndarray, nugget: float, sill: float, range_: float) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    out = np.empty_like(h, dtype=float)
    c = max(sill - nugget, 1e-12)
    ratio = np.clip(h / max(range_, 1e-12), 0.0, None)
    inside = ratio < 1.0
    out[inside] = nugget + c * (1.5 * ratio[inside] - 0.5 * ratio[inside] ** 3)
    out[~inside] = sill
    return out


def exponential_model(h: np.ndarray, nugget: float, sill: float, range_: float) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    c = max(sill - nugget, 1e-12)
    return nugget + c * (1.0 - np.exp(-3.0 * h / max(range_, 1e-12)))


def gaussian_model(h: np.ndarray, nugget: float, sill: float, range_: float) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    c = max(sill - nugget, 1e-12)
    return nugget + c * (1.0 - np.exp(-((3.0 * h / max(range_, 1e-12)) ** 2)))


def _model_func(name: str):
    if name == "spherical":
        return spherical_model
    if name == "exponential":
        return exponential_model
    if name == "gaussian":
        return gaussian_model
    raise ValueError(name)


def fit_variogram_models(
    coords: np.ndarray,
    values: np.ndarray,
    n_lags: int = 6,
    models: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, VariogramResult], VariogramResult]:
    models = list(models or ("spherical", "exponential", "gaussian"))
    empirical = empirical_variogram(coords, values, n_lags=n_lags)
    if empirical.empty:
        raise ValueError("Empirical variogram has no bins.")

    lags = empirical["lag"].to_numpy()
    gamma = empirical["gamma"].to_numpy()
    counts = empirical["count"].to_numpy().astype(float)
    var = float(np.var(values, ddof=1))
    max_dist = float(np.max(
        np.sqrt(((coords[None, :, :] - coords[:, None, :]) ** 2).sum(axis=2))
    ))

    nugget_grid = np.linspace(0.0, max(1e-8, 0.3 * var), 7)
    sill_grid = np.linspace(max(1e-8, 0.7 * var), max(1e-8, 1.6 * var), 9)
    range_grid = np.linspace(0.2 * max_dist, 1.2 * max_dist, 13)

    results: Dict[str, VariogramResult] = {}
    rows = []
    for model_name in models:
        fn = _model_func(model_name)
        best = None
        for nugget in nugget_grid:
            for sill in sill_grid:
                if sill <= nugget:
                    continue
                for range_ in range_grid:
                    pred = fn(lags, nugget=nugget, sill=sill, range_=range_)
                    err = np.average((gamma - pred) ** 2, weights=counts)
                    if best is None or err < best[0]:
                        best = (err, nugget, sill, range_)
        if best is None:
            raise RuntimeError(f"Failed to fit {model_name}")
        err, nugget, sill, range_ = best
        result = VariogramResult(
            model=model_name,
            nugget=float(nugget),
            sill=float(sill),
            range=float(range_),
            fitting_error=float(err),
            empirical=empirical.copy(),
        )
        results[model_name] = result
        stability_penalty = 0.002 * (result.range / max_dist) + (0.001 if result.nugget <= 0 else 0.0)
        selection_score = result.fitting_error + stability_penalty
        rows.append(
            {
                "model": model_name,
                "nugget": result.nugget,
                "sill": result.sill,
                "range": result.range,
                "fitting_error": result.fitting_error,
                "stability_penalty": stability_penalty,
                "selection_score": selection_score,
            }
        )

    comparison = pd.DataFrame(rows).sort_values(["selection_score", "fitting_error"]).reset_index(drop=True)
    selected_name = comparison.iloc[0]["model"]
    return comparison, results, results[selected_name]
