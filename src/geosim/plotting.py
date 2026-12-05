from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .variogram import _model_func, VariogramResult


def save_variogram_plot(empirical: pd.DataFrame, results: dict, selected: VariogramResult, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=160)
    ax.scatter(empirical["lag"], empirical["gamma"], s=np.maximum(empirical["count"], 1) * 8, label="Empirical")
    h = np.linspace(0.0, float(empirical["lag"].max()) * 1.1, 200)
    for name, result in results.items():
        ax.plot(h, _model_func(result.model)(h, result.nugget, result.sill, result.range), label=name)
    ax.set_xlabel("Lag distance")
    ax.set_ylabel("Semivariance")
    ax.set_title("Empirical and fitted variograms for log_k")
    ax.legend()
    ax.grid(True, alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_scatter_map(
    grid: pd.DataFrame,
    value_col: str,
    output_path: Path,
    title: str,
    cmap: str = "viridis",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6), dpi=160)
    sc = ax.scatter(grid["easting"], grid["northing"], c=grid[value_col], s=8, cmap=cmap)
    ax.set_xlabel("Easting")
    ax.set_ylabel("Northing")
    ax.set_title(title)
    fig.colorbar(sc, ax=ax, label=value_col)
    ax.grid(True, alpha=0.2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_residual_map(
    grid: pd.DataFrame,
    value_col: str,
    output_path: Path,
    title: str,
    cmap: str = "magma",
) -> None:
    save_scatter_map(grid, value_col, output_path, title, cmap=cmap)
