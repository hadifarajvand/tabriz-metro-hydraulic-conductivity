from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd

from geosim.data import get_data_paths, load_tabriz_data
from geosim.uncertainty import simulate_kriging_uncertainty, write_uncertainty_outputs


def run_tabriz_uncertainty(root: Path) -> None:
    paths = get_data_paths(root)
    modeled = load_tabriz_data(paths.raw_dir / "tabriz_21_boreholes.csv")
    threshold = float(pd.read_csv(paths.raw_dir / "tabriz_21_boreholes.csv")["k_cm_s"].median())
    grid = pd.read_csv(paths.root / "outputs" / "tables" / "ordinary_kriging_grid.csv")
    sim = simulate_kriging_uncertainty(
        grid,
        predicted_log_col="pred_log_k",
        predicted_k_col="pred_k_cm_s",
        std_col="kriging_std",
        threshold_k_cm_s=threshold,
        n_realizations=100,
        random_seed=42,
    )
    write_uncertainty_outputs(
        sim["grid"],
        sim["summary"],
        paths.root / "outputs",
        prefix="tabriz",
        title_prefix="Tabriz",
    )


def run_usgs_uncertainty(root: Path) -> None:
    usgs_root = root / "outputs" / "usgs"
    grid_path = usgs_root / "tables" / "usgs_ordinary_kriging_grid.csv"
    if not grid_path.exists():
        return
    grid = pd.read_csv(grid_path)
    subset = pd.read_csv(root / "data" / "processed" / "usgs_pleistocene_subset.csv")
    threshold = float(subset["k_horizontal"].median())
    sim = simulate_kriging_uncertainty(
        grid.rename(columns={"kriging_std": "kriging_std"}),
        predicted_log_col="pred_log_k",
        predicted_k_col="pred_k_horizontal",
        std_col="kriging_std",
        threshold_k_cm_s=threshold,
        n_realizations=100,
        random_seed=7,
    )
    write_uncertainty_outputs(
        sim["grid"],
        sim["summary"],
        usgs_root,
        prefix="usgs",
        title_prefix="USGS",
    )


if __name__ == "__main__":
    run_tabriz_uncertainty(ROOT)
    run_usgs_uncertainty(ROOT)
