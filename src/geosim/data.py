from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class DataPaths:
    root: Path
    raw_dir: Path
    processed_dir: Path
    reports_dir: Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_data_paths(root: Optional[Path] = None) -> DataPaths:
    root = root or project_root()
    return DataPaths(
        root=root,
        raw_dir=root / "data" / "raw",
        processed_dir=root / "data" / "processed",
        reports_dir=root / "outputs" / "reports",
    )


def load_tabriz_data(source_path: Optional[Path] = None) -> pd.DataFrame:
    paths = get_data_paths()
    source_path = source_path or (paths.raw_dir / "tabriz_21_boreholes.csv")
    df = pd.read_csv(source_path)
    required = {"borehole_id", "easting", "northing", "elevation_m", "k_cm_s"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {source_path}: {sorted(missing)}")
    return df.copy()


def standardize_tabriz_source(
    source_path: Optional[Path] = None,
    raw_output_path: Optional[Path] = None,
    original_output_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Standardize the provided Tabriz CSV into the requested schema.

    The repository already contains a source CSV with reversed coordinate headers.
    This function makes the interpretation explicit and preserves the original
    coordinate labels in a separate file.
    """

    paths = get_data_paths()
    source_path = source_path or (paths.root / "tabriz_21_boreholes.csv")
    raw_output_path = raw_output_path or (paths.raw_dir / "tabriz_21_boreholes.csv")
    original_output_path = original_output_path or (
        paths.raw_dir / "tabriz_21_boreholes_original_coords.csv"
    )

    df = pd.read_csv(source_path)
    source_columns = [c.strip() for c in df.columns]
    df.columns = source_columns

    if {"easting_x", "northing_y"}.issubset(df.columns):
        easting = df["easting_x"]
        northing = df["northing_y"]
        original = pd.DataFrame(
            {
                "borehole_id": df["borehole_id"],
                "original_x": easting,
                "original_y": northing,
                "elevation_m": df["elevation_m"],
                "k_cm_s": df["k_cm_s"],
                "source_note": "Source file used northing_y/easting_x headers; standardized to easting/northing.",
            }
        )
    elif {"easting", "northing"}.issubset(df.columns):
        easting = df["easting"]
        northing = df["northing"]
        original = pd.DataFrame(
            {
                "borehole_id": df["borehole_id"],
                "original_x": easting,
                "original_y": northing,
                "elevation_m": df["elevation_m"],
                "k_cm_s": df["k_cm_s"],
                "source_note": "Source already used easting/northing headers.",
            }
        )
    else:
        raise ValueError(
            "Source CSV must contain either (easting_x, northing_y) or (easting, northing)."
        )

    standardized = pd.DataFrame(
        {
            "borehole_id": df["borehole_id"],
            "easting": pd.to_numeric(easting, errors="coerce"),
            "northing": pd.to_numeric(northing, errors="coerce"),
            "elevation_m": pd.to_numeric(df["elevation_m"], errors="coerce"),
            "k_cm_s": pd.to_numeric(df["k_cm_s"], errors="coerce"),
        }
    )

    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    standardized_to_save = standardized.copy()
    standardized_to_save["k_cm_s"] = standardized_to_save["k_cm_s"].map(
        lambda x: "{:.2E}".format(float(x)).replace("e", "E")
    )
    standardized_to_save.to_csv(raw_output_path, index=False)
    original.to_csv(original_output_path, index=False, float_format="%.10g")
    return standardized, original


def prepare_tabriz_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_k"] = np.log10(out["k_cm_s"].astype(float))
    out["ln_k"] = np.log(out["k_cm_s"].astype(float))
    return out


def qc_tabriz_data(df: pd.DataFrame) -> Tuple[bool, pd.DataFrame]:
    issues = []
    if len(df) != 21:
        issues.append(("row_count", f"Expected 21 rows, found {len(df)}"))
    if df["borehole_id"].duplicated().any():
        dup = df.loc[df["borehole_id"].duplicated(), "borehole_id"].tolist()
        issues.append(("duplicate_borehole_id", f"Duplicate IDs: {dup}"))
    if (df["k_cm_s"] <= 0).any():
        bad = df.loc[df["k_cm_s"] <= 0, "borehole_id"].tolist()
        issues.append(("nonpositive_k", f"Non-positive k_cm_s at boreholes: {bad}"))
    if df["easting"].between(600000, 620000).all() is False:
        bad = df.loc[~df["easting"].between(600000, 620000), "borehole_id"].tolist()
        issues.append(("easting_range", f"Easting outside expected range: {bad}"))
    if df["northing"].between(4200000, 4220000).all() is False:
        bad = df.loc[~df["northing"].between(4200000, 4220000), "borehole_id"].tolist()
        issues.append(("northing_range", f"Northing outside expected range: {bad}"))
    if df["elevation_m"].isna().any():
        bad = df.loc[df["elevation_m"].isna(), "borehole_id"].tolist()
        issues.append(("elevation_missing", f"Missing elevation at boreholes: {bad}"))
    if df["elevation_m"].dtype.kind not in "fi":
        issues.append(("elevation_dtype", "elevation_m is not numeric."))
    report = pd.DataFrame(issues, columns=["check", "details"])
    return report.empty, report
