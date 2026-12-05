from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosim.usgs import build_usgs_subset, get_usgs_paths, locate_local_usgs_file, run_usgs_pipeline, usgs_qc_report, usgs_schema_report


if __name__ == "__main__":
    paths = get_usgs_paths(ROOT)
    if locate_local_usgs_file(ROOT) is None:
        raise SystemExit("Local USGS file not found in repo.")
    bbox = (2099000, 2120000, 208000, 212500)
    subset = build_usgs_subset(paths, bbox=bbox, chunksize=150000)
    usgs_schema_report(paths, subset, bbox)
    usgs_qc_report(paths, subset)
    run_usgs_pipeline(paths, subset, use_regression=True)
