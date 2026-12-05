from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosim.audit import build_audit_artifacts


if __name__ == "__main__":
    build_audit_artifacts(ROOT)
