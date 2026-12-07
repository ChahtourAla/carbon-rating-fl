"""Reserve an immutable deployment training output directory."""
import sys
from pathlib import Path

from carbon_fl_xgboost.output_layout import reserve_run_directory


if __name__ == "__main__":
    reserve_run_directory(Path.cwd(), "flower-deployment", requested_path=Path(sys.argv[1]))
