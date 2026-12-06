#!/usr/bin/env python3
"""Convenience entry point to run the full pipeline directly without installing the package.

Example:
    python run_pipeline.py run --input ../Upper_Pearl/mega_data.parquet --output-dir results/Upper_Pearl
"""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hydro_uq.cli import main


if __name__ == "__main__":
    main()
