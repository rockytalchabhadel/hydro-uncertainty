"""Bind SWAT daily ``.rch`` simulation outputs into a combined ensemble Parquet/CSV file.

Collects SWAT reach outflow (``FLOW_OUTcms``) across bias-correction folders
(``NEX-GDDP-CMIP6``, ``LS_monthly``, ``LS_pentad``, ``QM``), climate models (``CM``),
emission scenarios (``SSP``), and hydrologic model parameterizations (``HM``),
producing ``mega_data.parquet`` (and optionally chunked ``mega_data.csv``) ready for
``hydro-uq run`` / ``hydro-uq uq`` / ``hydro-uq plot``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import glob
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
from tqdm import tqdm


DEFAULT_BC_MAP: Dict[str, str] = {
    "GDDP_CMIP6_PCP_TMP": "NEX-GDDP-CMIP6",
    "GDDP_CMIP6_PCP_TMP_corrected": "LS_monthly",
    "GDDP_CMIP6_PCP_TMP_corrected_pentad": "LS_pentad",
    "GDDP_CMIP6_PCP_TMP_corrected_QM": "QM",
    "GDDP_CMIP6_PCP_TMP_corrected_EQMLIN": "EQM_LIN",
}

DEFAULT_START_DATE = "1985-01-01"
DEFAULT_FLOW_COL_INDEX = 8
DEFAULT_CSV_CHUNK_SIZE = 500_000
DEFAULT_CPU_UTILIZATION = 0.8


@dataclass
class SWATBinderConfig:
    """Configuration for binding SWAT ``.rch`` outputs into a combined ensemble dataset."""

    reaches: List[int] = field(default_factory=lambda: [8])
    input_dir: Path = Path(".")
    output_dir: Path = Path("swat_binded_results")
    bc_map: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_BC_MAP))
    start_date: str = DEFAULT_START_DATE
    flow_col_index: int = DEFAULT_FLOW_COL_INDEX
    max_workers: Optional[int] = None
    cpu_utilization: float = DEFAULT_CPU_UTILIZATION
    write_csv: bool = True
    csv_chunk_size: int = DEFAULT_CSV_CHUNK_SIZE
    parquet_name: str = "mega_data.parquet"
    csv_name: str = "mega_data.csv"


def parse_bc_map_args(pairs: Optional[Sequence[str]]) -> Dict[str, str]:
    """Parse ``FOLDER=LABEL`` CLI pairs into a BC folder-to-label mapping."""
    if not pairs:
        return dict(DEFAULT_BC_MAP)
    mapping: Dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Expected FOLDER=LABEL format for --bc-map, got: {item!r}")
        folder, label = item.split("=", 1)
        mapping[folder.strip()] = label.strip()
    return mapping


def parse_rch_file(
    filepath: str | Path,
    bc_label: str,
    reaches: Sequence[int],
    start_date: str = DEFAULT_START_DATE,
    flow_col_index: int = DEFAULT_FLOW_COL_INDEX,
) -> pd.DataFrame:
    """Parse one SWAT ``.rch`` file for the requested reach ID(s).

    In SWAT ``.rch`` output files, lines starting with ``REACH`` have the reach ID
    at token index 1 and ``FLOW_OUTcms`` at token index ``flow_col_index`` (default 8).
    """
    path = Path(filepath)
    reach_list = [int(r) for r in reaches]
    rch_values: Dict[int, List[float]] = {rch: [] for rch in reach_list}

    with path.open("r", encoding="ascii", errors="ignore") as fh:
        for line in fh:
            if not line.startswith("REACH"):
                continue
            parts = line.split()
            if len(parts) <= flow_col_index:
                continue
            try:
                rch_id = int(float(parts[1]))
                if rch_id in rch_values:
                    rch_values[rch_id].append(float(parts[flow_col_index]))
            except ValueError:
                continue

    temp = pd.DataFrame()
    for rch in reach_list:
        temp[f"Q{rch}"] = pd.Series(rch_values[rch], dtype=float)

    temp["date"] = pd.date_range(start=start_date, periods=len(temp), freq="D")

    stem = path.stem
    parts = stem.split("_", 2)
    temp["BC"] = bc_label
    if len(parts) == 3:
        temp["HM"] = parts[0]
        temp["CM"] = parts[1]
        temp["SSP"] = parts[2]
    elif len(parts) == 2:
        temp["HM"] = ""
        temp["CM"] = parts[0]
        temp["SSP"] = parts[1]
    else:
        temp["HM"] = ""
        temp["CM"] = stem
        temp["SSP"] = ""

    return temp


def discover_rch_tasks(
    input_dir: Path,
    bc_map: Dict[str, str],
) -> List[Tuple[Path, str]]:
    """Discover ``*.rch`` files under ``<input_dir>/output/<BC>/`` and ``<input_dir>/<BC>/``."""
    tasks: List[Tuple[Path, str]] = []
    for bc_folder, bc_label in bc_map.items():
        patterns = [
            str(input_dir / "output" / bc_folder / "*.rch"),
            str(input_dir / bc_folder / "*.rch"),
        ]
        file_list: List[str] = []
        for pattern in patterns:
            file_list.extend(glob.glob(pattern))
        unique_files = sorted(set(file_list))
        print(f"Found {len(unique_files)} files for {bc_folder} using patterns: {patterns}")
        tasks.extend((Path(f), bc_label) for f in unique_files)
    return tasks


def bind_swat_outputs(config: Optional[SWATBinderConfig] = None) -> Dict[str, object]:
    """Parse and combine SWAT ``.rch`` outputs into Parquet (and optional chunked CSV)."""
    cfg = config or SWATBinderConfig()
    if not cfg.reaches:
        raise ValueError("At least one reach ID must be provided in `reaches`.")

    input_dir = Path(cfg.input_dir)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = discover_rch_tasks(input_dir=input_dir, bc_map=cfg.bc_map)
    if not tasks:
        raise FileNotFoundError(
            f"No .rch files found under {input_dir.resolve()}. "
            "Check --input-dir, BC folder names (--bc-map), and output paths."
        )

    cpu_count = os.cpu_count() or 1
    if cfg.max_workers is not None:
        workers = max(1, int(cfg.max_workers))
    else:
        workers = max(1, int(cpu_count * cfg.cpu_utilization))
    print(f"\nProcessing {len(tasks)} files using {workers} parallel workers (CPU cores: {cpu_count})...\n")

    ordered_dfs: List[Optional[pd.DataFrame]] = [None] * len(tasks)
    # Parsing text files is primarily IO-bound, so threads are robust and efficient.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                parse_rch_file,
                filepath=file_path,
                bc_label=bc_label,
                reaches=cfg.reaches,
                start_date=cfg.start_date,
                flow_col_index=cfg.flow_col_index,
            ): idx
            for idx, (file_path, bc_label) in enumerate(tasks)
        }
        for future in tqdm(as_completed(futures), total=len(futures)):
            idx = futures[future]
            ordered_dfs[idx] = future.result()

    mega_df = pd.concat([df for df in ordered_dfs if df is not None], ignore_index=True)
    print(f"\nTotal rows in mega_df: {len(mega_df):,}")

    # Primary output: Parquet (fast, compact, no file-locking issues)
    parquet_path = output_dir / cfg.parquet_name
    mega_df.to_parquet(parquet_path, index=False)
    print(f"Data saved to {parquet_path}")

    csv_path: Optional[Path] = None
    if cfg.write_csv:
        csv_path = output_dir / cfg.csv_name
        chunk_size = max(1, int(cfg.csv_chunk_size))
        for i, start in enumerate(range(0, len(mega_df), chunk_size)):
            chunk = mega_df.iloc[start : start + chunk_size]
            chunk.to_csv(
                csv_path,
                mode="w" if i == 0 else "a",
                header=(i == 0),
                index=False,
            )
        print(f"Data saved to {csv_path}")

    return {
        "parquet": parquet_path,
        "csv": csv_path,
        "n_files": len(tasks),
        "n_rows": len(mega_df),
    }


def add_swat_binder_arguments(parser: argparse.ArgumentParser) -> None:
    """Register SWAT output binder arguments on an argparse parser."""
    parser.add_argument(
        "--reaches",
        nargs="+",
        type=int,
        required=True,
        help="One or more SWAT reach/subbasin IDs to extract (e.g. --reaches 8, or --reaches 1 8 11).",
    )
    parser.add_argument(
        "--input-dir",
        default=".",
        help="Root directory containing output/<BC>/*.rch or <BC>/*.rch folders (default: current directory).",
    )
    parser.add_argument(
        "--output-dir",
        default="swat_binded_results",
        help="Directory to write combined mega_data.parquet and mega_data.csv (default: swat_binded_results).",
    )
    parser.add_argument(
        "--bc-map",
        nargs="+",
        default=None,
        metavar="FOLDER=LABEL",
        help=(
            "Optional custom BC folder=label pairs "
            "(default: GDDP_CMIP6_PCP_TMP=NEX-GDDP-CMIP6, "
            "GDDP_CMIP6_PCP_TMP_corrected=LS_monthly, "
            "GDDP_CMIP6_PCP_TMP_corrected_pentad=LS_pentad, "
            "GDDP_CMIP6_PCP_TMP_corrected_QM=QM)."
        ),
    )
    parser.add_argument(
        "--start-date",
        default=DEFAULT_START_DATE,
        help=f"Daily series start date in YYYY-MM-DD format (default: {DEFAULT_START_DATE}).",
    )
    parser.add_argument(
        "--flow-col-index",
        type=int,
        default=DEFAULT_FLOW_COL_INDEX,
        help=f"0-based whitespace token index of FLOW_OUTcms on REACH lines (default: {DEFAULT_FLOW_COL_INDEX}).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Maximum concurrent reader threads (default: 80%% of CPU cores).",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Write only mega_data.parquet and skip generating the secondary mega_data.csv.",
    )
    parser.add_argument(
        "--csv-chunk-size",
        type=int,
        default=DEFAULT_CSV_CHUNK_SIZE,
        help=f"Rows per chunk when writing mega_data.csv (default: {DEFAULT_CSV_CHUNK_SIZE}).",
    )


def build_swat_binder_config_from_args(args: argparse.Namespace) -> SWATBinderConfig:
    """Create a ``SWATBinderConfig`` from parsed CLI arguments."""
    return SWATBinderConfig(
        reaches=list(args.reaches),
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        bc_map=parse_bc_map_args(args.bc_map),
        start_date=args.start_date,
        flow_col_index=args.flow_col_index,
        max_workers=args.max_workers,
        write_csv=not args.no_csv,
        csv_chunk_size=args.csv_chunk_size,
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bind SWAT daily .rch output files into a combined ensemble Parquet/CSV file."
    )
    add_swat_binder_arguments(parser)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    bind_swat_outputs(build_swat_binder_config_from_args(args))


if __name__ == "__main__":
    main()
