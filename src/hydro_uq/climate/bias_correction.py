"""Unified bias-correction workflow for SWAT-style precipitation and temperature files.

Supported methods:
- ``monthly_ls``: Monthly linear scaling
- ``pentad_ls``: Pentad (5-day) linear scaling
- ``qm``: Monthly empirical quantile mapping

Supported variables:
- ``pcp``: precipitation (``*.pcp``), multiplicative LS and wet-day threshold QM
- ``tmp``: temperature (``*.tmp``), additive LS and empirical temperature QM

Examples:
    hydro-uq bias-correct --variable both --method all
    hydro-uq bias-correct --variable pcp --method qm
    hydro-uq bias-correct --variable tmp --method pentad_ls --input-dir GDDP_CMIP6_PCP_TMP
    hydro-uq bias-correct --config bias_config.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


DEFAULT_REFERENCE_START = 1985
DEFAULT_REFERENCE_END = 2014
DEFAULT_NUM_QUANTILES = 100
DEFAULT_ZERO_THRESHOLD = 0.1
DEFAULT_NUM_SITES = 11

ALL_BIAS_METHODS: List[str] = ["monthly_ls", "pentad_ls", "qm"]
ALL_BIAS_VARIABLES: List[str] = ["pcp", "tmp"]

DEFAULT_BIAS_CONFIG: Dict[str, Any] = {
    "variable": "both",
    "method": "all",
    "input_dir": "GDDP_CMIP6_PCP_TMP",
    "obs_files": {"pcp": "pcp1.pcp", "tmp": "tmp1.tmp"},
    "reference_period": {"start": DEFAULT_REFERENCE_START, "end": DEFAULT_REFERENCE_END},
    "qm": {"num_quantiles": DEFAULT_NUM_QUANTILES, "zero_threshold": DEFAULT_ZERO_THRESHOLD},
    "num_sites": {"pcp": DEFAULT_NUM_SITES, "tmp": DEFAULT_NUM_SITES},
    "auto_detect_sites": True,
}


@dataclass(frozen=True)
class VariableSpec:
    name: str
    extension: str
    obs_file: str
    num_sites: int
    ls_mode: str  # "multiplicative" for pcp, "additive" for tmp


@dataclass
class BiasCorrectionConfig:
    """Configuration for unified SWAT-format climate bias correction."""

    variable: str = "both"
    method: str = "all"
    input_dir: Path = Path("GDDP_CMIP6_PCP_TMP")
    output_dir: Optional[Path] = None
    obs_pcp: Path = Path("pcp1.pcp")
    obs_tmp: Path = Path("tmp1.tmp")
    ref_start: int = DEFAULT_REFERENCE_START
    ref_end: int = DEFAULT_REFERENCE_END
    num_quantiles: int = DEFAULT_NUM_QUANTILES
    zero_threshold: float = DEFAULT_ZERO_THRESHOLD
    num_sites_pcp: Optional[int] = None
    num_sites_tmp: Optional[int] = None
    default_num_sites_pcp: int = DEFAULT_NUM_SITES
    default_num_sites_tmp: int = DEFAULT_NUM_SITES
    auto_detect_sites: bool = True


VARIABLES: Dict[str, VariableSpec] = {
    "pcp": VariableSpec(
        name="pcp",
        extension=".pcp",
        obs_file="pcp1.pcp",
        num_sites=DEFAULT_NUM_SITES,
        ls_mode="multiplicative",
    ),
    "tmp": VariableSpec(
        name="tmp",
        extension=".tmp",
        obs_file="tmp1.tmp",
        num_sites=DEFAULT_NUM_SITES,
        ls_mode="additive",
    ),
}


def _read_swat_lines(filepath: Path) -> Tuple[List[str], List[str]]:
    """Read a SWAT fixed-width weather file into 4 header lines and non-empty data lines."""
    with filepath.open("r", encoding="ascii", errors="ignore") as handle:
        header_lines = [handle.readline().rstrip("\r\n") for _ in range(4)]
        data_lines = [line.rstrip("\r\n") for line in handle if line.strip()]
    return header_lines, data_lines


def parse_pcp_file(filepath: Path, num_sites: int) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Parse SWAT precipitation fixed-width file."""
    header_lines, data_lines = _read_swat_lines(filepath)

    pcp_cols = [f"pcp_{i}" for i in range(1, num_sites + 1)]
    parsed_rows = []

    for row in data_lines:
        year = int(row[:4])
        jday = int(row[4:7])
        remaining = row[7:]

        parsed: Dict[str, Any] = {"Year": year, "Jday": jday}
        for i in range(num_sites):
            start = i * 5
            end = start + 5
            if end <= len(remaining):
                parsed[f"pcp_{i + 1}"] = float(remaining[start:end])
        parsed_rows.append(parsed)

    df = pd.DataFrame(parsed_rows)
    df[pcp_cols] = df[pcp_cols].astype(float)
    df["date"] = pd.to_datetime(df["Year"].astype(str), format="%Y") + pd.to_timedelta(df["Jday"] - 1, unit="D")
    df["month"] = df["date"].dt.month
    df["pentad"] = ((df["Jday"] - 1) // 5) + 1

    return df, header_lines, pcp_cols


def parse_tmp_file(filepath: Path, num_sites: int) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Parse SWAT temperature fixed-width file."""
    header_lines, data_lines = _read_swat_lines(filepath)

    tmax_cols = [f"tmax_{i}" for i in range(1, num_sites + 1)]
    tmin_cols = [f"tmin_{i}" for i in range(1, num_sites + 1)]
    all_cols = tmax_cols + tmin_cols

    parsed_rows = []
    for row in data_lines:
        year = int(row[:4])
        jday = int(row[4:7])
        remaining = row[7:]

        parsed: Dict[str, Any] = {"Year": year, "Jday": jday}
        for i in range(num_sites):
            start = i * 10
            end = start + 10
            if end <= len(remaining):
                parsed[f"tmax_{i + 1}"] = float(remaining[start : start + 5])
                parsed[f"tmin_{i + 1}"] = float(remaining[start + 5 : start + 10])
        parsed_rows.append(parsed)

    df = pd.DataFrame(parsed_rows)
    df[all_cols] = df[all_cols].astype(float)
    df["date"] = pd.to_datetime(df["Year"].astype(str), format="%Y") + pd.to_timedelta(df["Jday"] - 1, unit="D")
    df["month"] = df["date"].dt.month
    df["pentad"] = ((df["Jday"] - 1) // 5) + 1

    return df, header_lines, all_cols


def load_config_file(config_path: Path) -> Dict[str, Any]:
    """Load bias-correction config from JSON or YAML file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    suffix = config_path.suffix.lower()
    with config_path.open("r", encoding="utf-8") as handle:
        raw_text = handle.read()

    if suffix == ".json":
        data = json.loads(raw_text)
    elif suffix in {".yml", ".yaml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "YAML config requested but PyYAML is not installed. "
                "Install with: pip install pyyaml"
            ) from exc
        data = yaml.safe_load(raw_text)
    else:
        raise ValueError("Config format not supported. Use .json, .yml, or .yaml")

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Config root must be a mapping/object")
    return data


def write_config_template(path: Path) -> None:
    """Write a ready-to-edit JSON or YAML bias-correction config template."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(DEFAULT_BIAS_CONFIG, handle, indent=2)
            handle.write("\n")
        return

    if suffix in {".yml", ".yaml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "YAML template requested but PyYAML is not installed. "
                "Install with: pip install pyyaml"
            ) from exc
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            yaml.safe_dump(DEFAULT_BIAS_CONFIG, handle, sort_keys=False)
        return

    raise ValueError("Template format not supported. Use .json, .yml, or .yaml")


def nested_get(cfg: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
    """Safe nested lookup for config dictionaries."""
    current: Any = cfg
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def parse_sites_from_header(obs_file: Path) -> Optional[int]:
    """Infer station count from SWAT headers and the first data row."""
    try:
        with obs_file.open("r", encoding="ascii", errors="ignore") as handle:
            header_lines = [handle.readline().strip() for _ in range(4)]
            first_data_line = handle.readline().strip()
    except OSError:
        return None

    def count_spaced_values(line: str, label: str) -> Optional[int]:
        parts = line.split()
        if not parts or not parts[0].lower().startswith(label.lower()):
            return None
        count = len(parts) - 1
        return count if count > 0 else None

    candidate_counts: List[int] = []
    for line, label in zip(header_lines[1:4], ["Lati", "Long", "Elev"]):
        count = count_spaced_values(line, label)
        if count and count > 1:
            candidate_counts.append(count)

    field_width = None
    suffix = obs_file.suffix.lower()
    if suffix == ".pcp":
        field_width = 5
    elif suffix == ".tmp":
        field_width = 10

    if field_width and len(first_data_line) > 7:
        payload = first_data_line[7:].replace(" ", "")
        if payload and len(payload) % field_width == 0:
            count = len(payload) // field_width
            if count > 0:
                candidate_counts.append(count)

    if not candidate_counts:
        return None

    counts_over_one = [count for count in candidate_counts if count > 1]
    if counts_over_one:
        return max(set(counts_over_one), key=counts_over_one.count)
    return max(candidate_counts)


def format_pcp_row(row: pd.Series, num_sites: int) -> str:
    year_str = f"{int(row['Year']):04d}"
    jday_str = f"{int(row['Jday']):03d}"
    values = [f"{float(row[f'pcp_{i}']):05.1f}" for i in range(1, num_sites + 1)]
    return year_str + jday_str + "".join(values)


def format_tmp_row(row: pd.Series, num_sites: int) -> str:
    year_str = f"{int(row['Year']):04d}"
    jday_str = f"{int(row['Jday']):03d}"
    values = []
    for i in range(1, num_sites + 1):
        values.append(f"{float(row[f'tmax_{i}']):05.1f}")
        values.append(f"{float(row[f'tmin_{i}']):05.1f}")
    return year_str + jday_str + "".join(values)


def expected_periods(period_col: str) -> List[int]:
    if period_col == "month":
        return list(range(1, 13))
    if period_col == "pentad":
        return list(range(1, 74))
    raise ValueError(f"Unsupported period column: {period_col}")


def build_ls_correction_factors(
    obs_ref: pd.DataFrame,
    model_ref: pd.DataFrame,
    value_cols: List[str],
    period_col: str,
    ls_mode: str,
) -> pd.DataFrame:
    """Build additive or multiplicative linear-scaling factors by month or pentad."""
    periods = expected_periods(period_col)

    obs_stats = obs_ref.groupby(period_col)[value_cols].mean().reindex(periods)
    model_stats = model_ref.groupby(period_col)[value_cols].mean().reindex(periods)

    if ls_mode == "multiplicative":
        epsilon = 1e-6
        factors = obs_stats / (model_stats + epsilon)
        # Fallback for missing periods or invalid values: no scaling.
        factors = factors.replace([np.inf, -np.inf], np.nan).fillna(1.0)
        return factors

    if ls_mode == "additive":
        factors = obs_stats - model_stats
        # Fallback for missing periods: no additive shift.
        factors = factors.fillna(0.0)
        return factors

    raise ValueError(f"Unknown linear scaling mode: {ls_mode}")


def apply_ls(
    model_df: pd.DataFrame,
    factors: pd.DataFrame,
    value_cols: List[str],
    period_col: str,
    ls_mode: str,
) -> pd.DataFrame:
    """Apply linear-scaling correction factors to full model time series."""
    corrected = model_df.copy()
    factor_lookup = factors[value_cols].to_dict(orient="index")

    for period, idx in corrected.groupby(period_col).groups.items():
        if period not in factor_lookup:
            continue

        vec = np.array([factor_lookup[period][col] for col in value_cols], dtype=float)
        if ls_mode == "multiplicative":
            corrected.loc[idx, value_cols] = corrected.loc[idx, value_cols].to_numpy() * vec
        else:
            corrected.loc[idx, value_cols] = corrected.loc[idx, value_cols].to_numpy() + vec

    return corrected


def build_monthly_quantiles_temp(
    ref_df: pd.DataFrame,
    value_cols: List[str],
    num_quantiles: int,
) -> Dict[int, Dict[str, np.ndarray]]:
    percentiles = np.linspace(0, 100, num_quantiles)
    out: Dict[int, Dict[str, np.ndarray]] = {}

    for month in range(1, 13):
        month_df = ref_df[ref_df["month"] == month]
        out[month] = {}
        for col in value_cols:
            values = month_df[col].values
            if len(values) == 0:
                out[month][col] = np.zeros(num_quantiles)
            else:
                out[month][col] = np.percentile(values, percentiles)

    return out


def build_monthly_quantiles_pcp(
    ref_df: pd.DataFrame,
    value_cols: List[str],
    num_quantiles: int,
    zero_threshold: float,
) -> Dict[int, Dict[str, np.ndarray]]:
    percentiles = np.linspace(0, 100, num_quantiles)
    out: Dict[int, Dict[str, np.ndarray]] = {}

    for month in range(1, 13):
        month_df = ref_df[ref_df["month"] == month]
        out[month] = {}
        for col in value_cols:
            wet_values = month_df[month_df[col] >= zero_threshold][col].values
            if len(wet_values) == 0:
                out[month][col] = np.zeros(num_quantiles)
            else:
                out[month][col] = np.percentile(wet_values, percentiles)

    return out


def apply_monthly_qm_temp(
    model_df: pd.DataFrame,
    obs_quantiles: Dict[int, Dict[str, np.ndarray]],
    model_quantiles: Dict[int, Dict[str, np.ndarray]],
    value_cols: List[str],
) -> pd.DataFrame:
    corrected = model_df.copy()

    for month in range(1, 13):
        month_mask = corrected["month"] == month
        if not month_mask.any():
            continue

        for col in value_cols:
            obs_q = obs_quantiles[month][col]
            mod_q = model_quantiles[month][col]
            corrected.loc[month_mask, col] = np.interp(
                corrected.loc[month_mask, col].to_numpy(),
                mod_q,
                obs_q,
                left=obs_q[0],
                right=obs_q[-1],
            )

    return corrected


def apply_monthly_qm_pcp(
    model_df: pd.DataFrame,
    obs_quantiles: Dict[int, Dict[str, np.ndarray]],
    model_quantiles: Dict[int, Dict[str, np.ndarray]],
    value_cols: List[str],
    zero_threshold: float,
) -> pd.DataFrame:
    corrected = model_df.copy()

    for month in range(1, 13):
        month_mask = corrected["month"] == month
        if not month_mask.any():
            continue

        for col in value_cols:
            obs_q = obs_quantiles[month][col]
            mod_q = model_quantiles[month][col]

            month_vals = corrected.loc[month_mask, col].to_numpy()
            wet_mask = month_vals >= zero_threshold
            out = np.zeros_like(month_vals, dtype=float)

            if wet_mask.any():
                out[wet_mask] = np.interp(
                    month_vals[wet_mask],
                    mod_q,
                    obs_q,
                    left=obs_q[0],
                    right=obs_q[-1],
                )
                out = np.maximum(out, 0.0)

            corrected.loc[month_mask, col] = out

    return corrected


def parse_variable_file(
    spec: VariableSpec,
    file_path: Path,
    num_sites: int,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    if spec.name == "pcp":
        return parse_pcp_file(file_path, num_sites)
    return parse_tmp_file(file_path, num_sites)


def format_output_lines(spec: VariableSpec, df: pd.DataFrame, num_sites: int) -> List[str]:
    if spec.name == "pcp":
        return [format_pcp_row(row, num_sites) for _, row in df.iterrows()]
    return [format_tmp_row(row, num_sites) for _, row in df.iterrows()]


def output_directory(input_dir: Path, method: str, output_root: Optional[Path] = None) -> Path:
    """Resolve the output directory for a bias-correction method."""
    if output_root is not None:
        if method == "monthly_ls":
            return output_root / f"{input_dir.name}_corrected"
        if method == "pentad_ls":
            return output_root / f"{input_dir.name}_corrected_pentad"
        if method == "qm":
            return output_root / f"{input_dir.name}_corrected_QM"
        raise ValueError(f"Unsupported method: {method}")

    if method == "monthly_ls":
        return Path(f"{input_dir}_corrected")
    if method == "pentad_ls":
        return Path(f"{input_dir}_corrected_pentad")
    if method == "qm":
        return Path(f"{input_dir}_corrected_QM")
    raise ValueError(f"Unsupported method: {method}")


def process_one_method_variable(
    spec: VariableSpec,
    method: str,
    input_dir: Path,
    obs_file_override: Optional[str | Path],
    num_sites: int,
    ref_start: int,
    ref_end: int,
    num_quantiles: int,
    zero_threshold: float,
    output_root: Optional[Path] = None,
) -> List[Path]:
    """Run one bias-correction method for one variable and return written file paths."""
    obs_file = Path(obs_file_override) if obs_file_override else Path(spec.obs_file)
    if not obs_file.exists():
        print(f"ERROR: observed file not found: {obs_file}")
        return []

    model_files = sorted(glob.glob(str(input_dir / f"*{spec.extension}")))
    if not model_files:
        print(f"ERROR: no model files found for {spec.name} in {input_dir}")
        return []

    print("\n" + "=" * 90)
    print(f"Running {method} for variable={spec.name}")
    print(f"Observed file: {obs_file}")
    print(f"Stations: {num_sites}")
    print(f"Model files: {len(model_files)}")
    print(f"Reference years: {ref_start}-{ref_end}")
    print("=" * 90)

    obs_df, obs_header, value_cols = parse_variable_file(spec, obs_file, num_sites)
    obs_ref = obs_df[(obs_df["Year"] >= ref_start) & (obs_df["Year"] <= ref_end)].copy()

    if obs_ref.empty:
        print(f"ERROR: no observed data in reference period for {spec.name}")
        return []

    out_dir = output_directory(input_dir, method, output_root=output_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Precompute observed quantiles once for QM methods.
    obs_quantiles = None
    if method == "qm":
        if spec.name == "pcp":
            obs_quantiles = build_monthly_quantiles_pcp(obs_ref, value_cols, num_quantiles, zero_threshold)
        else:
            obs_quantiles = build_monthly_quantiles_temp(obs_ref, value_cols, num_quantiles)

    written_paths: List[Path] = []
    for i, model_path_str in enumerate(model_files, start=1):
        model_path = Path(model_path_str)
        print(f"[{i}/{len(model_files)}] {model_path.name}")

        try:
            model_df, _, _ = parse_variable_file(spec, model_path, num_sites)
            model_ref = model_df[(model_df["Year"] >= ref_start) & (model_df["Year"] <= ref_end)].copy()

            if model_ref.empty:
                print("  skipped: no model data in reference period")
                continue

            if method in {"monthly_ls", "pentad_ls"}:
                period_col = "month" if method == "monthly_ls" else "pentad"
                factors = build_ls_correction_factors(
                    obs_ref=obs_ref,
                    model_ref=model_ref,
                    value_cols=value_cols,
                    period_col=period_col,
                    ls_mode=spec.ls_mode,
                )
                corrected_df = apply_ls(model_df, factors, value_cols, period_col, spec.ls_mode)

            elif method == "qm":
                assert obs_quantiles is not None
                if spec.name == "pcp":
                    model_quantiles = build_monthly_quantiles_pcp(model_ref, value_cols, num_quantiles, zero_threshold)
                    corrected_df = apply_monthly_qm_pcp(
                        model_df=model_df,
                        obs_quantiles=obs_quantiles,
                        model_quantiles=model_quantiles,
                        value_cols=value_cols,
                        zero_threshold=zero_threshold,
                    )
                else:
                    model_quantiles = build_monthly_quantiles_temp(model_ref, value_cols, num_quantiles)
                    corrected_df = apply_monthly_qm_temp(
                        model_df=model_df,
                        obs_quantiles=obs_quantiles,
                        model_quantiles=model_quantiles,
                        value_cols=value_cols,
                    )
            else:
                raise ValueError(f"Unsupported method: {method}")

            output_lines = format_output_lines(spec, corrected_df, num_sites)
            output_path = out_dir / model_path.name
            with output_path.open("w", encoding="ascii", newline="\n") as handle:
                for line in obs_header:
                    handle.write(line + "\n")
                for line in output_lines:
                    handle.write(line + "\n")

            written_paths.append(output_path)
            print(f"  wrote: {output_path}")

        except Exception as exc:
            print(f"  error: {model_path.name}: {exc}")

    return written_paths


def run_bias_correction(config: Optional[BiasCorrectionConfig] = None) -> Dict[str, List[Path]]:
    """Run unified SWAT bias correction across the requested methods and variables."""
    cfg = config or BiasCorrectionConfig()

    if cfg.variable not in {"pcp", "tmp", "both"}:
        raise ValueError("Invalid variable from config/CLI. Use pcp, tmp, or both.")
    if cfg.method not in {"monthly_ls", "pentad_ls", "qm", "all"}:
        raise ValueError("Invalid method from config/CLI. Use monthly_ls, pentad_ls, qm, or all.")

    input_dir = Path(cfg.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_root = Path(cfg.output_dir) if cfg.output_dir is not None else None
    variables = list(ALL_BIAS_VARIABLES) if cfg.variable == "both" else [cfg.variable]
    methods = list(ALL_BIAS_METHODS) if cfg.method == "all" else [cfg.method]

    num_sites_by_var = {
        "pcp": int(cfg.num_sites_pcp) if cfg.num_sites_pcp is not None else int(cfg.default_num_sites_pcp),
        "tmp": int(cfg.num_sites_tmp) if cfg.num_sites_tmp is not None else int(cfg.default_num_sites_tmp),
    }

    if cfg.auto_detect_sites:
        if cfg.num_sites_pcp is None:
            pcp_guess = parse_sites_from_header(Path(cfg.obs_pcp))
            if pcp_guess is not None:
                num_sites_by_var["pcp"] = pcp_guess
        if cfg.num_sites_tmp is None:
            tmp_guess = parse_sites_from_header(Path(cfg.obs_tmp))
            if tmp_guess is not None:
                num_sites_by_var["tmp"] = tmp_guess

    outputs: Dict[str, List[Path]] = {}
    for method in methods:
        method_outputs: List[Path] = []
        for var in variables:
            spec = VARIABLES[var]
            written = process_one_method_variable(
                spec=spec,
                method=method,
                input_dir=input_dir,
                obs_file_override=cfg.obs_pcp if var == "pcp" else cfg.obs_tmp,
                num_sites=num_sites_by_var[var],
                ref_start=int(cfg.ref_start),
                ref_end=int(cfg.ref_end),
                num_quantiles=int(cfg.num_quantiles),
                zero_threshold=float(cfg.zero_threshold),
                output_root=output_root,
            )
            method_outputs.extend(written)
        outputs[method] = method_outputs

    print("\nAll requested bias-correction jobs finished.")
    return outputs


def add_bias_correction_arguments(parser: argparse.ArgumentParser) -> None:
    """Register unified bias-correction arguments on an argparse parser."""
    parser.add_argument(
        "--config",
        default=None,
        help="Path to JSON/YAML config file.",
    )
    parser.add_argument(
        "--write-config-template",
        default=None,
        help="Write a config template (.json/.yml/.yaml) and exit.",
    )
    parser.add_argument(
        "--variable",
        choices=["pcp", "tmp", "both"],
        default=None,
        help="Variable type to process (default: both).",
    )
    parser.add_argument(
        "--method",
        choices=["monthly_ls", "pentad_ls", "qm", "all"],
        default=None,
        help="Bias correction method (default: all).",
    )
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Directory containing model *.pcp and/or *.tmp files (default: GDDP_CMIP6_PCP_TMP).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Optional parent directory for method output folders. "
            "When omitted, writes sibling folders <input-dir>_corrected, "
            "<input-dir>_corrected_pentad, and <input-dir>_corrected_QM."
        ),
    )
    parser.add_argument(
        "--obs-pcp",
        default=None,
        help="Override observed precipitation file (default: pcp1.pcp).",
    )
    parser.add_argument(
        "--obs-tmp",
        default=None,
        help="Override observed temperature file (default: tmp1.tmp).",
    )
    parser.add_argument(
        "--ref-start",
        type=int,
        default=None,
        help=f"Reference period start year (default: {DEFAULT_REFERENCE_START}).",
    )
    parser.add_argument(
        "--ref-end",
        type=int,
        default=None,
        help=f"Reference period end year (default: {DEFAULT_REFERENCE_END}).",
    )
    parser.add_argument(
        "--num-quantiles",
        type=int,
        default=None,
        help=f"Number of empirical quantiles for QM (default: {DEFAULT_NUM_QUANTILES}).",
    )
    parser.add_argument(
        "--zero-threshold",
        type=float,
        default=None,
        help=f"Precipitation dry-day threshold for QM (default: {DEFAULT_ZERO_THRESHOLD}).",
    )
    parser.add_argument(
        "--num-sites-pcp",
        type=int,
        default=None,
        help="Number of precipitation stations (overrides config/auto-detect).",
    )
    parser.add_argument(
        "--num-sites-tmp",
        type=int,
        default=None,
        help="Number of temperature stations (overrides config/auto-detect).",
    )
    parser.add_argument(
        "--no-auto-detect-sites",
        action="store_true",
        help="Disable auto-detection of station count from observed file header.",
    )


def build_bias_config_from_args(args: argparse.Namespace) -> BiasCorrectionConfig:
    """Resolve JSON/YAML config file + CLI overrides into a ``BiasCorrectionConfig``."""
    config: Dict[str, Any] = {}
    if args.config:
        config = load_config_file(Path(args.config))

    variable = args.variable or nested_get(config, ["variable"], DEFAULT_BIAS_CONFIG["variable"])
    method = args.method or nested_get(config, ["method"], DEFAULT_BIAS_CONFIG["method"])
    input_dir_raw = args.input_dir or nested_get(config, ["input_dir"], DEFAULT_BIAS_CONFIG["input_dir"])
    output_dir_raw = args.output_dir if args.output_dir is not None else nested_get(config, ["output_dir"], None)

    obs_pcp = args.obs_pcp or nested_get(config, ["obs_files", "pcp"], DEFAULT_BIAS_CONFIG["obs_files"]["pcp"])
    obs_tmp = args.obs_tmp or nested_get(config, ["obs_files", "tmp"], DEFAULT_BIAS_CONFIG["obs_files"]["tmp"])

    ref_start = args.ref_start
    if ref_start is None:
        ref_start = nested_get(config, ["reference_period", "start"], DEFAULT_BIAS_CONFIG["reference_period"]["start"])
    ref_end = args.ref_end
    if ref_end is None:
        ref_end = nested_get(config, ["reference_period", "end"], DEFAULT_BIAS_CONFIG["reference_period"]["end"])

    num_quantiles = args.num_quantiles
    if num_quantiles is None:
        num_quantiles = nested_get(config, ["qm", "num_quantiles"], DEFAULT_BIAS_CONFIG["qm"]["num_quantiles"])
    zero_threshold = args.zero_threshold
    if zero_threshold is None:
        zero_threshold = nested_get(config, ["qm", "zero_threshold"], DEFAULT_BIAS_CONFIG["qm"]["zero_threshold"])

    auto_detect_sites = nested_get(config, ["auto_detect_sites"], DEFAULT_BIAS_CONFIG["auto_detect_sites"])
    if args.no_auto_detect_sites:
        auto_detect_sites = False

    config_sites_pcp = nested_get(config, ["num_sites", "pcp"], DEFAULT_BIAS_CONFIG["num_sites"]["pcp"])
    config_sites_tmp = nested_get(config, ["num_sites", "tmp"], DEFAULT_BIAS_CONFIG["num_sites"]["tmp"])

    return BiasCorrectionConfig(
        variable=str(variable),
        method=str(method),
        input_dir=Path(str(input_dir_raw)),
        output_dir=Path(str(output_dir_raw)) if output_dir_raw is not None else None,
        obs_pcp=Path(str(obs_pcp)),
        obs_tmp=Path(str(obs_tmp)),
        ref_start=int(ref_start),
        ref_end=int(ref_end),
        num_quantiles=int(num_quantiles),
        zero_threshold=float(zero_threshold),
        num_sites_pcp=args.num_sites_pcp,
        num_sites_tmp=args.num_sites_tmp,
        default_num_sites_pcp=int(config_sites_pcp),
        default_num_sites_tmp=int(config_sites_tmp),
        auto_detect_sites=bool(auto_detect_sites),
    )


def run_bias_correction_from_args(args: argparse.Namespace) -> Optional[Dict[str, List[Path]]]:
    """Execute bias correction or write a config template from parsed CLI args."""
    if args.write_config_template:
        template_path = Path(args.write_config_template)
        write_config_template(template_path)
        print(f"Wrote config template: {template_path}")
        return None

    cfg = build_bias_config_from_args(args)
    return run_bias_correction(cfg)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified bias correction for SWAT precipitation and temperature model files."
    )
    add_bias_correction_arguments(parser)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    run_bias_correction_from_args(args)


if __name__ == "__main__":
    main()
