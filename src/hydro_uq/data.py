"""Shared data loading, factor detection, normalization, and temporal-scale aggregation."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from hydro_uq.config import ALL_SCALES, DATE_COL, FACTOR_PRIORITY, SEASON_ORDER


MONTH_TO_SEASON: Dict[int, str] = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall",
}


def resolve_n_jobs(requested_n_jobs: Optional[int] = None, cpu_fraction: float = 0.8) -> int:
    """Resolve worker count from an explicit n_jobs value or CPU fraction."""
    total_cpus = os.cpu_count() or 1
    if requested_n_jobs is not None:
        return max(1, min(int(requested_n_jobs), total_cpus))
    fraction = max(0.01, min(float(cpu_fraction), 1.0))
    return max(1, min(total_cpus, int(math.floor(total_cpus * fraction))))


def load_ensemble_data(
    file_path: str | Path,
    q_vars: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load combined hydrologic projection ensemble data from Parquet or CSV.

    Only reads required columns (date, uncertainty factors, and Q* variables)
    to keep memory usage low on multi-million-row Parquet datasets.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    requested_q = set(q_vars) if q_vars else None
    suffix = path.suffix.lower()

    if suffix == ".parquet":
        schema_names = pq.ParquetFile(path).schema.names
        base_cols = [c for c in [DATE_COL] + FACTOR_PRIORITY if c in schema_names]
        q_cols = [
            c for c in schema_names
            if c.startswith("Q") and (requested_q is None or c in requested_q)
        ]
        keep_cols = base_cols + q_cols
        df = pd.read_parquet(path, columns=keep_cols)
    else:
        header_cols = list(pd.read_csv(path, nrows=0).columns)
        base_cols = [c for c in [DATE_COL] + FACTOR_PRIORITY if c in header_cols]
        q_cols = [
            c for c in header_cols
            if c.startswith("Q") and (requested_q is None or c in requested_q)
        ]
        keep_cols = base_cols + q_cols
        df = pd.read_csv(path, usecols=keep_cols)

    if DATE_COL not in df.columns:
        raise ValueError(f"Input file '{path}' must contain a '{DATE_COL}' column.")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df["year"] = df[DATE_COL].dt.year.astype(np.int16)
    df["month"] = df[DATE_COL].dt.month.astype(np.int8)
    df["dayofyear"] = df[DATE_COL].dt.dayofyear.astype(np.int16)
    df["season"] = df["month"].map(MONTH_TO_SEASON)
    return df


def detect_factor_columns(df: pd.DataFrame) -> List[str]:
    """Detect available uncertainty factor columns in canonical decomposition order."""
    factors: List[str] = [c for c in ["SSP", "CM"] if c in df.columns]
    if "BC" in df.columns:
        factors.append("BC")
    elif "scenario" in df.columns:
        factors.append("scenario")
    if "HM" in df.columns:
        factors.append("HM")
    return factors


def detect_q_columns(df: pd.DataFrame, requested: Optional[Sequence[str]] = None) -> List[str]:
    """Detect flow (Q*) columns present in the dataset."""
    available = sorted(c for c in df.columns if c.startswith("Q"))
    if requested:
        selected = [c for c in requested if c in df.columns]
        if not selected:
            raise ValueError(
                f"None of the requested Q variables {list(requested)} exist in dataset. "
                f"Available Q columns: {available}"
            )
        return selected
    if not available:
        raise ValueError("No Q* flow columns found in input dataset.")
    return available


def normalize_ssp_series(series: pd.Series) -> pd.Series:
    """Normalize SSP strings (e.g. 'SSP2-4.5', 'ssp245') to canonical keys."""
    s = series.astype(str).str.lower()
    out = s.copy()
    out[s.str.contains("245", regex=False, na=False)] = "ssp245"
    out[s.str.contains("585", regex=False, na=False)] = "ssp585"
    return out


def normalize_ensemble_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized SSP_norm, CM_norm, BC_norm, HM_norm helper columns."""
    out = df.copy()
    out["SSP_norm"] = normalize_ssp_series(out["SSP"]) if "SSP" in out.columns else "ssp245"
    out["CM_norm"] = out["CM"].astype(str) if "CM" in out.columns else "default_cm"
    if "BC" in out.columns:
        out["BC_norm"] = out["BC"].astype(str)
    elif "scenario" in out.columns:
        out["BC_norm"] = out["scenario"].astype(str)
    else:
        out["BC_norm"] = "default_bc"
    out["HM_norm"] = out["HM"].astype(str) if "HM" in out.columns else "default_hm"
    return out


def aggregate_temporal_scales(
    df: pd.DataFrame,
    factors: Sequence[str],
    q_vars: Sequence[str],
    scales: Optional[Iterable[str]] = None,
    start_year: int = 2015,
) -> Dict[str, pd.DataFrame]:
    """Aggregate daily ensemble data to each requested temporal scale.

    All uncertainty quantification methods (Hierarchical, Random Forest, GAM Spline)
    consume these identical scale DataFrames so comparisons are strictly apples-to-apples:
      - monthly_mean / monthly_max: grouped by (year, month, *factors)
      - seasonal_mean / seasonal_max: grouped by (year, season, *factors)
      - annual_mean / annual_max: grouped by (year, *factors)
      - doy: grouped by (dayofyear, *factors) averaged across years
    """
    requested_scales = set(scales) if scales is not None else set(ALL_SCALES)
    factors_list = list(factors)
    q_list = list(q_vars)

    work = df[df["year"] >= start_year] if start_year is not None else df
    keep_cols = list(dict.fromkeys(["year", "month", "season", "dayofyear"] + factors_list + q_list))
    work = work[keep_cols].copy()

    # Use categoricals for factor columns to accelerate multi-million-row groupbys
    for col in factors_list + ["season"]:
        if col in work.columns and not isinstance(work[col].dtype, pd.CategoricalDtype):
            work[col] = work[col].astype("category")

    aggregations: Dict[str, pd.DataFrame] = {}

    def _agg(group_cols: List[str], func: str) -> pd.DataFrame:
        grouped = work.groupby(group_cols, observed=True, as_index=False)[q_list]
        res = grouped.mean() if func == "mean" else grouped.max()
        # Convert categoricals back to plain strings for downstream encoders/serialization
        for col in group_cols:
            if isinstance(res[col].dtype, pd.CategoricalDtype):
                res[col] = res[col].astype(str)
        return res

    if "monthly_mean" in requested_scales:
        aggregations["monthly_mean"] = _agg(["year", "month"] + factors_list, "mean")
    if "monthly_max" in requested_scales:
        aggregations["monthly_max"] = _agg(["year", "month"] + factors_list, "max")
    if "seasonal_mean" in requested_scales:
        aggregations["seasonal_mean"] = _agg(["year", "season"] + factors_list, "mean")
    if "seasonal_max" in requested_scales:
        aggregations["seasonal_max"] = _agg(["year", "season"] + factors_list, "max")
    if "annual_mean" in requested_scales:
        aggregations["annual_mean"] = _agg(["year"] + factors_list, "mean")
    if "annual_max" in requested_scales:
        aggregations["annual_max"] = _agg(["year"] + factors_list, "max")
    if "doy" in requested_scales:
        aggregations["doy"] = _agg(["dayofyear"] + factors_list, "mean")

    return aggregations


def scale_unit_spec(scale_name: str, df_scale: pd.DataFrame) -> Tuple[str, List]:
    """Return (unit_column, ordered_unit_values) for a temporal scale."""
    if scale_name in ("monthly_mean", "monthly_max"):
        return "month", sorted(int(v) for v in df_scale["month"].dropna().unique())
    if scale_name in ("seasonal_mean", "seasonal_max"):
        present = set(df_scale["season"].dropna().astype(str).unique())
        return "season", [s for s in SEASON_ORDER if s in present]
    if scale_name in ("annual_mean", "annual_max"):
        return "year", sorted(int(v) for v in df_scale["year"].dropna().unique())
    if scale_name == "doy":
        return "dayofyear", sorted(int(v) for v in df_scale["dayofyear"].dropna().unique())
    raise ValueError(f"Unsupported temporal scale: {scale_name}")
