"""Shared data loading, factor detection, normalization, and temporal-scale aggregation."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from hydro_uq.config import ALL_SCALES, CANONICAL_Q_COL, DATE_COL, FACTOR_PRIORITY, SEASON_ORDER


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


def _select_source_q_columns(
    available_cols: Sequence[str],
    q_vars: Optional[Sequence[str]] = None,
) -> List[str]:
    """Select Q* flow columns from a file's column list, supporting canonical 'Q'."""
    all_q_cols = [c for c in available_cols if c.startswith("Q")]
    if not q_vars:
        return all_q_cols

    requested = list(dict.fromkeys(q_vars))
    selected = [c for c in all_q_cols if c in requested]
    if not selected and requested == [CANONICAL_Q_COL] and len(all_q_cols) == 1:
        return all_q_cols
    return selected


def normalize_q_columns(
    df: pd.DataFrame,
    q_vars: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Normalize a single Q* flow column (e.g. 'Q11', 'Q1', 'Q8') to canonical 'Q'.

    Preserves the original column name in ``df.attrs['q_source_map']`` so station
    display-name lookups and ``--q-vars`` references keep working seamlessly.
    When multiple Q* columns are present and selected, their original names are
    kept to avoid filename and column collisions.
    """
    selected = detect_q_columns(df, requested=q_vars)
    existing_map: Dict[str, str] = dict(df.attrs.get("q_source_map", {}))

    work = df
    if q_vars is not None:
        other_q = [c for c in work.columns if c.startswith("Q") and c not in selected]
        if other_q:
            work = work.drop(columns=other_q)

    if len(selected) == 1:
        col = selected[0]
        orig_name = existing_map.get(col, col)
        out = work.rename(columns={col: CANONICAL_Q_COL}) if col != CANONICAL_Q_COL else work
        out.attrs = dict(df.attrs)
        out.attrs["q_source_map"] = {CANONICAL_Q_COL: orig_name}
        return out

    out = work
    out.attrs = dict(df.attrs)
    out.attrs["q_source_map"] = {c: existing_map.get(c, c) for c in selected}
    return out


def resolve_station_label(
    q_var: str,
    station_names: Optional[Dict[str, str]] = None,
    q_source_map: Optional[Dict[str, str]] = None,
) -> str:
    """Resolve a human-readable display label for a Q variable.

    Checks ``station_names`` for ``q_var`` (e.g. ``'Q'``) first, then falls back to
    the original source column name recorded in ``q_source_map`` (e.g. ``'Q11'``),
    and finally returns ``q_var``.
    """
    if station_names:
        if q_var in station_names:
            return station_names[q_var]
        if q_source_map:
            orig = q_source_map.get(q_var)
            if orig and orig in station_names:
                return station_names[orig]
    return q_var


def load_ensemble_data(
    file_path: str | Path,
    q_vars: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load combined hydrologic projection ensemble data from Parquet or CSV.

    Only reads required columns (date, uncertainty factors, and Q* variables)
    to keep memory usage low on multi-million-row Parquet datasets. When a single
    subbasin flow column (e.g. ``Q1``, ``Q8``, ``Q11``) is loaded, it is
    automatically normalized to ``Q`` so downstream UQ tables and figure
    filenames consistently use ``Q``.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".parquet":
        schema_names = pq.ParquetFile(path).schema.names
        base_cols = [c for c in [DATE_COL] + FACTOR_PRIORITY if c in schema_names]
        q_cols = _select_source_q_columns(schema_names, q_vars=q_vars)
        keep_cols = base_cols + q_cols
        df = pd.read_parquet(path, columns=keep_cols)
    else:
        header_cols = list(pd.read_csv(path, nrows=0).columns)
        base_cols = [c for c in [DATE_COL] + FACTOR_PRIORITY if c in header_cols]
        q_cols = _select_source_q_columns(header_cols, q_vars=q_vars)
        keep_cols = base_cols + q_cols
        df = pd.read_csv(path, usecols=keep_cols)

    if DATE_COL not in df.columns:
        raise ValueError(f"Input file '{path}' must contain a '{DATE_COL}' column.")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df["year"] = df[DATE_COL].dt.year.astype(np.int16)
    df["month"] = df[DATE_COL].dt.month.astype(np.int8)
    df["dayofyear"] = df[DATE_COL].dt.dayofyear.astype(np.int16)
    df["season"] = df["month"].map(MONTH_TO_SEASON)
    return normalize_q_columns(df)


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
    """Detect flow (Q*) columns present in the dataset.

    Supports both canonical ``'Q'`` and original source column names recorded in
    ``df.attrs['q_source_map']`` (e.g. ``'Q11'`` after single-column normalization).
    """
    available = sorted(c for c in df.columns if c.startswith("Q"))
    if not available:
        raise ValueError("No Q* flow columns found in input dataset.")
    if requested:
        source_map: Dict[str, str] = df.attrs.get("q_source_map", {})
        reverse_map = {orig: canonical for canonical, orig in source_map.items()}
        selected: List[str] = []
        for req in requested:
            if req in df.columns:
                col = req
            elif req in reverse_map and reverse_map[req] in df.columns:
                col = reverse_map[req]
            elif req == CANONICAL_Q_COL and len(available) == 1:
                col = available[0]
            else:
                continue
            if col not in selected:
                selected.append(col)
        if not selected:
            raise ValueError(
                f"None of the requested Q variables {list(requested)} exist in dataset. "
                f"Available Q columns: {available}"
            )
        return selected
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
    out.attrs = dict(df.attrs)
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
