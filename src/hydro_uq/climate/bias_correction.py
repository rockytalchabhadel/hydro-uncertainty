"""Unified bias-correction workflow for SWAT-style precipitation and temperature files.

Supported methods:
- ``monthly_ls``: Monthly linear scaling
- ``pentad_ls``: Pentad (5-day) linear scaling
- ``qm``: Empirical quantile mapping with wet-day frequency adjustment (Gudmundsson et al., 2012)
  and optional non-clamping linear tail extrapolation (monthly or overall scope)
- ``eqm_lin``: Hybrid Empirical Quantile Mapping for Extremes (EQM-LIN; Holthuijzen et al., 2022;
  Rahimi, Talchabhadel et al., 2024, Earth's Future, doi:10.1029/2024EF004531)

Supported variables:
- ``pcp``: precipitation (``*.pcp``), multiplicative LS and wet-day-frequency-adjusted QM / EQM-LIN
- ``tmp``: temperature (``*.tmp``), additive LS and empirical temperature QM / EQM-LIN

Examples:
    hydro-uq bias-correct --variable both --method all
    hydro-uq bias-correct --variable pcp --method qm
    hydro-uq bias-correct --variable both --method eqm_lin --qm-scope monthly
    hydro-uq bias-correct --variable tmp --method pentad_ls --input-dir GDDP_CMIP6_PCP_TMP
    hydro-uq bias-correct --config bias_config.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_REFERENCE_START = 1985
DEFAULT_REFERENCE_END = 2014
DEFAULT_NUM_QUANTILES = 100
DEFAULT_EQMLIN_NUM_QUANTILES = 1001
DEFAULT_ZERO_THRESHOLD = 0.1
DEFAULT_NUM_SITES = 11
DEFAULT_QM_SCOPE = "monthly"
DEFAULT_TAIL_EXTRAPOLATION = "linear"
DEFAULT_EQMLIN_FALLBACK_QTHRESH = 0.95

ALL_BIAS_METHODS: List[str] = ["monthly_ls", "pentad_ls", "qm", "eqm_lin"]
ALL_BIAS_VARIABLES: List[str] = ["pcp", "tmp"]
ALL_QM_SCOPES: List[str] = ["monthly", "overall"]
ALL_TAIL_MODES: List[str] = ["linear", "clamp"]

DEFAULT_BIAS_CONFIG: Dict[str, Any] = {
    "variable": "both",
    "method": "all",
    "input_dir": "GDDP_CMIP6_PCP_TMP",
    "obs_files": {"pcp": "pcp1.pcp", "tmp": "tmp1.tmp"},
    "reference_period": {"start": DEFAULT_REFERENCE_START, "end": DEFAULT_REFERENCE_END},
    "qm": {
        "num_quantiles": DEFAULT_NUM_QUANTILES,
        "zero_threshold": DEFAULT_ZERO_THRESHOLD,
        "scope": DEFAULT_QM_SCOPE,
        "wet_day_freq_adjust": True,
        "tail_extrapolation": DEFAULT_TAIL_EXTRAPOLATION,
        "eqmlin_qthresh": None,
    },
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
    qm_scope: str = DEFAULT_QM_SCOPE
    wet_day_freq_adjust: bool = True
    tail_extrapolation: str = DEFAULT_TAIL_EXTRAPOLATION
    eqmlin_qthresh: Optional[float] = None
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
    df["pentad"] = np.minimum(((df["Jday"] - 1) // 5) + 1, 73).astype(int)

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
    df["pentad"] = np.minimum(((df["Jday"] - 1) // 5) + 1, 73).astype(int)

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


def fit_qmap_quant_1d(
    obs: np.ndarray,
    mod: np.ndarray,
    is_pcp: bool,
    zero_threshold: float = DEFAULT_ZERO_THRESHOLD,
    num_quantiles: int = DEFAULT_NUM_QUANTILES,
    wet_day_freq_adjust: bool = True,
) -> Dict[str, Any]:
    """Fit empirical quantile mapping transfer function (``qmap::fitQmapQUANT``).

    When ``is_pcp`` and ``wet_day_freq_adjust`` are True, computes the observed dry-day
    fraction ``p0_obs = P(obs < zero_threshold)`` and sets the model wet-day cutoff to
    ``w_mod = Q_mod(p0_obs)`` (Gudmundsson et al., 2012), preventing wet-day drizzle
    frequency inflation when coarse GCM grids have more wet days than point/high-res obs.
    """
    obs_clean = obs[np.isfinite(obs)]
    mod_clean = mod[np.isfinite(mod)]
    n_q = max(2, int(num_quantiles))
    probs = np.linspace(0.0, 1.0, n_q)

    if is_pcp:
        if len(obs_clean) == 0 or len(mod_clean) == 0:
            return {
                "w_mod": float(zero_threshold),
                "modq": np.array([0.0, 1.0]),
                "fitq": np.array([0.0, 0.0]),
                "probs": probs,
            }
        if wet_day_freq_adjust:
            p0_obs = float(np.mean(obs_clean < zero_threshold))
            if p0_obs >= 1.0:
                return {
                    "w_mod": float("inf"),
                    "modq": np.array([0.0, 1.0]),
                    "fitq": np.array([0.0, 0.0]),
                    "probs": probs,
                }
            w_mod = float(np.quantile(mod_clean, p0_obs)) if p0_obs > 0.0 else 0.0
            # Guard against exact-zero ties in model when obs has dry days: ensure w_mod >= zero_threshold if mod is all 0
            if p0_obs > 0.0 and w_mod <= 0.0:
                w_mod = float(zero_threshold)
        else:
            w_mod = float(zero_threshold)

        obs_wet = obs_clean[obs_clean >= zero_threshold]
        mod_wet = mod_clean[mod_clean >= w_mod]
        if len(obs_wet) == 0 or len(mod_wet) == 0:
            return {
                "w_mod": w_mod,
                "modq": np.array([0.0, 1.0]),
                "fitq": np.array([0.0, 0.0]),
                "probs": probs,
            }
        modq = np.quantile(mod_wet, probs)
        fitq = np.quantile(obs_wet, probs)
        return {"w_mod": w_mod, "modq": modq, "fitq": fitq, "probs": probs}

    if len(obs_clean) == 0 or len(mod_clean) == 0:
        return {
            "w_mod": -float("inf"),
            "modq": np.array([0.0, 1.0]),
            "fitq": np.array([0.0, 1.0]),
            "probs": probs,
        }
    modq = np.quantile(mod_clean, probs)
    fitq = np.quantile(obs_clean, probs)
    return {"w_mod": -float("inf"), "modq": modq, "fitq": fitq, "probs": probs}


def apply_qmap_1d(
    vals: np.ndarray,
    tf: Dict[str, Any],
    is_pcp: bool,
    tail_extrapolation: str = DEFAULT_TAIL_EXTRAPOLATION,
    q_thresh: Optional[float] = None,
    x_thresh_hi: Optional[float] = None,
) -> np.ndarray:
    """Apply EQM (``q_thresh=None``) or EQM-LIN (``q_thresh`` in (0, 1)) to a 1D array."""
    modq = tf["modq"]
    fitq = tf["fitq"]
    probs = tf["probs"]
    w_mod = tf["w_mod"]
    arr = np.asarray(vals, dtype=float)
    out = np.empty_like(arr, dtype=float)

    if is_pcp:
        dry = ~np.isfinite(arr) | (arr < w_mod)
        out[dry] = 0.0
        wet = ~dry
        if not np.any(wet):
            return out
        x = arr[wet]
        if q_thresh is not None:
            # EQM-LIN (Holthuijzen et al., 2022; Rahimi, Talchabhadel et al., 2024)
            if x_thresh_hi is None:
                idx_hi = min(int(np.searchsorted(probs, q_thresh, side="left")), len(modq) - 1)
            else:
                idx_hi = min(int(np.searchsorted(modq, x_thresh_hi, side="left")), len(modq) - 1)
            x_hi = float(modq[idx_hi])
            delta_hi = float(fitq[idx_hi] - modq[idx_hi])
            y = np.interp(x, modq, fitq, left=fitq[0], right=fitq[-1])
            hi_mask = x >= x_hi
            if np.any(hi_mask):
                y[hi_mask] = x[hi_mask] + delta_hi
        else:
            y = np.interp(x, modq, fitq, left=fitq[0], right=fitq[-1])
            if tail_extrapolation == "linear":
                hi_mask = x > modq[-1]
                if np.any(hi_mask):
                    y[hi_mask] = x[hi_mask] + (fitq[-1] - modq[-1])
        out[wet] = np.maximum(y, 0.0)
        return out

    # Temperature (continuous, symmetric upper & lower tails)
    out = np.interp(arr, modq, fitq, left=fitq[0], right=fitq[-1])
    if q_thresh is not None:
        idx_hi = min(int(np.searchsorted(probs, q_thresh, side="left")), len(modq) - 1)
        idx_lo = max(int(np.searchsorted(probs, 1.0 - q_thresh, side="right")) - 1, 0)
        x_hi, delta_hi = float(modq[idx_hi]), float(fitq[idx_hi] - modq[idx_hi])
        x_lo, delta_lo = float(modq[idx_lo]), float(fitq[idx_lo] - modq[idx_lo])
        hi_mask = arr >= x_hi
        lo_mask = arr <= x_lo
        if np.any(hi_mask):
            out[hi_mask] = arr[hi_mask] + delta_hi
        if np.any(lo_mask):
            out[lo_mask] = arr[lo_mask] + delta_lo
    elif tail_extrapolation == "linear":
        hi_mask = arr > modq[-1]
        lo_mask = arr < modq[0]
        if np.any(hi_mask):
            out[hi_mask] = arr[hi_mask] + (fitq[-1] - modq[-1])
        if np.any(lo_mask):
            out[lo_mask] = arr[lo_mask] + (fitq[0] - modq[0])
    return out


def select_eqmlin_threshold_cv(
    obs_ref: pd.DataFrame,
    model_ref: pd.DataFrame,
    value_cols: Sequence[str],
    is_pcp: bool,
    qm_scope: str = DEFAULT_QM_SCOPE,
    zero_threshold: float = DEFAULT_ZERO_THRESHOLD,
    num_quantiles: int = DEFAULT_EQMLIN_NUM_QUANTILES,
    wet_day_freq_adjust: bool = True,
    candidates: Optional[Sequence[float]] = None,
) -> float:
    """Select EQM-LIN transition threshold ``Q_thresh`` via 5-fold contiguous-year CV minimizing MAE95.

    Matches Holthuijzen et al. (2022) ``FindThreshold.R``. Falls back to
    ``DEFAULT_EQMLIN_FALLBACK_QTHRESH`` (0.95) when fewer than 5 reference years exist.
    """
    years = sorted(set(obs_ref["Year"].unique()).intersection(set(model_ref["Year"].unique())))
    if len(years) < 5:
        return DEFAULT_EQMLIN_FALLBACK_QTHRESH

    cand_list = list(candidates) if candidates is not None else [round(x, 2) for x in np.arange(0.65, 0.96, 0.05)]
    folds = [set(f) for f in np.array_split(years, 5)]
    q_eval = np.linspace(0.95, 0.999, 50)
    # Sample up to 3 evenly spaced station columns for fast CV selection
    cols = list(value_cols)
    if len(cols) > 3:
        idxs = sorted({0, len(cols) // 2, len(cols) - 1})
        cols = [cols[idx] for idx in idxs]

    best_q = DEFAULT_EQMLIN_FALLBACK_QTHRESH
    best_mae95 = float("inf")
    for qt in cand_list:
        col_maes = []
        for col in cols:
            preds = []
            trues = []
            for f_set in folds:
                o_tr = obs_ref[~obs_ref["Year"].isin(f_set)]
                m_tr = model_ref[~model_ref["Year"].isin(f_set)]
                o_te = obs_ref[obs_ref["Year"].isin(f_set)]
                m_te = model_ref[model_ref["Year"].isin(f_set)]
                if o_tr.empty or m_tr.empty or o_te.empty or m_te.empty:
                    continue

                if qm_scope == "overall":
                    tf = fit_qmap_quant_1d(
                        o_tr[col].to_numpy(dtype=float),
                        m_tr[col].to_numpy(dtype=float),
                        is_pcp=is_pcp,
                        zero_threshold=zero_threshold,
                        num_quantiles=num_quantiles,
                        wet_day_freq_adjust=wet_day_freq_adjust,
                    )
                    p = apply_qmap_1d(m_te[col].to_numpy(dtype=float), tf, is_pcp=is_pcp, q_thresh=qt)
                else:
                    p = np.empty(len(m_te), dtype=float)
                    x_global = None
                    if is_pcp:
                        mw = m_tr[col].to_numpy(dtype=float)
                        mw = mw[np.isfinite(mw) & (mw > 0.0)]
                        x_global = float(np.quantile(mw, qt)) if len(mw) > 0 else None
                    for month in range(1, 13):
                        te_mask = (m_te["month"] == month).to_numpy()
                        if not np.any(te_mask):
                            continue
                        om = o_tr[o_tr["month"] == month][col].to_numpy(dtype=float)
                        mm = m_tr[m_tr["month"] == month][col].to_numpy(dtype=float)
                        tf = fit_qmap_quant_1d(
                            om,
                            mm,
                            is_pcp=is_pcp,
                            zero_threshold=zero_threshold,
                            num_quantiles=num_quantiles,
                            wet_day_freq_adjust=wet_day_freq_adjust,
                        )
                        p[te_mask] = apply_qmap_1d(
                            m_te[col].to_numpy(dtype=float)[te_mask],
                            tf,
                            is_pcp=is_pcp,
                            q_thresh=qt,
                            x_thresh_hi=x_global,
                        )
                preds.append(p)
                trues.append(o_te[col].to_numpy(dtype=float))
            if preds:
                p_all = np.concatenate(preds)
                o_all = np.concatenate(trues)
                col_maes.append(float(np.mean(np.abs(np.quantile(p_all, q_eval) - np.quantile(o_all, q_eval)))))
        if col_maes:
            mean_mae = float(np.mean(col_maes))
            if mean_mae < best_mae95:
                best_mae95 = mean_mae
                best_q = qt
    return best_q


def apply_qm_or_eqmlin(
    obs_ref: pd.DataFrame,
    model_ref: pd.DataFrame,
    model_df: pd.DataFrame,
    value_cols: List[str],
    is_pcp: bool,
    qm_scope: str = DEFAULT_QM_SCOPE,
    num_quantiles: int = DEFAULT_NUM_QUANTILES,
    zero_threshold: float = DEFAULT_ZERO_THRESHOLD,
    wet_day_freq_adjust: bool = True,
    tail_extrapolation: str = DEFAULT_TAIL_EXTRAPOLATION,
    q_thresh: Optional[float] = None,
) -> pd.DataFrame:
    """Apply wet-day-frequency-adjusted QM or EQM-LIN in monthly or overall scope."""
    if qm_scope not in {"monthly", "overall"}:
        raise ValueError(f"Unsupported qm_scope: {qm_scope!r}. Use 'monthly' or 'overall'.")
    if tail_extrapolation not in {"linear", "clamp"}:
        raise ValueError(f"Unsupported tail_extrapolation: {tail_extrapolation!r}. Use 'linear' or 'clamp'.")

    corrected = model_df.copy()
    if qm_scope == "overall":
        for col in value_cols:
            tf = fit_qmap_quant_1d(
                obs=obs_ref[col].to_numpy(dtype=float),
                mod=model_ref[col].to_numpy(dtype=float),
                is_pcp=is_pcp,
                zero_threshold=zero_threshold,
                num_quantiles=num_quantiles,
                wet_day_freq_adjust=wet_day_freq_adjust,
            )
            corrected[col] = apply_qmap_1d(
                vals=corrected[col].to_numpy(dtype=float),
                tf=tf,
                is_pcp=is_pcp,
                tail_extrapolation=tail_extrapolation,
                q_thresh=q_thresh,
            )
        return corrected

    # Monthly scope: for EQM-LIN precip, compute global wet-day threshold per site (Holthuijzen 2022)
    x_global_by_col: Dict[str, Optional[float]] = {}
    for col in value_cols:
        if is_pcp and q_thresh is not None:
            mw = model_ref[col].to_numpy(dtype=float)
            mw = mw[np.isfinite(mw) & (mw > 0.0)]
            x_global_by_col[col] = float(np.quantile(mw, q_thresh)) if len(mw) > 0 else None
        else:
            x_global_by_col[col] = None

    for month in range(1, 13):
        month_mask = (corrected["month"] == month).to_numpy()
        if not np.any(month_mask):
            continue
        obs_m = obs_ref[obs_ref["month"] == month]
        mod_m = model_ref[model_ref["month"] == month]
        for col in value_cols:
            tf = fit_qmap_quant_1d(
                obs=obs_m[col].to_numpy(dtype=float),
                mod=mod_m[col].to_numpy(dtype=float),
                is_pcp=is_pcp,
                zero_threshold=zero_threshold,
                num_quantiles=num_quantiles,
                wet_day_freq_adjust=wet_day_freq_adjust,
            )
            corrected.loc[month_mask, col] = apply_qmap_1d(
                vals=corrected.loc[month_mask, col].to_numpy(dtype=float),
                tf=tf,
                is_pcp=is_pcp,
                tail_extrapolation=tail_extrapolation,
                q_thresh=q_thresh,
                x_thresh_hi=x_global_by_col[col],
            )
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
    tail_extrapolation: str = DEFAULT_TAIL_EXTRAPOLATION,
) -> pd.DataFrame:
    corrected = model_df.copy()

    for month in range(1, 13):
        month_mask = corrected["month"] == month
        if not month_mask.any():
            continue

        for col in value_cols:
            obs_q = obs_quantiles[month][col]
            mod_q = model_quantiles[month][col]
            vals = corrected.loc[month_mask, col].to_numpy(dtype=float)
            mapped = np.interp(vals, mod_q, obs_q, left=obs_q[0], right=obs_q[-1])
            if tail_extrapolation == "linear":
                hi_mask = vals > mod_q[-1]
                lo_mask = vals < mod_q[0]
                if np.any(hi_mask):
                    mapped[hi_mask] = vals[hi_mask] + (obs_q[-1] - mod_q[-1])
                if np.any(lo_mask):
                    mapped[lo_mask] = vals[lo_mask] + (obs_q[0] - mod_q[0])
            corrected.loc[month_mask, col] = mapped

    return corrected


def apply_monthly_qm_pcp(
    model_df: pd.DataFrame,
    obs_quantiles: Dict[int, Dict[str, np.ndarray]],
    model_quantiles: Dict[int, Dict[str, np.ndarray]],
    value_cols: List[str],
    zero_threshold: float,
    model_wet_thresholds: Optional[Dict[int, Dict[str, float]]] = None,
    tail_extrapolation: str = DEFAULT_TAIL_EXTRAPOLATION,
) -> pd.DataFrame:
    corrected = model_df.copy()

    for month in range(1, 13):
        month_mask = corrected["month"] == month
        if not month_mask.any():
            continue

        for col in value_cols:
            obs_q = obs_quantiles[month][col]
            mod_q = model_quantiles[month][col]
            w_mod = (
                model_wet_thresholds[month][col]
                if model_wet_thresholds is not None
                else zero_threshold
            )

            month_vals = corrected.loc[month_mask, col].to_numpy(dtype=float)
            wet_mask = month_vals >= w_mod
            out = np.zeros_like(month_vals, dtype=float)

            if wet_mask.any():
                x = month_vals[wet_mask]
                y = np.interp(x, mod_q, obs_q, left=obs_q[0], right=obs_q[-1])
                if tail_extrapolation == "linear":
                    hi_mask = x > mod_q[-1]
                    if np.any(hi_mask):
                        y[hi_mask] = x[hi_mask] + (obs_q[-1] - mod_q[-1])
                out[wet_mask] = np.maximum(y, 0.0)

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
    suffix_map = {
        "monthly_ls": "_corrected",
        "pentad_ls": "_corrected_pentad",
        "qm": "_corrected_QM",
        "eqm_lin": "_corrected_EQMLIN",
    }
    if method not in suffix_map:
        raise ValueError(f"Unsupported method: {method}")
    suffix = suffix_map[method]
    if output_root is not None:
        return output_root / f"{input_dir.name}{suffix}"
    return Path(f"{input_dir}{suffix}")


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
    qm_scope: str = DEFAULT_QM_SCOPE,
    wet_day_freq_adjust: bool = True,
    tail_extrapolation: str = DEFAULT_TAIL_EXTRAPOLATION,
    eqmlin_qthresh: Optional[float] = None,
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
    if method in {"qm", "eqm_lin"}:
        print(
            f"QM options: scope={qm_scope}, wet_day_freq_adjust={wet_day_freq_adjust}, "
            f"tail_extrapolation={tail_extrapolation}, eqmlin_qthresh={eqmlin_qthresh or 'auto-cv'}"
        )
    print("=" * 90)

    obs_df, obs_header, value_cols = parse_variable_file(spec, obs_file, num_sites)
    obs_ref = obs_df[(obs_df["Year"] >= ref_start) & (obs_df["Year"] <= ref_end)].copy()

    if obs_ref.empty:
        print(f"ERROR: no observed data in reference period for {spec.name}")
        return []

    out_dir = output_directory(input_dir, method, output_root=output_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_pcp = spec.name == "pcp"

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
                corrected_df = apply_qm_or_eqmlin(
                    obs_ref=obs_ref,
                    model_ref=model_ref,
                    model_df=model_df,
                    value_cols=value_cols,
                    is_pcp=is_pcp,
                    qm_scope=qm_scope,
                    num_quantiles=num_quantiles,
                    zero_threshold=zero_threshold,
                    wet_day_freq_adjust=wet_day_freq_adjust,
                    tail_extrapolation=tail_extrapolation,
                    q_thresh=None,
                )

            elif method == "eqm_lin":
                n_q = max(int(num_quantiles), DEFAULT_EQMLIN_NUM_QUANTILES)
                if eqmlin_qthresh is not None:
                    q_thresh = float(eqmlin_qthresh)
                else:
                    q_thresh = select_eqmlin_threshold_cv(
                        obs_ref=obs_ref,
                        model_ref=model_ref,
                        value_cols=value_cols,
                        is_pcp=is_pcp,
                        qm_scope=qm_scope,
                        zero_threshold=zero_threshold,
                        num_quantiles=n_q,
                        wet_day_freq_adjust=wet_day_freq_adjust,
                    )
                    print(f"  EQM-LIN CV-selected Q_thresh={q_thresh:.2f}")
                corrected_df = apply_qm_or_eqmlin(
                    obs_ref=obs_ref,
                    model_ref=model_ref,
                    model_df=model_df,
                    value_cols=value_cols,
                    is_pcp=is_pcp,
                    qm_scope=qm_scope,
                    num_quantiles=n_q,
                    zero_threshold=zero_threshold,
                    wet_day_freq_adjust=wet_day_freq_adjust,
                    tail_extrapolation="linear",
                    q_thresh=q_thresh,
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
    valid_methods = set(ALL_BIAS_METHODS) | {"all"}
    if cfg.method not in valid_methods:
        raise ValueError(
            f"Invalid method from config/CLI: {cfg.method!r}. Use {', '.join(ALL_BIAS_METHODS)}, or all."
        )
    if cfg.qm_scope not in ALL_QM_SCOPES:
        raise ValueError(f"Invalid qm_scope: {cfg.qm_scope!r}. Use 'monthly' or 'overall'.")
    if cfg.tail_extrapolation not in ALL_TAIL_MODES:
        raise ValueError(f"Invalid tail_extrapolation: {cfg.tail_extrapolation!r}. Use 'linear' or 'clamp'.")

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
                qm_scope=cfg.qm_scope,
                wet_day_freq_adjust=bool(cfg.wet_day_freq_adjust),
                tail_extrapolation=cfg.tail_extrapolation,
                eqmlin_qthresh=cfg.eqmlin_qthresh,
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
        choices=["monthly_ls", "pentad_ls", "qm", "eqm_lin", "all"],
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
            "<input-dir>_corrected_pentad, <input-dir>_corrected_QM, and <input-dir>_corrected_EQMLIN."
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
        help=f"Observed precipitation wet-day threshold for QM/EQM-LIN (default: {DEFAULT_ZERO_THRESHOLD}).",
    )
    parser.add_argument(
        "--qm-scope",
        choices=ALL_QM_SCOPES,
        default=None,
        help=f"Quantile mapping calibration scope: 'monthly' or 'overall' (default: {DEFAULT_QM_SCOPE}).",
    )
    parser.add_argument(
        "--no-wet-day-freq-adjust",
        action="store_true",
        help=(
            "Disable wet-day frequency adjustment (w_mod = Q_mod(p0_obs)) for precipitation QM/EQM-LIN. "
            "Not recommended when model drizzle frequency exceeds observed wet-day frequency."
        ),
    )
    parser.add_argument(
        "--tail-extrapolation",
        choices=ALL_TAIL_MODES,
        default=None,
        help=(
            "Out-of-range tail handling for QM beyond calibration min/max: "
            "'linear' (constant-offset extrapolation, default) or 'clamp'."
        ),
    )
    parser.add_argument(
        "--eqmlin-qthresh",
        type=float,
        default=None,
        help=(
            "Optional fixed quantile threshold in (0, 1) for EQM-LIN linear tail transition "
            "(default: auto-selected via 5-fold contiguous-year CV minimizing MAE95 over [0.65, 0.95])."
        ),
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

    qm_scope = args.qm_scope or nested_get(config, ["qm", "scope"], DEFAULT_BIAS_CONFIG["qm"]["scope"])
    wet_day_freq_adjust = nested_get(
        config, ["qm", "wet_day_freq_adjust"], DEFAULT_BIAS_CONFIG["qm"]["wet_day_freq_adjust"]
    )
    if args.no_wet_day_freq_adjust:
        wet_day_freq_adjust = False
    tail_extrapolation = args.tail_extrapolation or nested_get(
        config, ["qm", "tail_extrapolation"], DEFAULT_BIAS_CONFIG["qm"]["tail_extrapolation"]
    )
    eqmlin_qthresh = args.eqmlin_qthresh
    if eqmlin_qthresh is None:
        eqmlin_qthresh = nested_get(config, ["qm", "eqmlin_qthresh"], DEFAULT_BIAS_CONFIG["qm"]["eqmlin_qthresh"])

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
        qm_scope=str(qm_scope),
        wet_day_freq_adjust=bool(wet_day_freq_adjust),
        tail_extrapolation=str(tail_extrapolation),
        eqmlin_qthresh=float(eqmlin_qthresh) if eqmlin_qthresh is not None else None,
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
