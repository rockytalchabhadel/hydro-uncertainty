"""Monthly streamflow climatology and % change vs historical plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from hydro_uq.config import (
    CASE_COLORS,
    CASE_DISPLAY,
    CASE_LINE_STYLES,
    CASE_ORDER,
    DEFAULT_PERIODS,
    MONTH_LABELS,
)
from hydro_uq.data import normalize_ensemble_columns, resolve_station_label
from hydro_uq.plotting.style import configure_theme


MONTHLY_METRICS = [
    ("median", "Median", "Monthly_median"),
    ("p95", "95th Percentile", "Monthly_p95"),
    ("p99", "99th Percentile", "Monthly_p99"),
    ("max", "Maximum", "Monthly_max"),
]


def _extract_monthly_stats(
    df_norm: pd.DataFrame,
    station: str,
    periods: Dict[str, Tuple[int, int]],
) -> Dict[str, Dict[int, Dict]]:
    """Compute monthly member metrics (CM/BC/HM) and summary quantiles for all 5 cases."""
    work = df_norm.loc[
        df_norm[station].notna() & (df_norm[station] > 0),
        ["year", "month", "SSP_norm", "CM_norm", "BC_norm", "HM_norm", station],
    ]

    def _slice(period_key: str, ssp: Optional[str] = None) -> pd.DataFrame:
        y0, y1 = periods[period_key]
        mask = (work["year"] >= y0) & (work["year"] <= y1)
        if ssp is not None:
            mask &= work["SSP_norm"] == ssp
        return work[mask]

    def _case_stats(period_df: pd.DataFrame) -> Dict[int, Dict]:
        member_cols = ["month", "CM_norm", "BC_norm", "HM_norm"]
        if period_df.empty:
            return {
                m: {
                    "members": {k: np.array([], dtype=float) for k, _, _ in MONTHLY_METRICS},
                    **{f"{k}": np.nan for k, _, _ in MONTHLY_METRICS},
                    **{f"{k}_p25": np.nan for k, _, _ in MONTHLY_METRICS},
                    **{f"{k}_p75": np.nan for k, _, _ in MONTHLY_METRICS},
                }
                for m in range(1, 13)
            }

        grouped = period_df.groupby(member_cols, observed=True)[station]
        member_table = pd.DataFrame(
            {
                "median": grouped.median(),
                "p95": grouped.quantile(0.95),
                "p99": grouped.quantile(0.99),
                "max": grouped.max(),
            }
        ).reset_index()

        stats: Dict[int, Dict] = {}
        for m in range(1, 13):
            sub = member_table[member_table["month"] == m]
            entry: Dict = {"members": {}}
            for metric_key, _, _ in MONTHLY_METRICS:
                vals = sub[metric_key].dropna().to_numpy(dtype=float) if not sub.empty else np.array([], dtype=float)
                entry["members"][metric_key] = vals
                if vals.size > 0:
                    entry[metric_key] = float(np.median(vals))
                    entry[f"{metric_key}_p25"] = float(np.percentile(vals, 25))
                    entry[f"{metric_key}_p75"] = float(np.percentile(vals, 75))
                else:
                    entry[metric_key] = np.nan
                    entry[f"{metric_key}_p25"] = np.nan
                    entry[f"{metric_key}_p75"] = np.nan
            stats[m] = entry
        return stats

    return {
        "historical": _case_stats(_slice("historical")),
        "future1_ssp245": _case_stats(_slice("future1", "ssp245")),
        "future1_ssp585": _case_stats(_slice("future1", "ssp585")),
        "future2_ssp245": _case_stats(_slice("future2", "ssp245")),
        "future2_ssp585": _case_stats(_slice("future2", "ssp585")),
    }


def _plot_two_row_monthly(
    station_label: str,
    monthly: Dict[str, Dict[int, Dict]],
    metric_key: str,
    metric_label: str,
    output_file: Path,
    dpi: int = 300,
) -> None:
    months = np.arange(1, 13)
    future_cases = [c for c in CASE_ORDER if c != "historical"]
    bar_width = 0.18
    offsets = np.linspace(-(len(future_cases) - 1) / 2, (len(future_cases) - 1) / 2, len(future_cases)) * bar_width

    fig, axes = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={"hspace": 0.45})

    # Row 0: monthly climatology lines + IQR shading
    ax = axes[0]
    for case in CASE_ORDER:
        vals = np.array([monthly[case][m][metric_key] for m in months], dtype=float)
        if np.all(np.isnan(vals)):
            continue
        lo = np.array([monthly[case][m][f"{metric_key}_p25"] for m in months], dtype=float)
        hi = np.array([monthly[case][m][f"{metric_key}_p75"] for m in months], dtype=float)
        color = CASE_COLORS[case]
        ax.fill_between(months, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(
            months,
            vals,
            color=color,
            linewidth=2.2,
            linestyle=CASE_LINE_STYLES[case],
            label=CASE_DISPLAY[case],
            marker="o",
            markersize=4,
            markerfacecolor="white",
            markeredgewidth=1.5,
        )

    ax.set_title(f"{station_label} — {metric_label}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month", fontsize=11, fontweight="bold")
    ax.set_ylabel("Streamflow (m³/s)", fontsize=11, fontweight="bold")
    ax.set_xticks(months)
    ax.set_xticklabels(MONTH_LABELS, fontsize=9)
    ax.set_xlim(0.5, 12.5)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, ncol=2, loc="upper right")

    # Row 1: % change from historical
    ax2 = axes[1]
    for offset, case in zip(offsets, future_cases):
        pct, pct_p25, pct_p75 = [], [], []
        for m in months:
            h_mem = monthly["historical"][m]["members"][metric_key]
            f_mem = monthly[case][m]["members"][metric_key]
            if h_mem.size == 0 or f_mem.size == 0:
                pct.append(np.nan)
                pct_p25.append(np.nan)
                pct_p75.append(np.nan)
                continue
            n_pair = min(h_mem.size, f_mem.size)
            h_sorted = np.sort(h_mem)[:n_pair]
            f_sorted = np.sort(f_mem)[:n_pair]
            valid = h_sorted > 0
            if not np.any(valid):
                pct.append(np.nan)
                pct_p25.append(np.nan)
                pct_p75.append(np.nan)
                continue
            member_pct = (f_sorted[valid] - h_sorted[valid]) / h_sorted[valid] * 100.0
            pct.append(float(np.median(member_pct)))
            pct_p25.append(float(np.percentile(member_pct, 25)))
            pct_p75.append(float(np.percentile(member_pct, 75)))

        pct_arr = np.asarray(pct, dtype=float)
        if np.all(np.isnan(pct_arr)):
            continue
        p25_arr = np.asarray(pct_p25, dtype=float)
        p75_arr = np.asarray(pct_p75, dtype=float)
        yerr = np.vstack((np.maximum(0.0, pct_arr - p25_arr), np.maximum(0.0, p75_arr - pct_arr)))
        ax2.bar(
            months + offset,
            pct_arr,
            width=bar_width,
            color=CASE_COLORS[case],
            alpha=0.82,
            edgecolor="black",
            linewidth=0.4,
            label=CASE_DISPLAY[case],
            yerr=yerr,
            error_kw={"elinewidth": 0.9, "ecolor": "black", "capsize": 2},
        )

    ax2.axhline(0, color="black", linewidth=1.0, alpha=0.6)
    ax2.set_title(f"{station_label} — Monthly {metric_label} % Change from Historical", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Month", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Change (%)", fontsize=11, fontweight="bold")
    ax2.set_xticks(months)
    ax2.set_xticklabels(MONTH_LABELS, fontsize=9)
    ax2.set_xlim(0.5, 12.5)
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    ax2.legend(fontsize=8, ncol=2, loc="best")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved monthly climatology -> {output_file}")


def plot_monthly_climatologies(
    df: pd.DataFrame,
    q_vars: Sequence[str],
    output_dir: str | Path,
    station_names: Optional[Dict[str, str]] = None,
    periods: Optional[Dict[str, Tuple[int, int]]] = None,
    dpi: int = 300,
) -> List[Path]:
    """Generate all monthly climatology + % change plots for each Q variable."""
    configure_theme()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    station_map = station_names or {}
    period_cfg = periods or DEFAULT_PERIODS
    df_norm = normalize_ensemble_columns(df)

    saved: List[Path] = []
    for q_var in q_vars:
        if q_var not in df_norm.columns:
            continue
        station_label = resolve_station_label(q_var, station_map, df_norm.attrs.get("q_source_map"))
        monthly = _extract_monthly_stats(df_norm, q_var, period_cfg)
        for metric_key, metric_label, file_stem in MONTHLY_METRICS:
            out_file = out_path / f"{file_stem}_{q_var}.png"
            _plot_two_row_monthly(
                station_label=station_label,
                monthly=monthly,
                metric_key=metric_key,
                metric_label=metric_label,
                output_file=out_file,
                dpi=dpi,
            )
            saved.append(out_file)
    return saved
