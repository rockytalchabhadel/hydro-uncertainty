"""Percentile bars and annual metric KDE distributions (single-basin and multi-basin)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from hydro_uq.config import (
    CASE_COLORS,
    CASE_ORDER,
    CASE_SHORT_LABELS,
    DEFAULT_PERIODS,
)
from hydro_uq.data import (
    detect_q_columns,
    load_ensemble_data,
    normalize_ensemble_columns,
    resolve_station_label,
)
from hydro_uq.plotting.style import configure_theme


METRIC_SPECS = [
    ("Median", "median"),
    ("95th Percentile", "p95"),
    ("99th Percentile", "p99"),
    ("Annual Max", "max"),
]


def _case_mask(df_norm: pd.DataFrame, case: str, periods: Dict[str, Tuple[int, int]]) -> pd.Series:
    if case == "historical":
        y0, y1 = periods["historical"]
        return (df_norm["year"] >= y0) & (df_norm["year"] <= y1)
    period_key, ssp = case.rsplit("_", 1)
    y0, y1 = periods[period_key]
    return (df_norm["year"] >= y0) & (df_norm["year"] <= y1) & (df_norm["SSP_norm"] == ssp)


def _compute_percentiles_by_case(
    df_norm: pd.DataFrame,
    station: str,
    periods: Dict[str, Tuple[int, int]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    pct_levels = np.arange(10, 100, 10)
    pct_vals: Dict[str, np.ndarray] = {}
    pct_errs: Dict[str, np.ndarray] = {}

    for case in CASE_ORDER:
        mask = _case_mask(df_norm, case, periods)
        df_case = df_norm.loc[mask, ["year", station]].dropna()
        vals = df_case[station].to_numpy(dtype=float)
        vals = vals[vals > 0]
        if vals.size == 0:
            pct_vals[case] = np.array([])
            pct_errs[case] = np.array([])
            continue

        pct_vals[case] = np.percentile(vals, pct_levels)
        yearly_pct = []
        for _, grp in df_case.groupby("year"):
            yv = grp[station].to_numpy(dtype=float)
            yv = yv[yv > 0]
            if yv.size > 0:
                yearly_pct.append(np.percentile(yv, pct_levels))
        if len(yearly_pct) >= 2:
            pct_errs[case] = np.std(np.asarray(yearly_pct, dtype=float), axis=0, ddof=1)
        else:
            pct_errs[case] = np.zeros_like(pct_vals[case], dtype=float)

    return pct_vals, pct_errs, pct_levels


def _compute_annual_metrics_by_case(
    df_norm: pd.DataFrame,
    station: str,
    periods: Dict[str, Tuple[int, int]],
) -> Dict[str, Dict[str, np.ndarray]]:
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for case in CASE_ORDER:
        mask = _case_mask(df_norm, case, periods)
        df_case = df_norm.loc[mask, ["year", station]].dropna()
        df_case = df_case[df_case[station] > 0]
        if df_case.empty:
            out[case] = {k: np.array([], dtype=float) for _, k in METRIC_SPECS}
            continue
        grp = df_case.groupby("year")[station]
        out[case] = {
            "median": grp.median().to_numpy(dtype=float),
            "p95": grp.quantile(0.95).to_numpy(dtype=float),
            "p99": grp.quantile(0.99).to_numpy(dtype=float),
            "max": grp.max().to_numpy(dtype=float),
        }
    return out


def plot_percentile_and_kde_distributions(
    df: pd.DataFrame,
    q_vars: Sequence[str],
    output_dir: str | Path,
    station_names: Optional[Dict[str, str]] = None,
    periods: Optional[Dict[str, Tuple[int, int]]] = None,
    dpi: int = 300,
) -> List[Path]:
    """Generate combined Percentile Bar + Annual Metric KDE distribution figure per Q variable."""
    configure_theme()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    period_cfg = periods or DEFAULT_PERIODS
    station_map = station_names or {}
    df_norm = normalize_ensemble_columns(df)

    saved: List[Path] = []
    for q_var in q_vars:
        if q_var not in df_norm.columns:
            continue
        station_label = resolve_station_label(q_var, station_map, df_norm.attrs.get("q_source_map"))

        fig = plt.figure(figsize=(14, 14))
        gs = fig.add_gridspec(3, 2, hspace=0.45, wspace=0.3)

        # Row 0 (full width): Percentile bar chart
        ax_pct = fig.add_subplot(gs[0, :])
        pcts, _errs, pct_levels = _compute_percentiles_by_case(df_norm, q_var, period_cfg)
        x = np.arange(len(pct_levels)) * 1.2
        width = 0.15
        offsets = np.array([-2 * width, -width, 0, width, 2 * width])

        for idx, case in enumerate(CASE_ORDER):
            vals = pcts[case]
            if vals.size == 0:
                continue
            ax_pct.bar(
                x + offsets[idx],
                vals,
                width,
                label=CASE_SHORT_LABELS[case],
                color=CASE_COLORS[case],
                alpha=0.82,
                edgecolor="black",
                linewidth=0.5,
            )

        ax_pct.set_title(f"{station_label} — Flow Percentiles & Annual Metric Distributions", fontsize=13, fontweight="bold")
        ax_pct.set_xlabel("Percentile", fontsize=11, fontweight="bold")
        ax_pct.set_ylabel("Streamflow (m³/s)", fontsize=11, fontweight="bold")
        ax_pct.set_xticks(x)
        ax_pct.set_xticklabels([f"{int(p)}%" for p in pct_levels], fontsize=9)
        ax_pct.grid(axis="y", alpha=0.3, linestyle="--")
        ax_pct.legend(fontsize=8, loc="upper left")

        # Rows 1-2 (2x2): Annual Metric KDEs
        metrics_by_case = _compute_annual_metrics_by_case(df_norm, q_var, period_cfg)
        positions = [(1, 0), (1, 1), (2, 0), (2, 1)]
        for (row, col), (label, key) in zip(positions, METRIC_SPECS):
            ax = fig.add_subplot(gs[row, col])
            for case in CASE_ORDER:
                vals = metrics_by_case[case][key]
                vals = vals[np.isfinite(vals)]
                if vals.size < 2 or np.std(vals) == 0:
                    continue
                kde = gaussian_kde(vals)
                x_grid = np.linspace(float(vals.min()), float(vals.max()), 200)
                y_kde = kde(x_grid)
                ax.fill_between(x_grid, 0, y_kde, color=CASE_COLORS[case], alpha=0.2)
                ax.plot(x_grid, y_kde, color=CASE_COLORS[case], linewidth=2.2, alpha=0.88, label=CASE_SHORT_LABELS[case])
            ax.set_title(label, fontsize=12, fontweight="bold")
            ax.set_xlabel("Streamflow (m³/s)", fontsize=11, fontweight="bold")
            ax.set_ylabel("Probability Density", fontsize=11, fontweight="bold")
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.3, linestyle="--")

        fname = "Percentiles_CDF_comparison.png" if len(q_vars) == 1 else f"Percentiles_CDF_comparison_{q_var}.png"
        out_file = out_path / fname
        plt.savefig(out_file, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_file)
        print(f"  Saved percentile/KDE plot -> {out_file}")

    return saved


def plot_multi_area_distributions(
    area_files: Dict[str, str | Path],
    output_dir: str | Path,
    periods: Optional[Dict[str, Tuple[int, int]]] = None,
    dpi: int = 500,
) -> List[Path]:
    """Generate multi-basin combined KDE grid and percentile-curve comparison figures."""
    configure_theme()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    period_cfg = periods or DEFAULT_PERIODS

    areas_data = []
    for area_label, fpath in area_files.items():
        df = load_ensemble_data(fpath)
        q_col = detect_q_columns(df)[0]
        df_norm = normalize_ensemble_columns(df)
        pcts, pcts_err, pct_levels = _compute_percentiles_by_case(df_norm, q_col, period_cfg)
        metrics = _compute_annual_metrics_by_case(df_norm, q_col, period_cfg)
        areas_data.append(
            {
                "label": area_label,
                "station": q_col,
                "percentiles": pcts,
                "percentile_errors": pcts_err,
                "pct_levels": pct_levels,
                "metrics": metrics,
            }
        )

    if not areas_data:
        return []

    saved: List[Path] = []

    # 1. Multi-area KDE grid (n_areas x 4 metrics)
    n_rows = len(areas_data)
    fig, axes = plt.subplots(n_rows, len(METRIC_SPECS), figsize=(10, 2.6 * n_rows), squeeze=False)
    for r_idx, item in enumerate(areas_data):
        for c_idx, (m_label, m_key) in enumerate(METRIC_SPECS):
            ax = axes[r_idx, c_idx]
            for case in CASE_ORDER:
                vals = item["metrics"][case][m_key]
                vals = vals[np.isfinite(vals)]
                if vals.size < 2 or np.std(vals) == 0:
                    continue
                kde = gaussian_kde(vals)
                x_grid = np.linspace(float(vals.min()), float(vals.max()), 250)
                y_grid = kde(x_grid)
                ax.fill_between(x_grid, 0, y_grid, color=CASE_COLORS[case], alpha=0.16)
                ax.plot(x_grid, y_grid, color=CASE_COLORS[case], linewidth=1.9, alpha=0.95)
            if r_idx == 0:
                ax.set_title(m_label, fontsize=12, fontweight="bold")
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.3, linestyle="--")
            if c_idx == 0:
                ax.set_ylabel(item["label"], fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    fig_h = fig.get_figheight()
    x_center = 0.5 * (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1)
    bottom_y = min(
        inv.transform((0.0, ax.get_tightbbox(renderer).y0))[1]
        for ax in axes[-1, :]
    )

    supxlabel = fig.supxlabel(
        "Streamflow (m³/s)",
        fontsize=13,
        x=x_center,
        y=bottom_y - 0.12 / fig_h,
        va="top",
    )
    fig.canvas.draw()
    label_bottom_y = inv.transform((0.0, supxlabel.get_window_extent(renderer).y0))[1]

    handles = [plt.Line2D([0], [0], color=CASE_COLORS[c], linewidth=2.2) for c in CASE_ORDER]
    labels = [CASE_SHORT_LABELS[c] for c in CASE_ORDER]
    fig.legend(
        handles=handles,
        labels=labels,
        loc="upper center",
        bbox_to_anchor=(x_center, label_bottom_y - 0.14 / fig_h),
        ncol=len(CASE_ORDER),
        fontsize=9,
        frameon=True,
    )
    kde_out = out_path / "Percentiles_CDF_comparison_all_areas.png"
    plt.savefig(kde_out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved.append(kde_out)
    print(f"  Saved multi-area KDE comparison -> {kde_out}")

    # 2. Multi-area percentile errorbar curves
    n_cols = 2
    n_grid_rows = int(np.ceil((len(areas_data) + 1) / n_cols))
    fig, axes = plt.subplots(n_grid_rows, n_cols, figsize=(4.5 * n_cols, 3.2 * n_grid_rows), squeeze=False)
    axes_flat = list(axes.flatten())
    for idx, item in enumerate(areas_data):
        ax = axes_flat[idx]
        for case in CASE_ORDER:
            vals = item["percentiles"][case]
            if vals.size == 0:
                continue
            errs = item["percentile_errors"][case]
            ax.errorbar(
                item["pct_levels"],
                vals,
                yerr=errs if errs.size == vals.size else None,
                color=CASE_COLORS[case],
                linewidth=1.8,
                marker="o",
                markersize=4,
                alpha=0.9,
                capsize=2,
                elinewidth=0.8,
                ecolor="black",
            )
        ax.set_title(item["label"], fontsize=13, fontweight="bold")
        ax.set_ylabel("Streamflow (m³/s)", fontsize=11)
        ax.set_xlabel("Percentile", fontsize=11)
        ax.set_xlim(8, 92)
        ax.set_xticks([20, 40, 60, 80])
        ax.set_xticklabels(["20%", "40%", "60%", "80%"])
        ax.grid(alpha=0.3, linestyle="--")

    legend_ax = axes_flat[len(areas_data)]
    legend_ax.axis("off")
    legend_handles = [
        plt.Line2D([0], [0], color=CASE_COLORS[c], linewidth=1.8, marker="o", markersize=5)
        for c in CASE_ORDER
    ]
    legend_ax.legend(legend_handles, labels, loc="center", ncol=1, fontsize=11, frameon=True)
    for ax_extra in axes_flat[len(areas_data) + 1 :]:
        ax_extra.axis("off")

    plt.tight_layout()
    bar_out = out_path / "Percentiles_bar_comparison_all_areas.png"
    plt.savefig(bar_out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved.append(bar_out)
    print(f"  Saved multi-area percentile comparison -> {bar_out}")

    return saved
