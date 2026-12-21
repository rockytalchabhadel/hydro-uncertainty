"""Annual flow percentile and extreme trajectories (Historical vs SSP & BC breakdown)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from hydro_uq.config import BC_DESIRED_ORDER, BC_DISPLAY_LABELS, SSP_COLORS, SSP_DISPLAY_LABELS
from hydro_uq.data import normalize_ensemble_columns, resolve_station_label
from hydro_uq.plotting.style import configure_theme


def _metric_tag(metric: Union[float, str]) -> str:
    if isinstance(metric, str) and metric.lower() == "max":
        return "max"
    return f"q{int(round(float(metric) * 100))}"


def _metric_ylabel(metric: Union[float, str]) -> str:
    if isinstance(metric, str) and metric.lower() == "max":
        return "Annual max (m$^3$/s)"
    val = float(metric)
    if abs(val - 0.5) < 1e-9:
        return "Q50 (median) (m$^3$/s)"
    return f"Q{int(round(val * 100))}$^{{th}}$ percentile (m$^3$/s)"


def _aggregate_annual_metric(
    df_norm: pd.DataFrame,
    q_var: str,
    metric: Union[float, str],
) -> pd.DataFrame:
    """Compute annual quantile or annual maximum per (year, SSP, CM, BC, HM)."""
    work = df_norm.loc[df_norm[q_var].notna() & (df_norm[q_var] > 0), [
        "year", "SSP_norm", "CM_norm", "BC_norm", "HM_norm", q_var
    ]]
    group_cols = ["year", "SSP_norm", "CM_norm", "BC_norm", "HM_norm"]
    if isinstance(metric, str) and metric.lower() == "max":
        agg = work.groupby(group_cols, observed=True, as_index=False)[q_var].max()
    else:
        agg = work.groupby(group_cols, observed=True, as_index=False)[q_var].quantile(float(metric))
    return agg


def _compute_band(df_slice: pd.DataFrame, q_var: str) -> pd.DataFrame:
    if df_slice.empty:
        return pd.DataFrame(columns=["year", "mean", "p5", "p95"])
    stats = (
        df_slice.groupby("year", as_index=False)[q_var]
        .agg(
            mean="mean",
            p5=lambda s: float(np.percentile(s, 5)),
            p95=lambda s: float(np.percentile(s, 95)),
        )
        .sort_values("year")
    )
    return stats


def _plot_ssp_panel(
    ax: plt.Axes,
    df_agg: pd.DataFrame,
    q_var: str,
    historical_end_year: int,
) -> List[Line2D]:
    df_hist = df_agg[df_agg["year"] <= historical_end_year]
    df_proj = df_agg[df_agg["year"] >= historical_end_year]

    handles: List[Line2D] = []
    hist_stats = _compute_band(df_hist, q_var)
    if not hist_stats.empty:
        ax.fill_between(hist_stats["year"], hist_stats["p5"], hist_stats["p95"], color="gray", alpha=0.2)
        ax.plot(hist_stats["year"], hist_stats["mean"], color="gray", linewidth=2.0, label="Historical")
        handles.append(Line2D([0], [0], color="gray", lw=2.0, label="Historical"))

    for ssp in sorted(df_proj["SSP_norm"].dropna().unique()):
        proj_stats = _compute_band(df_proj[df_proj["SSP_norm"] == ssp], q_var)
        if proj_stats.empty:
            continue
        color = SSP_COLORS.get(ssp, "tab:purple")
        ssp_label = SSP_DISPLAY_LABELS.get(ssp, ssp)
        ax.fill_between(proj_stats["year"], proj_stats["p5"], proj_stats["p95"], color=color, alpha=0.2)
        ax.plot(proj_stats["year"], proj_stats["mean"], color=color, linewidth=1.6, label=ssp_label)
        handles.append(Line2D([0], [0], color=color, lw=1.8, label=ssp_label))

    ax.axvline(x=historical_end_year, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    min_yr = int(df_agg["year"].min()) if not df_agg.empty else 1985
    max_yr = int(df_agg["year"].max()) if not df_agg.empty else 2100
    ax.set_xlim(min_yr, max_yr)
    ax.grid(True, alpha=0.3)
    return handles


def plot_annual_trajectories(
    df: pd.DataFrame,
    q_vars: Sequence[str],
    output_dir: str | Path,
    station_names: Optional[Dict[str, str]] = None,
    percentiles: Sequence[float] = (0.99, 0.95, 0.5),
    include_max: bool = True,
    historical_end_year: int = 2014,
    dpi: int = 300,
) -> List[Path]:
    """Generate overall SSP and BC-breakdown annual trajectory plots for each Q variable."""
    configure_theme()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    station_map = station_names or {}

    df_norm = normalize_ensemble_columns(df)
    metrics: List[Union[float, str]] = list(percentiles)
    if include_max:
        metrics.append("max")

    present_bcs = list(df_norm["BC_norm"].dropna().unique())
    ordered_bcs = [bc for bc in BC_DESIRED_ORDER if bc in present_bcs]
    ordered_bcs.extend(bc for bc in sorted(present_bcs) if bc not in ordered_bcs)

    saved: List[Path] = []
    for q_var in q_vars:
        if q_var not in df_norm.columns:
            continue
        station_label = resolve_station_label(q_var, station_map, df_norm.attrs.get("q_source_map"))

        for metric in metrics:
            tag = _metric_tag(metric)
            ylabel = _metric_ylabel(metric)
            df_agg = _aggregate_annual_metric(df_norm, q_var, metric)
            if df_agg.empty:
                continue

            # 1. Overall SSP comparison plot
            fig, ax = plt.subplots(figsize=(10, 5))
            handles = _plot_ssp_panel(ax, df_agg, q_var, historical_end_year)
            ax.set_title(station_label, fontsize=13, fontweight="bold")
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Year")
            if handles:
                ax.legend(handles=handles, loc="best")
            plt.tight_layout()
            ssp_out = out_path / f"{q_var}_{tag}_ssp_comparison.png"
            plt.savefig(ssp_out, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            saved.append(ssp_out)
            print(f"  Saved SSP trajectory -> {ssp_out}")

            # 2. BC breakdown 2x2 plot (if >1 BC or at least 1 BC exists)
            panel_bcs = ordered_bcs[:4]
            if panel_bcs:
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))
                axes_flat = list(axes.flatten())
                last_handles: List[Line2D] = []
                for idx, bc in enumerate(panel_bcs):
                    ax_bc = axes_flat[idx]
                    df_bc = df_agg[df_agg["BC_norm"] == bc]
                    last_handles = _plot_ssp_panel(ax_bc, df_bc, q_var, historical_end_year)
                    ax_bc.set_title(BC_DISPLAY_LABELS.get(bc, bc), fontsize=12, fontweight="bold")
                    ax_bc.set_ylabel(ylabel)
                    ax_bc.set_xlabel("Year")
                for idx in range(len(panel_bcs), 4):
                    axes_flat[idx].axis("off")
                if last_handles:
                    axes_flat[len(panel_bcs) - 1].legend(handles=last_handles, loc="best", fontsize=9)
                fig.suptitle(f"{station_label} — Bias Correction Breakdown", fontsize=14, fontweight="bold")
                plt.tight_layout()
                bc_out = out_path / f"{q_var}_{tag}_bc_breakdown.png"
                plt.savefig(bc_out, dpi=dpi, bbox_inches="tight")
                plt.close(fig)
                saved.append(bc_out)
                print(f"  Saved BC breakdown -> {bc_out}")

    return saved
