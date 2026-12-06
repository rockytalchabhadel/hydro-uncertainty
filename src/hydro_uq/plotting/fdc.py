"""Flow Duration Curve (FDC) plots by bias-correction method with CM/HM ensemble spread."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydro_uq.config import (
    BC_DESIRED_ORDER,
    BC_DISPLAY_LABELS,
    CASE_COLORS,
    CASE_DISPLAY,
    CASE_LINE_STYLES,
    CASE_ORDER,
    DEFAULT_PERIODS,
)
from hydro_uq.data import normalize_ensemble_columns, resolve_station_label
from hydro_uq.plotting.style import configure_theme


def _slice_case(df_bc: pd.DataFrame, case_label: str, periods: Dict[str, Tuple[int, int]]) -> pd.DataFrame:
    if case_label == "historical":
        y0, y1 = periods["historical"]
        return df_bc[(df_bc["year"] >= y0) & (df_bc["year"] <= y1)]
    period_key, ssp = case_label.rsplit("_", 1)
    y0, y1 = periods[period_key]
    return df_bc[(df_bc["year"] >= y0) & (df_bc["year"] <= y1) & (df_bc["SSP_norm"] == ssp)]


def _member_fdc_summary(
    case_df: pd.DataFrame,
    station: str,
    exceedance_grid: np.ndarray,
) -> Dict:
    curves = []
    for _, member_df in case_df.groupby(["CM_norm", "HM_norm"], dropna=False, observed=True):
        vals = member_df[station].dropna().to_numpy(dtype=float)
        vals = vals[vals > 0]
        if vals.size < 2:
            continue
        sorted_vals = np.sort(vals)[::-1]
        exceedance = np.arange(1, sorted_vals.size + 1) / (sorted_vals.size + 1) * 100.0
        interp = np.interp(exceedance_grid, exceedance, sorted_vals, left=np.nan, right=np.nan)
        curves.append(interp)

    if not curves:
        nan_arr = np.full_like(exceedance_grid, np.nan, dtype=float)
        return {"median": nan_arr, "p25": nan_arr, "p75": nan_arr, "n_members": 0}

    stacked = np.vstack(curves)
    valid_cols = np.any(np.isfinite(stacked), axis=0)
    median = np.full(exceedance_grid.shape, np.nan, dtype=float)
    p25 = np.full(exceedance_grid.shape, np.nan, dtype=float)
    p75 = np.full(exceedance_grid.shape, np.nan, dtype=float)
    if np.any(valid_cols):
        sub = stacked[:, valid_cols]
        median[valid_cols] = np.nanmedian(sub, axis=0)
        p25[valid_cols] = np.nanpercentile(sub, 25, axis=0)
        p75[valid_cols] = np.nanpercentile(sub, 75, axis=0)
    return {
        "median": median,
        "p25": p25,
        "p75": p75,
        "n_members": stacked.shape[0],
    }


def plot_flow_duration_curves(
    df: pd.DataFrame,
    q_vars: Sequence[str],
    output_dir: str | Path,
    station_names: Optional[Dict[str, str]] = None,
    periods: Optional[Dict[str, Tuple[int, int]]] = None,
    grid_size: int = 300,
    log_y: bool = True,
    dpi: int = 300,
) -> List[Path]:
    """Generate flow duration curve figures (up to 4 BC panels) for each Q variable."""
    configure_theme()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    station_map = station_names or {}
    period_cfg = periods or DEFAULT_PERIODS
    df_norm = normalize_ensemble_columns(df)
    exceedance_grid = np.linspace(0.1, 99.9, grid_size)

    present_bcs = list(df_norm["BC_norm"].dropna().unique())
    bc_values = [bc for bc in BC_DESIRED_ORDER if bc in present_bcs]
    bc_values.extend(bc for bc in sorted(present_bcs) if bc not in bc_values)
    panel_bcs = bc_values[:4]

    saved: List[Path] = []
    if not panel_bcs:
        return saved

    for q_var in q_vars:
        if q_var not in df_norm.columns:
            continue
        station_label = resolve_station_label(q_var, station_map, df_norm.attrs.get("q_source_map"))

        fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
        axes_flat = list(axes.flatten())
        legend_handles = None
        legend_labels = None

        for ax, bc_val in zip(axes_flat, panel_bcs):
            df_bc = df_norm[df_norm["BC_norm"] == bc_val]
            for case in CASE_ORDER:
                case_df = _slice_case(df_bc, case, period_cfg)
                summary = _member_fdc_summary(case_df, q_var, exceedance_grid)
                if summary["n_members"] == 0:
                    continue
                ax.fill_between(
                    exceedance_grid,
                    summary["p25"],
                    summary["p75"],
                    color=CASE_COLORS[case],
                    alpha=0.16,
                    linewidth=0,
                )
                ax.plot(
                    exceedance_grid,
                    summary["median"],
                    color=CASE_COLORS[case],
                    linestyle=CASE_LINE_STYLES[case],
                    linewidth=2.3,
                    label=f"{CASE_DISPLAY[case]} (CM/HM n={summary['n_members']})",
                )

            ax.set_title(BC_DISPLAY_LABELS.get(bc_val, bc_val), fontsize=12, fontweight="bold")
            ax.set_xlim(0, 100)
            ax.grid(alpha=0.3, linestyle="--")
            if log_y:
                ax.set_yscale("log")
            else:
                ax.set_ylim(bottom=0)

            if legend_handles is None:
                legend_handles, legend_labels = ax.get_legend_handles_labels()

        for ax in axes_flat[len(panel_bcs) :]:
            ax.axis("off")

        for idx, ax in enumerate(axes_flat[: len(panel_bcs)]):
            if idx in (0, 2):
                ax.set_ylabel("Streamflow (m³/s)", fontsize=11, fontweight="bold")
            if idx >= 2 or len(panel_bcs) <= 2:
                ax.set_xlabel("Exceedance Probability (%)", fontsize=11, fontweight="bold")

        fig.suptitle(
            f"{station_label} — Flow Duration Curves with CM/HM Spread by BC",
            fontsize=14,
            fontweight="bold",
        )
        if legend_handles:
            fig.legend(
                legend_handles,
                legend_labels,
                fontsize=8,
                loc="lower center",
                ncol=3,
                bbox_to_anchor=(0.5, -0.02),
            )

        out_file = out_path / f"Flow_duration_curve_{q_var}.png"
        plt.savefig(out_file, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_file)
        print(f"  Saved flow duration curve -> {out_file}")

    return saved
