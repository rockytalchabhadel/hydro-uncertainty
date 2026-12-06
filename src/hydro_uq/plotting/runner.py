"""Unified plotting runner connecting UQ figures and hydrologic projection figures."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from hydro_uq.config import PlotConfig
from hydro_uq.data import detect_q_columns, load_ensemble_data, normalize_q_columns
from hydro_uq.plotting.distributions import plot_percentile_and_kde_distributions
from hydro_uq.plotting.fdc import plot_flow_duration_curves
from hydro_uq.plotting.monthly import plot_monthly_climatologies
from hydro_uq.plotting.projections import plot_annual_trajectories
from hydro_uq.plotting.study_area import plot_study_area_map
from hydro_uq.plotting.uq_summary import plot_uq_summary
from hydro_uq.plotting.uq_temporal import plot_uq_temporal_comparisons


def run_plotting_pipeline(
    output_dir: str | Path,
    config: PlotConfig,
    df: Optional[pd.DataFrame] = None,
    input_path: Optional[str | Path] = None,
    uq_dir: Optional[str | Path] = None,
    nonlinear_dir: Optional[str | Path] = None,
    q_vars: Optional[Sequence[str]] = None,
) -> Dict[str, List[Path]]:
    """Run all requested UQ and hydrologic projection plots."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    groups = set(config.plot_groups)
    if "all" in groups:
        groups = {"uq", "projections", "monthly", "distributions", "fdc", "study_area"}

    generated: Dict[str, List[Path]] = {}

    # 1. Uncertainty Quantification plots
    if "uq" in groups and uq_dir is not None:
        print("\n[Plot] Generating Uncertainty Quantification comparison figures...")
        uq_fig_dir = out_root / "uq"
        uq_fig_dir.mkdir(parents=True, exist_ok=True)
        uq_files: List[Path] = []
        summary_path = plot_uq_summary(
            uq_dir=uq_dir,
            nonlinear_dir=nonlinear_dir,
            output_file=uq_fig_dir / "summary_comparison.png",
            dpi=config.uq_dpi,
        )
        if summary_path is not None:
            uq_files.append(summary_path)
        uq_files.extend(
            plot_uq_temporal_comparisons(
                uq_dir=uq_dir,
                nonlinear_dir=nonlinear_dir,
                output_dir=uq_fig_dir,
                dpi=config.uq_dpi,
            )
        )
        generated["uq"] = uq_files

    # 2. Hydrologic Projection plots (require ensemble DataFrame)
    proj_groups = groups.intersection({"projections", "monthly", "distributions", "fdc"})
    if proj_groups:
        if df is None and input_path is not None:
            print(f"\n[Plot] Loading dataset from {input_path}...")
            df = load_ensemble_data(input_path, q_vars=q_vars)

        if df is None:
            print("  Skipping hydrologic projection plots: no ensemble input dataset provided.")
        else:
            df = normalize_q_columns(df, q_vars=q_vars)
            resolved_q = detect_q_columns(df, requested=q_vars)
            proj_fig_dir = out_root / "projections"
            proj_fig_dir.mkdir(parents=True, exist_ok=True)

            if "projections" in proj_groups:
                print("\n[Plot] Generating annual SSP & BC trajectory figures...")
                generated["projections"] = plot_annual_trajectories(
                    df=df,
                    q_vars=resolved_q,
                    output_dir=proj_fig_dir,
                    station_names=config.station_names,
                    percentiles=config.percentiles,
                    historical_end_year=config.historical_end_year,
                    dpi=config.dpi,
                )

            if "monthly" in proj_groups:
                print("\n[Plot] Generating monthly climatology & % change figures...")
                generated["monthly"] = plot_monthly_climatologies(
                    df=df,
                    q_vars=resolved_q,
                    output_dir=proj_fig_dir,
                    station_names=config.station_names,
                    periods=config.periods,
                    dpi=config.dpi,
                )

            if "distributions" in proj_groups:
                print("\n[Plot] Generating percentile & KDE distribution figures...")
                generated["distributions"] = plot_percentile_and_kde_distributions(
                    df=df,
                    q_vars=resolved_q,
                    output_dir=proj_fig_dir,
                    station_names=config.station_names,
                    periods=config.periods,
                    dpi=config.dpi,
                )

            if "fdc" in proj_groups:
                print("\n[Plot] Generating Flow Duration Curve figures...")
                generated["fdc"] = plot_flow_duration_curves(
                    df=df,
                    q_vars=resolved_q,
                    output_dir=proj_fig_dir,
                    station_names=config.station_names,
                    periods=config.periods,
                    grid_size=config.fdc_grid_size,
                    log_y=config.fdc_log_y,
                    dpi=config.dpi,
                )

    # 3. Optional study area map
    if "study_area" in groups and config.study_area_dir:
        print("\n[Plot] Generating study-area watershed map...")
        map_file = plot_study_area_map(
            study_area_dir=config.study_area_dir,
            output_file=out_root / "study_area_plot.png",
            dpi=config.dpi,
        )
        if map_file is not None:
            generated["study_area"] = [map_file]

    return generated
