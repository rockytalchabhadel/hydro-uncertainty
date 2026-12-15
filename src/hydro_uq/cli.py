"""Command-line interface for hydro-uncertainty."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from hydro_uq.climate.bias_correction import (
    add_bias_correction_arguments,
    run_bias_correction_from_args,
)
from hydro_uq.climate.cmip6_download import (
    add_download_arguments,
    build_download_config_from_args,
    download_cmip6_swat,
)
from hydro_uq.config import (
    ALL_CV_STRATEGIES,
    ALL_SCALES,
    ALL_UQ_METHODS,
    CANONICAL_Q_COL,
    DEFAULT_STATION_NAMES,
    PlotConfig,
    UQConfig,
)
from hydro_uq.pipeline import run_full_pipeline
from hydro_uq.plotting.distributions import plot_multi_area_distributions
from hydro_uq.plotting.runner import run_plotting_pipeline
from hydro_uq.swat_binder import (
    add_swat_binder_arguments,
    bind_swat_outputs,
    build_swat_binder_config_from_args,
)
from hydro_uq.uq.runner import run_uq_pipeline


def _parse_station_names(pairs: Optional[Sequence[str]]) -> Dict[str, str]:
    mapping = dict(DEFAULT_STATION_NAMES)
    if not pairs:
        return mapping
    for item in pairs:
        if "=" in item:
            key, val = item.split("=", 1)
            mapping[key.strip()] = val.strip()
        else:
            mapping[CANONICAL_Q_COL] = item.strip()
    return mapping


def _add_uq_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(ALL_UQ_METHODS),
        choices=ALL_UQ_METHODS,
        help="Uncertainty quantification methods to run (default: hierarchical random_forest gam_spline).",
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        default=list(ALL_SCALES),
        choices=ALL_SCALES,
        help="Temporal scales to evaluate (default: all 7 scales).",
    )
    parser.add_argument(
        "--q-vars",
        nargs="+",
        default=None,
        help="Optional subset of Q* flow columns to analyze (a single Q* column is automatically normalized to Q).",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2015,
        help="Start year for uncertainty quantification (default: 2015).",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=24,
        help="Minimum samples per temporal unit required for RF/GAM CV (default: 24).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Cross-validation folds for Random Forest and GAM Spline (default: 5).",
    )
    parser.add_argument(
        "--cv-strategy",
        default="trajectory",
        choices=ALL_CV_STRATEGIES,
        help=(
            "Cross-validation splitting strategy for Random Forest and GAM Spline "
            "(default: trajectory = GroupKFold by full simulation trajectory SSP|CM|BC|HM; "
            "options: trajectory, forcing, climate, year_block, kfold)."
        ),
    )
    parser.add_argument(
        "--include-year",
        action="store_true",
        help=(
            "Include 'year' as a numeric predictor on multi-year scales (monthly/seasonal). "
            "Disabled by default so RF/GAM evaluate the exact same factor space as Hierarchical ANOVA "
            "without memorizing shared-year GCM weather realizations."
        ),
    )
    parser.add_argument(
        "--max-units-per-scale",
        type=int,
        default=None,
        help="Optional cap on temporal units per scale (useful for fast smoke tests).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Number of CPU workers (default: 80%% of available CPUs).",
    )
    parser.add_argument(
        "--rf-n-estimators",
        type=int,
        default=400,
        help="Number of trees for Random Forest (default: 400).",
    )
    parser.add_argument(
        "--rf-max-depth",
        type=int,
        default=None,
        help="Max depth for Random Forest trees (default: unlimited).",
    )
    parser.add_argument(
        "--rf-min-samples-leaf",
        type=int,
        default=2,
        help="Minimum samples per leaf for Random Forest (default: 2).",
    )
    parser.add_argument(
        "--compute-shap",
        action="store_true",
        help="Enable TreeSHAP 2/3/4-way interaction extraction for Random Forest (opt-in, slower).",
    )
    parser.add_argument(
        "--shap-sample-size",
        type=int,
        default=200,
        help="Max rows sampled per unit for SHAP interactions (default: 200).",
    )
    parser.add_argument(
        "--gam-n-knots",
        type=int,
        default=6,
        help="Number of B-spline knots for GAM Spline Ridge (default: 6).",
    )
    parser.add_argument(
        "--gam-alpha",
        type=float,
        default=1.0,
        help="Ridge regularization alpha for GAM Spline (default: 1.0).",
    )
    parser.add_argument(
        "--gam-permutation-repeats",
        type=int,
        default=3,
        help="Grouped permutation repeats for GAM Spline decomposition (default: 3).",
    )


def _add_plot_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--plots",
        nargs="+",
        default=["uq", "projections", "monthly", "distributions", "fdc"],
        choices=["all", "uq", "projections", "monthly", "distributions", "fdc", "study_area"],
        help="Plot groups to generate.",
    )
    parser.add_argument(
        "--station-name",
        nargs="+",
        default=None,
        metavar="LABEL",
        help=(
            "Custom display name(s) for flow plots, e.g. --station-name 'Upper Pearl River' "
            "or 'Q=Upper Pearl River' (COL=LABEL such as 'Q11=Upper Pearl River' is also supported)."
        ),
    )
    parser.add_argument(
        "--percentiles",
        nargs="+",
        type=float,
        default=[0.99, 0.95, 0.5],
        help="Annual flow quantiles to plot in trajectory figures (default: 0.99 0.95 0.5).",
    )
    parser.add_argument(
        "--historical-end-year",
        type=int,
        default=2014,
        help="Last year of historical period in trajectory plots (default: 2014).",
    )
    parser.add_argument(
        "--fdc-linear-y",
        action="store_true",
        help="Use linear y-axis instead of log scale for Flow Duration Curves.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for hydrologic projection figures (default: 300).",
    )
    parser.add_argument(
        "--uq-dpi",
        type=int,
        default=600,
        help="DPI for UQ summary and temporal comparison figures (default: 600).",
    )
    parser.add_argument(
        "--study-area-dir",
        default=None,
        help="Optional directory with watershed *.json and *_river.json files for study-area map.",
    )


def _build_uq_config(args: argparse.Namespace) -> UQConfig:
    return UQConfig(
        methods=args.methods,
        scales=args.scales,
        q_vars=args.q_vars,
        start_year=args.start_year,
        min_samples=args.min_samples,
        cv_folds=args.cv_folds,
        cv_strategy=args.cv_strategy,
        include_year_feature=args.include_year,
        max_units_per_scale=args.max_units_per_scale,
        n_jobs=args.n_jobs,
        rf_n_estimators=args.rf_n_estimators,
        rf_max_depth=args.rf_max_depth,
        rf_min_samples_leaf=args.rf_min_samples_leaf,
        compute_shap=args.compute_shap,
        shap_sample_size=args.shap_sample_size,
        gam_n_knots=args.gam_n_knots,
        gam_ridge_alpha=args.gam_alpha,
        gam_permutation_repeats=args.gam_permutation_repeats,
    )


def _build_plot_config(args: argparse.Namespace) -> PlotConfig:
    return PlotConfig(
        plot_groups=args.plots,
        station_names=_parse_station_names(args.station_name),
        percentiles=args.percentiles,
        historical_end_year=args.historical_end_year,
        fdc_log_y=not args.fdc_linear_y,
        dpi=args.dpi,
        uq_dpi=args.uq_dpi,
        study_area_dir=args.study_area_dir,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hydro-uq",
        description="Hydrologic Projections: Uncertainty Quantification & Plotting Pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. Full end-to-end pipeline
    p_run = subparsers.add_parser(
        "run",
        help="Run the full pipeline (Uncertainty Quantification + Plotting) from a combined Parquet/CSV file.",
    )
    p_run.add_argument("--input", required=True, help="Path to combined ensemble Parquet or CSV file.")
    p_run.add_argument("--output-dir", default="results", help="Root directory for UQ CSVs and figures.")
    p_run.add_argument("--skip-uq", action="store_true", help="Skip UQ step and plot from existing CSVs.")
    p_run.add_argument("--skip-plots", action="store_true", help="Run UQ only without generating figures.")
    _add_uq_arguments(p_run)
    _add_plot_arguments(p_run)

    # 2. Uncertainty Quantification only
    p_uq = subparsers.add_parser(
        "uq",
        help="Run Uncertainty Quantification (Hierarchical, Random Forest, GAM Spline).",
    )
    p_uq.add_argument("--input", required=True, help="Path to combined ensemble Parquet or CSV file.")
    p_uq.add_argument("--output-dir", default="results/uq", help="Directory to write UQ CSV outputs.")
    _add_uq_arguments(p_uq)

    # 3. Plotting only
    p_plot = subparsers.add_parser(
        "plot",
        help="Generate UQ comparison figures and/or hydrologic projection figures.",
    )
    p_plot.add_argument("--input", default=None, help="Path to combined ensemble Parquet/CSV (for projection plots).")
    p_plot.add_argument("--uq-dir", default=None, help="Directory containing UQ CSV outputs (for UQ plots).")
    p_plot.add_argument("--nonlinear-dir", default=None, help="Optional separate directory for RF/GAM CSVs.")
    p_plot.add_argument("--q-vars", nargs="+", default=None, help="Optional subset of Q* columns to plot.")
    p_plot.add_argument("--output-dir", default="results/figures", help="Directory to write generated figures.")
    _add_plot_arguments(p_plot)

    # 4. Multi-area combined comparison plots
    p_multi = subparsers.add_parser(
        "plot-multi-area",
        help="Create combined multi-basin KDE and percentile-curve comparison figures.",
    )
    p_multi.add_argument(
        "--areas",
        nargs="+",
        required=True,
        metavar="NAME=PATH",
        help="Watershed label=parquet_path pairs, e.g. 'Navasota=Navasota/mega_data.parquet'.",
    )
    p_multi.add_argument("--output-dir", default="results/multi_area", help="Output directory for figures.")
    p_multi.add_argument("--dpi", type=int, default=500, help="Output DPI (default: 500).")

    # 5. Download NASA/GDDP-CMIP6 SWAT weather files via Earth Engine
    p_cmip6 = subparsers.add_parser(
        "download-cmip6",
        help="Download NASA/GDDP-CMIP6 daily precip and temp into SWAT .pcp and .tmp files.",
    )
    add_download_arguments(p_cmip6)

    # 6. Unified SWAT-format bias correction (monthly LS, pentad LS, QM)
    p_bc = subparsers.add_parser(
        "bias-correct",
        help="Run unified SWAT bias correction (monthly_ls, pentad_ls, qm) for .pcp and .tmp files.",
    )
    add_bias_correction_arguments(p_bc)

    # 7. Bind SWAT .rch simulation outputs into combined mega_data.parquet / .csv
    p_bind = subparsers.add_parser(
        "bind-swat",
        help="Bind SWAT daily .rch outputs across BC/CM/SSP/HM runs into mega_data.parquet (input for UQ).",
    )
    add_swat_binder_arguments(p_bind)

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        run_full_pipeline(
            input_path=args.input,
            output_dir=args.output_dir,
            uq_config=_build_uq_config(args),
            plot_config=_build_plot_config(args),
            skip_uq=args.skip_uq,
            skip_plots=args.skip_plots,
        )
    elif args.command == "uq":
        run_uq_pipeline(
            df=None,
            input_path=args.input,
            output_dir=args.output_dir,
            config=_build_uq_config(args),
        )
    elif args.command == "plot":
        run_plotting_pipeline(
            output_dir=args.output_dir,
            config=_build_plot_config(args),
            input_path=args.input,
            uq_dir=args.uq_dir,
            nonlinear_dir=args.nonlinear_dir,
            q_vars=args.q_vars,
        )
    elif args.command == "plot-multi-area":
        area_files: Dict[str, Path] = {}
        for item in args.areas:
            if "=" not in item:
                raise ValueError(f"Expected NAME=PATH format for --areas, got: {item}")
            label, path = item.split("=", 1)
            area_files[label.strip()] = Path(path.strip())
        plot_multi_area_distributions(area_files=area_files, output_dir=args.output_dir, dpi=args.dpi)
    elif args.command == "download-cmip6":
        download_cmip6_swat(build_download_config_from_args(args))
    elif args.command == "bias-correct":
        run_bias_correction_from_args(args)
    elif args.command == "bind-swat":
        bind_swat_outputs(build_swat_binder_config_from_args(args))


if __name__ == "__main__":
    main()
