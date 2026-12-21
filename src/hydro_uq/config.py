"""Shared constants, display metadata, color palettes, and configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


DATE_COL = "date"
CANONICAL_Q_COL = "Q"
FACTOR_PRIORITY: List[str] = ["SSP", "CM", "BC", "scenario", "HM"]
FACTOR_DISPLAY_ORDER: List[str] = ["HM", "CM", "BC", "SSP", "scenario"]

ALL_SCALES: List[str] = [
    "monthly_mean",
    "monthly_max",
    "seasonal_mean",
    "seasonal_max",
    "annual_mean",
    "annual_max",
    "doy",
]

ALL_UQ_METHODS: List[str] = [
    "hierarchical",
    "random_forest",
    "gam_spline",
]

ALL_CV_STRATEGIES: List[str] = [
    "trajectory",
    "forcing",
    "climate",
    "year_block",
    "kfold",
]

SEASON_ORDER: List[str] = ["Winter", "Spring", "Summer", "Fall"]
MONTH_LABELS: List[str] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

# Period windows used in hydrologic projection diagnostics
DEFAULT_PERIODS: Dict[str, Tuple[int, int]] = {
    "historical": (1985, 2014),
    "future1": (2031, 2060),
    "future2": (2061, 2090),
}

CASE_ORDER: List[str] = [
    "historical",
    "future1_ssp245",
    "future1_ssp585",
    "future2_ssp245",
    "future2_ssp585",
]

CASE_DISPLAY: Dict[str, str] = {
    "historical": "Historical (1985–2014)",
    "future1_ssp245": "Near-Future SSP2-4.5 (2031–2060)",
    "future1_ssp585": "Near-Future SSP5-8.5 (2031–2060)",
    "future2_ssp245": "Far-Future SSP2-4.5 (2061–2090)",
    "future2_ssp585": "Far-Future SSP5-8.5 (2061–2090)",
}

CASE_SHORT_LABELS: Dict[str, str] = {
    "historical": "Historical",
    "future1_ssp245": "F1 SSP2-4.5",
    "future1_ssp585": "F1 SSP5-8.5",
    "future2_ssp245": "F2 SSP2-4.5",
    "future2_ssp585": "F2 SSP5-8.5",
}

CASE_COLORS: Dict[str, str] = {
    "historical": "gray",
    "future1_ssp245": "cornflowerblue",
    "future1_ssp585": "lightcoral",
    "future2_ssp245": "royalblue",
    "future2_ssp585": "darkred",
}

CASE_LINE_STYLES: Dict[str, str] = {
    "historical": "-",
    "future1_ssp245": "--",
    "future1_ssp585": "--",
    "future2_ssp245": "-.",
    "future2_ssp585": "-.",
}

SSP_COLORS: Dict[str, str] = {
    "ssp245": "blue",
    "ssp585": "red",
}

SSP_DISPLAY_LABELS: Dict[str, str] = {
    "ssp245": "SSP2-4.5",
    "ssp585": "SSP5-8.5",
}

BC_DESIRED_ORDER: List[str] = ["NEX-GDDP-CMIP6", "LS_monthly", "LS_pentad", "QM", "EQM_LIN"]
BC_DISPLAY_LABELS: Dict[str, str] = {
    "NEX-GDDP-CMIP6": "NEX-GDDP-CMIP6",
    "LS_monthly": "LS Monthly",
    "LS_pentad": "LS Pentad",
    "QM": "QM",
    "EQM_LIN": "EQM-LIN",
}

EFFECT_COLORS: Dict[str, str] = {
    "HM": "#d62728",
    "CM": "#ff7f0e",
    "BC": "#2ca02c",
    "scenario": "#2ca02c",
    "SSP": "#1f77b4",
    "Combination (2-way)": "#c49c94",
    "Combination (3-way)": "#8c564b",
    "Combination (4-way)": "#5b3a29",
    "Residual": "#cccccc",
}

EFFECT_DISPLAY_LABELS: Dict[str, str] = {
    "scenario": "BC",
    "Combination (2-way)": "2-way",
    "Combination (3-way)": "3-way",
    "Combination (4-way)": "4-way",
}

METHOD_DISPLAY_NAMES: Dict[str, str] = {
    "hierarchical": "Hierarchical",
    "random_forest": "Random Forest",
    "gam_spline": "GAM Spline",
    "gam_spline_ridge": "GAM Spline",
}

DEFAULT_STATION_NAMES: Dict[str, str] = {
    "Q1": "Double Bridges",
    "Q8": "Navasota",
    "Q11": "Upper Pearl River",
}


@dataclass
class UQConfig:
    """Configuration for Uncertainty Quantification methods."""

    methods: List[str] = field(default_factory=lambda: list(ALL_UQ_METHODS))
    scales: List[str] = field(default_factory=lambda: list(ALL_SCALES))
    q_vars: Optional[List[str]] = None
    start_year: int = 2015
    min_samples: int = 24
    cv_folds: int = 5
    cv_strategy: str = "trajectory"
    include_year_feature: bool = False
    max_units_per_scale: Optional[int] = None
    n_jobs: Optional[int] = None
    cpu_fraction: float = 0.8
    # Random Forest settings
    rf_n_estimators: int = 400
    rf_max_depth: Optional[int] = None
    rf_min_samples_leaf: int = 2
    compute_shap: bool = False
    shap_sample_size: int = 200
    # GAM Spline Ridge settings
    gam_spline_degree: int = 3
    gam_n_knots: int = 6
    gam_ridge_alpha: float = 1.0
    gam_permutation_repeats: int = 3
    random_state: int = 42


@dataclass
class PlotConfig:
    """Configuration for UQ and hydrologic projection plots."""

    plot_groups: List[str] = field(
        default_factory=lambda: ["uq", "projections", "monthly", "distributions", "fdc"]
    )
    station_names: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_STATION_NAMES))
    percentiles: List[float] = field(default_factory=lambda: [0.99, 0.95, 0.5])
    historical_end_year: int = 2014
    periods: Dict[str, Tuple[int, int]] = field(default_factory=lambda: dict(DEFAULT_PERIODS))
    fdc_grid_size: int = 300
    fdc_log_y: bool = True
    dpi: int = 300
    uq_dpi: int = 600
    study_area_dir: Optional[str] = None
