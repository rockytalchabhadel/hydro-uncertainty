"""Shared preprocessing and grouped CV helpers for nonlinear UQ models (Random Forest, GAM Spline)."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder

from hydro_uq.config import ALL_CV_STRATEGIES


def create_onehot(dense: bool = False) -> OneHotEncoder:
    """Create a version-safe sklearn OneHotEncoder."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=not dense)


def safe_cv_folds(n_samples: int, requested_folds: int) -> int:
    """Determine a valid number of CV folds given sample size."""
    if n_samples < 6:
        return 0
    return max(3, min(int(requested_folds), n_samples // 2))


def safe_group_cv_folds(n_groups: int, requested_folds: int) -> int:
    """Determine a valid number of grouped CV folds given unique group count."""
    if n_groups < 3:
        return 0
    return max(3, min(int(requested_folds), n_groups))


def _shuffled_group_splits(
    groups: np.ndarray,
    requested_folds: int,
    random_state: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], int]:
    """Partition indivisible groups into balanced, reproducible folds with zero group overlap."""
    unique_groups = np.unique(groups)
    n_groups = int(len(unique_groups))
    n_splits = safe_group_cv_folds(n_groups, requested_folds)
    if n_splits == 0:
        return [], n_groups

    rng = np.random.default_rng(random_state)
    shuffled = unique_groups.copy()
    rng.shuffle(shuffled)
    fold_map = {grp: idx % n_splits for idx, grp in enumerate(shuffled)}
    fold_ids = np.array([fold_map[g] for g in groups], dtype=int)

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for fold_idx in range(n_splits):
        train_idx = np.where(fold_ids != fold_idx)[0]
        test_idx = np.where(fold_ids == fold_idx)[0]
        if train_idx.size > 0 and test_idx.size > 0:
            splits.append((train_idx, test_idx))
    return splits, n_groups


def _group_keys(df_aligned: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """Build deterministic string group identifiers from one or more columns."""
    valid_cols = [c for c in cols if c in df_aligned.columns]
    if not valid_cols:
        return np.arange(len(df_aligned), dtype=str)
    if len(valid_cols) == 1:
        return df_aligned[valid_cols[0]].astype(str).to_numpy()
    return df_aligned[valid_cols].astype(str).agg("|".join, axis=1).to_numpy()


def build_cv_splits(
    df_aligned: pd.DataFrame,
    cat_cols: Sequence[str],
    cv_strategy: str = "trajectory",
    requested_folds: int = 5,
    random_state: int = 42,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], str, int]:
    """Build structured cross-validation splits to prevent trajectory/temporal leakage.

    Supported strategies:
      - ``trajectory`` (default): Group by full simulation trajectory (all factor columns,
        e.g. ``SSP|CM|BC|HM``) so observations from the same simulation run never appear in
        both train and test folds.
      - ``forcing``: Group by climate-forcing trajectory (all factors excluding ``HM``,
        e.g. ``SSP|CM|BC``).
      - ``climate``: Group by climate realization (``SSP|CM``).
      - ``year_block``: Contiguous multi-year blocks on multi-year scales (``monthly_*``,
        ``seasonal_*``); automatically falls back to ``trajectory`` on single-year / ``doy``
        slices where fewer than 3 distinct years exist.
      - ``kfold``: Legacy random row-level ``KFold(shuffle=True)``.

    Returns ``(splits, effective_strategy, n_groups)``.
    """
    if cv_strategy not in ALL_CV_STRATEGIES:
        raise ValueError(
            f"Unsupported cv_strategy '{cv_strategy}'. Expected one of {ALL_CV_STRATEGIES}."
        )

    n_rows = len(df_aligned)
    if cv_strategy == "kfold":
        n_splits = safe_cv_folds(n_rows, requested_folds)
        if n_splits == 0:
            return [], "kfold", n_rows
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(kf.split(np.arange(n_rows))), "kfold", n_rows

    if cv_strategy == "year_block":
        if "year" in df_aligned.columns:
            years = df_aligned["year"].to_numpy()
            unique_years = np.sort(np.unique(years[~pd.isna(years)]))
            n_years = int(len(unique_years))
            n_splits = safe_group_cv_folds(n_years, requested_folds)
            if n_splits > 0:
                blocks = np.array_split(unique_years, n_splits)
                fold_map = {yr: idx for idx, block in enumerate(blocks) for yr in block}
                fold_ids = np.array([fold_map[yr] for yr in years], dtype=int)
                splits = [
                    (np.where(fold_ids != k)[0], np.where(fold_ids == k)[0])
                    for k in range(n_splits)
                ]
                splits = [(tr, te) for tr, te in splits if tr.size > 0 and te.size > 0]
                return splits, "year_block", n_years
        # Single-year or DOY slices fall back cleanly to trajectory grouping
        cv_strategy = "trajectory"

    if cv_strategy == "forcing":
        forcing_cols = [c for c in cat_cols if c != "HM"] or list(cat_cols)
        groups = _group_keys(df_aligned, forcing_cols)
        splits, n_groups = _shuffled_group_splits(groups, requested_folds, random_state)
        return splits, "forcing", n_groups

    if cv_strategy == "climate":
        climate_cols = [c for c in ("SSP", "CM") if c in df_aligned.columns] or list(cat_cols)
        groups = _group_keys(df_aligned, climate_cols)
        splits, n_groups = _shuffled_group_splits(groups, requested_folds, random_state)
        return splits, "climate", n_groups

    # Default: "trajectory" — full simulation run (all factor columns, e.g. SSP|CM|BC|HM)
    groups = _group_keys(df_aligned, cat_cols)
    splits, n_groups = _shuffled_group_splits(groups, requested_folds, random_state)
    return splits, "trajectory", n_groups


def prepare_unit_xy(
    df_unit: pd.DataFrame,
    target_col: str,
    factors: Sequence[str],
    min_samples: int,
    include_year: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray, List[str], List[str]] | Tuple[None, None, List[str], List[str]]:
    """Extract clean feature matrix X and response y for one temporal unit.

    By default (``include_year=False``), only the uncertainty factor columns
    (e.g. ``SSP, CM, BC, HM``) are used as predictors so Random Forest and GAM
    evaluate the exact same factor space as Hierarchical ANOVA and cannot overfit
    shared-year GCM weather realizations across sibling BC/HM runs. Set
    ``include_year=True`` to include ``year`` as an optional numeric predictor on
    multi-year slices.
    """
    categorical_cols = [f for f in factors if f in df_unit.columns]
    numeric_cols: List[str] = []
    if include_year and "year" in df_unit.columns and df_unit["year"].nunique(dropna=True) > 1:
        numeric_cols.append("year")

    predictor_cols = categorical_cols + numeric_cols
    if not predictor_cols or target_col not in df_unit.columns:
        return None, None, [], []

    work = df_unit[predictor_cols + [target_col]].dropna()
    if len(work) < min_samples:
        return None, None, [], []

    y = work[target_col].to_numpy(dtype=float)
    if np.var(y) == 0.0:
        return None, None, [], []

    return work[predictor_cols].copy(), y, categorical_cols, numeric_cols


def decompose_oof_predictions(
    df_aligned: pd.DataFrame,
    y_oof: np.ndarray,
    factors: Sequence[str],
) -> Tuple[Dict[str, float], List[Dict]]:
    """Decompose out-of-fold model predictions via Functional ANOVA / HDMR.

    Applies the exact same orthogonal variance decomposition used by Hierarchical
    ANOVA to a model's out-of-fold predictions ``y_oof``, yielding apples-to-apples
    main-effect and 2/3/4-way interaction variance fractions that sum identically
    to 1.0 over the model's explained prediction variance.
    """
    from hydro_uq.uq.hierarchical import hierarchical_variance_decomposition

    present_factors = [f for f in factors if f in df_aligned.columns]
    if not present_factors or len(y_oof) != len(df_aligned):
        return {}, []

    valid_mask = np.isfinite(y_oof)
    if int(np.sum(valid_mask)) < 2:
        return {}, []

    work = df_aligned.loc[df_aligned.index[valid_mask], present_factors].copy()
    work["__yhat__"] = y_oof[valid_mask]
    fracs = hierarchical_variance_decomposition(work, "__yhat__", present_factors)

    explained_total = sum(v for k, v in fracs.items() if k != "Residual")
    if explained_total <= 0.0:
        return {f: 0.0 for f in present_factors}, []

    main_norm: Dict[str, float] = {}
    interaction_rows: List[Dict] = []
    for effect, val in fracs.items():
        if effect == "Residual":
            continue
        share = float(val / explained_total)
        if ":" not in effect:
            main_norm[effect] = share
        else:
            order = effect.count(":") + 1
            if order in (2, 3, 4):
                interaction_rows.append(
                    {
                        "interaction": effect,
                        "order": order,
                        "interaction_importance": share,
                    }
                )

    for f in present_factors:
        main_norm.setdefault(f, 0.0)
    return main_norm, interaction_rows


def group_feature_name(
    feature_name: str,
    categorical_cols: Sequence[str],
    numeric_cols: Sequence[str],
) -> str:
    """Map an encoded sklearn feature name back to its parent factor/column name."""
    if feature_name.startswith("cat__"):
        token = feature_name.split("cat__", 1)[1]
        for col in categorical_cols:
            if token.startswith(f"{col}_"):
                return col
        return "categorical_other"

    if feature_name.startswith("num__"):
        token = feature_name.split("num__", 1)[1]
        for col in numeric_cols:
            if token == col or token.startswith(f"{col}_"):
                return col
        return "numeric_other"

    return "other"
