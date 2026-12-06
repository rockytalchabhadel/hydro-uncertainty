"""Random Forest uncertainty quantification: CV R^2, grouped importances, and optional SHAP interactions."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline

from hydro_uq.config import UQConfig
from hydro_uq.uq.nonlinear_common import (
    build_cv_splits,
    create_onehot,
    decompose_oof_predictions,
    group_feature_name,
    prepare_unit_xy,
)

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


MODEL_KEY = "random_forest"


def build_random_forest_pipeline(
    categorical_cols: Sequence[str],
    numeric_cols: Sequence[str],
    config: UQConfig,
    rf_n_jobs: int = 1,
) -> Pipeline:
    """Build preprocessing + RandomForestRegressor pipeline."""
    transformers = []
    if categorical_cols:
        transformers.append(("cat", create_onehot(dense=False), list(categorical_cols)))
    if numeric_cols:
        transformers.append(("num", "passthrough", list(numeric_cols)))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    rf = RandomForestRegressor(
        n_estimators=max(1, int(config.rf_n_estimators)),
        max_depth=None if config.rf_max_depth in (None, 0) else max(1, int(config.rf_max_depth)),
        min_samples_leaf=max(1, int(config.rf_min_samples_leaf)),
        random_state=config.random_state,
        n_jobs=max(1, int(rf_n_jobs)),
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", rf)])


def extract_tree_importance(
    pipeline: Pipeline,
    categorical_cols: Sequence[str],
    numeric_cols: Sequence[str],
) -> Dict[str, float]:
    """Aggregate impurity-based feature importances back to original factor columns."""
    pre = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return {}

    feature_names = pre.get_feature_names_out()
    importances = model.feature_importances_
    if len(feature_names) != len(importances):
        return {}

    grouped: Dict[str, float] = {}
    for name, score in zip(feature_names, importances):
        group = group_feature_name(str(name), categorical_cols, numeric_cols)
        grouped[group] = grouped.get(group, 0.0) + float(score)

    total = sum(grouped.values())
    if total > 0.0:
        grouped = {k: v / total for k, v in grouped.items()}
    return grouped


def extract_shap_interactions(
    pipeline: Pipeline,
    x: pd.DataFrame,
    categorical_cols: Sequence[str],
    numeric_cols: Sequence[str],
    sample_size: int = 200,
    random_state: int = 42,
) -> List[Dict]:
    """Compute TreeSHAP 2-way, 3-way, and 4-way factor interaction importances."""
    if not SHAP_AVAILABLE:
        return []

    pre = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    try:
        explainer = shap.TreeExplainer(model)
        n_sample = max(1, int(sample_size))
        x_sample = x.sample(min(n_sample, len(x)), random_state=random_state) if len(x) > n_sample else x
        x_encoded = pre.transform(x_sample)
        if hasattr(x_encoded, "toarray"):
            x_encoded = x_encoded.toarray()

        shap_inter = explainer.shap_interaction_values(x_encoded)
        if isinstance(shap_inter, list):
            shap_inter = shap_inter[0]

        feature_names = [str(f) for f in pre.get_feature_names_out()]
        if shap_inter.ndim != 3 or shap_inter.shape[1] != len(feature_names):
            return []

        cat_set = set(categorical_cols)
        feature_to_factor = {}
        for feat_name in feature_names:
            factor = group_feature_name(feat_name, categorical_cols, numeric_cols)
            if factor in cat_set:
                feature_to_factor[feat_name] = factor

        factors_involved = sorted(set(feature_to_factor.values()))
        if len(factors_involved) < 2:
            return []

        pair_scores: Dict[Tuple[str, str], float] = {}
        for i, feat_i in enumerate(feature_names):
            if feat_i not in feature_to_factor:
                continue
            factor_i = feature_to_factor[feat_i]
            for j in range(i + 1, len(feature_names)):
                feat_j = feature_names[j]
                if feat_j not in feature_to_factor:
                    continue
                factor_j = feature_to_factor[feat_j]
                if factor_i == factor_j:
                    continue
                strength = float(np.mean(np.abs(shap_inter[:, i, j])))
                key = tuple(sorted((factor_i, factor_j)))
                pair_scores[key] = pair_scores.get(key, 0.0) + strength

        pair_total = sum(pair_scores.values())
        if pair_total > 0.0:
            pair_scores = {k: v / pair_total for k, v in pair_scores.items()}

        rows: List[Dict] = []
        for (f1, f2), score in sorted(pair_scores.items(), key=lambda item: item[1], reverse=True):
            if score > 0.0:
                rows.append({"interaction": f"{f1}:{f2}", "order": 2, "interaction_importance": float(score)})

        for order in (3, 4):
            higher_scores: Dict[Tuple[str, ...], float] = {}
            for subset in combinations(factors_involved, order):
                pairs = list(combinations(sorted(subset), 2))
                pair_vals = [pair_scores.get(tuple(sorted(p)), 0.0) for p in pairs]
                if pair_vals and min(pair_vals) > 0.0:
                    higher_scores[tuple(sorted(subset))] = float(np.mean(pair_vals))
            higher_total = sum(higher_scores.values())
            if higher_total > 0.0:
                for subset, score in sorted(higher_scores.items(), key=lambda item: item[1], reverse=True):
                    rows.append(
                        {
                            "interaction": ":".join(subset),
                            "order": order,
                            "interaction_importance": float(score / higher_total),
                        }
                    )
        return rows
    except Exception as exc:
        print(f"  Warning: SHAP interaction computation failed: {exc}")
        return []


def evaluate_random_forest_unit(
    df_unit: pd.DataFrame,
    target_col: str,
    factors: Sequence[str],
    config: UQConfig,
    n_jobs: int = 1,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Evaluate Random Forest on a single temporal unit.

    Returns (metric_rows, importance_rows, interaction_rows).
    """
    x, y, cat_cols, num_cols = prepare_unit_xy(
        df_unit,
        target_col,
        factors,
        config.min_samples,
        include_year=config.include_year_feature,
    )
    if x is None or y is None:
        return [], [], []

    df_aligned = df_unit.loc[x.index]
    cv_splits, effective_cv, n_groups = build_cv_splits(
        df_aligned,
        cat_cols=cat_cols,
        cv_strategy=config.cv_strategy,
        requested_folds=config.cv_folds,
        random_state=config.random_state,
    )
    if not cv_splits:
        return [], [], []

    n_splits = len(cv_splits)
    y_oof = np.full(len(y), np.nan, dtype=float)
    cv_scores: List[float] = []
    train_scores: List[float] = []

    try:
        for train_idx, test_idx in cv_splits:
            fold_pipe = build_random_forest_pipeline(cat_cols, num_cols, config, rf_n_jobs=n_jobs)
            x_tr, y_tr = x.iloc[train_idx], y[train_idx]
            x_te, y_te = x.iloc[test_idx], y[test_idx]
            fold_pipe.fit(x_tr, y_tr)
            pred_te = fold_pipe.predict(x_te)
            y_oof[test_idx] = pred_te
            cv_scores.append(float(r2_score(y_te, pred_te)))
            train_scores.append(float(r2_score(y_tr, fold_pipe.predict(x_tr))))
    except Exception:
        return [], [], []

    metric_rows = [
        {
            "model": MODEL_KEY,
            "n_samples": len(x),
            "n_groups": n_groups,
            "cv_strategy": effective_cv,
            "cv_folds": n_splits,
            "cv_r2_mean": float(np.mean(cv_scores)),
            "cv_r2_std": float(np.std(cv_scores)),
            "train_r2": float(np.mean(train_scores)),
        }
    ]

    oof_main, oof_inter = decompose_oof_predictions(df_aligned, y_oof, cat_cols)
    importance_rows = [
        {"model": MODEL_KEY, "factor": factor, "importance": float(score)}
        for factor, score in oof_main.items()
    ]
    interaction_rows = [{"model": MODEL_KEY, **item} for item in oof_inter]

    return metric_rows, importance_rows, interaction_rows
