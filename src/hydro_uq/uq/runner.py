"""Unified Uncertainty Quantification runner for Hierarchical, Random Forest, and GAM Spline."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from hydro_uq.config import ALL_SCALES, UQConfig
from hydro_uq.data import (
    aggregate_temporal_scales,
    detect_factor_columns,
    detect_q_columns,
    load_ensemble_data,
    normalize_q_columns,
    resolve_n_jobs,
    scale_unit_spec,
)
from hydro_uq.uq.gam_spline import evaluate_gam_spline_unit
from hydro_uq.uq.hierarchical import run_hierarchical_uq
from hydro_uq.uq.random_forest import evaluate_random_forest_unit


def _eval_nonlinear_task(task) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    scale_name, unit_val, q_var, df_unit, factors, config, run_rf, run_gam, inner_n_jobs = task
    unit_meta = {"scale": scale_name, "temporal_unit": unit_val, "Q": q_var}
    m_all: List[Dict] = []
    imp_all: List[Dict] = []
    inter_all: List[Dict] = []

    if run_rf:
        m_rows, imp_rows, inter_rows = evaluate_random_forest_unit(
            df_unit, q_var, factors, config, n_jobs=inner_n_jobs
        )
        for r in m_rows:
            r.update(unit_meta)
        for r in imp_rows:
            r.update(unit_meta)
        for r in inter_rows:
            r.update(unit_meta)
        m_all.extend(m_rows)
        imp_all.extend(imp_rows)
        inter_all.extend(inter_rows)

    if run_gam:
        m_rows, imp_rows, inter_rows = evaluate_gam_spline_unit(
            df_unit, q_var, factors, config, n_jobs=inner_n_jobs
        )
        for r in m_rows:
            r.update(unit_meta)
        for r in imp_rows:
            r.update(unit_meta)
        for r in inter_rows:
            r.update(unit_meta)
        m_all.extend(m_rows)
        imp_all.extend(imp_rows)
        inter_all.extend(inter_rows)

    return m_all, imp_all, inter_all


def _summarize_cv_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame(
            columns=[
                "scale", "Q", "model",
                "cv_r2_mean_avg", "cv_r2_mean_median", "cv_r2_mean_min",
                "cv_r2_mean_max", "cv_r2_mean_std",
                "n_units", "n_positive", "positive_fraction",
            ]
        )
    summary = (
        metrics_df.groupby(["scale", "Q", "model"], as_index=False)
        .agg(
            cv_r2_mean_avg=("cv_r2_mean", "mean"),
            cv_r2_mean_median=("cv_r2_mean", "median"),
            cv_r2_mean_min=("cv_r2_mean", "min"),
            cv_r2_mean_max=("cv_r2_mean", "max"),
            cv_r2_mean_std=("cv_r2_mean", "std"),
            n_units=("cv_r2_mean", "count"),
            n_positive=("cv_r2_mean", lambda s: int((s > 0).sum())),
        )
    )
    summary["positive_fraction"] = np.where(
        summary["n_units"] > 0,
        summary["n_positive"] / summary["n_units"],
        np.nan,
    )
    return summary


def run_uq_pipeline(
    df: Optional[pd.DataFrame],
    output_dir: str | Path,
    config: UQConfig,
    input_path: Optional[str | Path] = None,
) -> Dict[str, Path]:
    """Run requested UQ methods (Hierarchical, Random Forest, GAM Spline) and save CSVs.

    Pass either an already-loaded ``df`` (to avoid reloading large parquet files when
    called from the full pipeline) or ``input_path``.
    """
    if df is None:
        if input_path is None:
            raise ValueError("Either 'df' or 'input_path' must be provided.")
        print(f"[UQ] Loading dataset from {input_path}...")
        df = load_ensemble_data(input_path, q_vars=config.q_vars)

    df = normalize_q_columns(df, q_vars=config.q_vars)
    factors = detect_factor_columns(df)
    if not factors:
        raise ValueError("No supported factor columns found (expected SSP, CM, BC/scenario, HM).")
    q_vars = detect_q_columns(df, requested=config.q_vars)

    n_jobs = resolve_n_jobs(config.n_jobs, config.cpu_fraction)
    requested_methods = list(dict.fromkeys(config.methods))
    requested_scales = [s for s in ALL_SCALES if s in set(config.scales)]

    print(f"[UQ] Factors: {factors} | Q variables: {q_vars}")
    print(
        f"[UQ] Methods: {requested_methods} | Scales: {requested_scales} "
        f"| CV: {config.cv_strategy} ({config.cv_folds}-fold, include_year={config.include_year_feature}) "
        f"| Workers: {n_jobs}"
    )

    print(f"[UQ] Aggregating daily ensemble data across {len(requested_scales)} temporal scales (year >= {config.start_year})...")
    aggregations = aggregate_temporal_scales(
        df,
        factors=factors,
        q_vars=q_vars,
        scales=requested_scales,
        start_year=config.start_year,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written_files: Dict[str, Path] = {}

    # 1. Hierarchical Variance Decomposition
    if "hierarchical" in requested_methods:
        print("\n[UQ 1/3] Running Hierarchical variance decomposition...")
        hier_df = run_hierarchical_uq(
            aggregations=aggregations,
            factors=factors,
            q_vars=q_vars,
            n_jobs=n_jobs,
            max_units_per_scale=config.max_units_per_scale,
        )
        hier_file = out_path / "hierarchical_uncertainty_all_scales.csv"
        hier_df.to_csv(hier_file, index=False)
        written_files["hierarchical"] = hier_file
        print(f"  Saved {len(hier_df)} rows -> {hier_file}")

    # 2. Nonlinear Methods (Random Forest and/or GAM Spline)
    run_rf = "random_forest" in requested_methods
    run_gam = "gam_spline" in requested_methods
    if run_rf or run_gam:
        active_nl = [m for m in ("random_forest", "gam_spline") if m in requested_methods]
        print(f"\n[UQ] Running nonlinear models: {', '.join(active_nl)}...")
        metric_rows: List[Dict] = []
        importance_rows: List[Dict] = []
        interaction_rows: List[Dict] = []

        for scale_name in tqdm(requested_scales, desc="Scales", unit="scale"):
            df_scale = aggregations.get(scale_name)
            if df_scale is None or df_scale.empty:
                continue

            unit_col, unit_values = scale_unit_spec(scale_name, df_scale)
            if config.max_units_per_scale is not None:
                unit_values = unit_values[: max(0, config.max_units_per_scale)]

            grouped_units = {u: grp for u, grp in df_scale.groupby(unit_col, sort=False)}
            unit_tasks = []
            max_unit_rows = 0
            for unit_val in unit_values:
                df_unit = grouped_units.get(unit_val)
                if df_unit is None or df_unit.empty:
                    continue
                max_unit_rows = max(max_unit_rows, len(df_unit))
                for q_var in q_vars:
                    keep_cols = list(
                        dict.fromkeys([c for c in ([q_var, "year"] + factors) if c in df_unit.columns])
                    )
                    unit_tasks.append((scale_name, unit_val, q_var, df_unit[keep_cols]))

            if not unit_tasks:
                continue

            # For many small units (annual/DOY), parallelize across units; for large
            # multi-year units (monthly/seasonal), parallelize trees inside each unit.
            use_unit_pool = n_jobs > 1 and len(unit_tasks) >= 8 and max_unit_rows <= 5000
            if use_unit_pool:
                pool_tasks = [
                    (sc, uv, qv, d_u, factors, config, run_rf, run_gam, 1)
                    for sc, uv, qv, d_u in unit_tasks
                ]
                chunksize = max(1, len(pool_tasks) // (n_jobs * 4))
                with ProcessPoolExecutor(max_workers=n_jobs) as executor:
                    for m_rows, imp_rows, inter_rows in tqdm(
                        executor.map(_eval_nonlinear_task, pool_tasks, chunksize=chunksize),
                        total=len(pool_tasks),
                        desc=f"  {scale_name}",
                        leave=False,
                    ):
                        metric_rows.extend(m_rows)
                        importance_rows.extend(imp_rows)
                        interaction_rows.extend(inter_rows)
            else:
                for sc, uv, qv, d_u in tqdm(unit_tasks, desc=f"  {scale_name}", leave=False):
                    m_rows, imp_rows, inter_rows = _eval_nonlinear_task(
                        (sc, uv, qv, d_u, factors, config, run_rf, run_gam, n_jobs)
                    )
                    metric_rows.extend(m_rows)
                    importance_rows.extend(imp_rows)
                    interaction_rows.extend(inter_rows)

        metrics_df = pd.DataFrame(metric_rows)
        summary_df = _summarize_cv_metrics(metrics_df)
        importance_df = pd.DataFrame(importance_rows)
        interaction_df = pd.DataFrame(interaction_rows)

        metrics_file = out_path / "nonlinear_model_cv_by_unit.csv"
        summary_file = out_path / "nonlinear_model_cv_summary.csv"
        importance_file = out_path / "nonlinear_importance_by_unit.csv"
        interaction_file = out_path / "nonlinear_interactions_by_unit.csv"

        metrics_df.to_csv(metrics_file, index=False)
        summary_df.to_csv(summary_file, index=False)
        importance_df.to_csv(importance_file, index=False)
        interaction_df.to_csv(interaction_file, index=False)

        written_files.update(
            {
                "nonlinear_cv_by_unit": metrics_file,
                "nonlinear_cv_summary": summary_file,
                "nonlinear_importance": importance_file,
                "nonlinear_interactions": interaction_file,
            }
        )
        print(
            f"  Saved nonlinear outputs -> {out_path} "
            f"(metrics={len(metrics_df)}, importance={len(importance_df)}, interactions={len(interaction_df)})"
        )

    return written_files
