"""Temporal evolution comparison plots across Hierarchical, Random Forest, and GAM Spline."""

from __future__ import annotations

import calendar
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydro_uq.config import FACTOR_DISPLAY_ORDER, SEASON_ORDER
from hydro_uq.plotting.style import (
    build_effect_order,
    configure_theme,
    load_csv_safe,
    normalize_model_key,
    normalize_uq_q_column,
    resolve_first_existing,
)


SCALE_OUTPUT_FILENAMES = {
    "monthly_mean": "comparison_Monthly_mean.png",
    "monthly_max": "comparison_Monthly_max.png",
    "seasonal_mean": "comparison_Seasonal_mean.png",
    "seasonal_max": "comparison_Seasonal_max.png",
    "annual_mean": "comparison_Annual_mean.png",
    "annual_max": "comparison_Annual_max.png",
    "doy": "comparison_DOY_mean.png",
}


def _load_nonlinear_frames(nonlinear_dir: Path) -> Dict[str, pd.DataFrame]:
    cv_file = resolve_first_existing(nonlinear_dir, ["nonlinear_model_cv_by_unit.csv"])
    imp_file = resolve_first_existing(
        nonlinear_dir, ["nonlinear_importance_by_unit.csv", "nonlinear_tree_importance_by_unit.csv"]
    )
    inter_file = resolve_first_existing(
        nonlinear_dir, ["nonlinear_interactions_by_unit.csv", "nonlinear_shap_interactions_by_unit.csv"]
    )

    cv_df = normalize_uq_q_column(load_csv_safe(cv_file))
    imp_df = normalize_uq_q_column(load_csv_safe(imp_file))
    inter_df = normalize_uq_q_column(load_csv_safe(inter_file))
    if cv_df.empty or imp_df.empty:
        return {}

    cv_df = cv_df.copy()
    cv_df["model"] = normalize_model_key(cv_df["model"])
    imp_df = imp_df.copy()
    imp_df["model"] = normalize_model_key(imp_df["model"])
    if not inter_df.empty and "model" in inter_df.columns:
        inter_df = inter_df.copy()
        inter_df["model"] = normalize_model_key(inter_df["model"])

    factor_set = set(FACTOR_DISPLAY_ORDER)
    frames: Dict[str, pd.DataFrame] = {}

    for model_key in ("random_forest", "gam_spline"):
        cv_m = cv_df[cv_df["model"] == model_key][["scale", "temporal_unit", "Q"]].drop_duplicates()
        if cv_m.empty:
            continue

        main_rows = imp_df[
            (imp_df["model"] == model_key) & (imp_df["factor"].isin(factor_set))
        ][["scale", "temporal_unit", "Q", "factor", "importance"]].rename(
            columns={"factor": "effect", "importance": "frac_of_explained"}
        )

        combo_rows = pd.DataFrame(columns=["scale", "temporal_unit", "Q", "effect", "frac_of_explained"])
        if not inter_df.empty and "order" in inter_df.columns:
            inter_m = inter_df[
                (inter_df["model"] == model_key) & (inter_df["order"].isin([2, 3, 4]))
            ][["scale", "temporal_unit", "Q", "order", "interaction_importance"]].copy()
            if not inter_m.empty:
                inter_m["effect"] = inter_m["order"].map(
                    {2: "Combination (2-way)", 3: "Combination (3-way)", 4: "Combination (4-way)"}
                )
                combo_rows = (
                    inter_m.groupby(["scale", "temporal_unit", "Q", "effect"], as_index=False)[
                        "interaction_importance"
                    ]
                    .sum()
                    .rename(columns={"interaction_importance": "frac_of_explained"})
                )

        non_empty = [f for f in (main_rows, combo_rows) if not f.empty]
        if not non_empty:
            continue
        all_rows = pd.concat(non_empty, ignore_index=True)

        merged = cv_m.merge(all_rows, on=["scale", "temporal_unit", "Q"], how="left")
        merged["frac_of_explained"] = merged["frac_of_explained"].fillna(0.0)
        frames[model_key] = merged

    return frames


def _add_unit_key(df: pd.DataFrame, scale_name: str) -> pd.DataFrame:
    out = df.copy()
    if scale_name.startswith("seasonal"):
        if "temporal_label" in out.columns and out["temporal_label"].notna().any():
            out["unit_key"] = out["temporal_label"].astype(str)
        else:
            out["unit_key"] = out["temporal_unit"].astype(str)
    else:
        out["unit_key"] = pd.to_numeric(out["temporal_unit"], errors="coerce")
    return out


def _get_effect_series(
    df_q: pd.DataFrame, units: List, unit_col: str, effect_order: List[str]
) -> np.ndarray:
    matrix = []
    for effect in effect_order:
        vals = []
        for unit in units:
            if effect.startswith("Combination ("):
                bucket_mask = (df_q["effect"] == effect) & (df_q[unit_col] == unit)
                if bucket_mask.any():
                    val = float(df_q.loc[bucket_mask, "frac_of_explained"].sum())
                else:
                    order = int(effect.split("(")[1].split("-way")[0])
                    raw_mask = (
                        df_q["effect"].astype(str).str.count(":").add(1) == order
                    ) & (df_q[unit_col] == unit)
                    val = float(df_q.loc[raw_mask, "frac_of_explained"].sum()) if raw_mask.any() else 0.0
            else:
                mask = (df_q["effect"] == effect) & (df_q[unit_col] == unit)
                val = float(df_q.loc[mask, "frac_of_explained"].mean()) if mask.any() else 0.0
            vals.append(val if not np.isnan(val) else 0.0)
        matrix.append(vals)

    y = np.asarray(matrix, dtype=float)
    if y.size == 0:
        return y
    col_sums = y.sum(axis=0)
    nonzero = col_sums > 0
    y[:, nonzero] = y[:, nonzero] / col_sums[nonzero]
    return y


def _plot_single_scale(
    scale_name: str,
    method_specs: List[Tuple[str, pd.DataFrame]],
    q_var: str,
    effect_order: List[str],
    labels: List[str],
    effect_colors: List[str],
    output_file: Path,
    dpi: int = 600,
) -> None:
    is_seasonal = "seasonal" in scale_name
    is_annual = "annual" in scale_name
    is_doy = scale_name == "doy"
    is_monthly = "monthly" in scale_name

    all_unit_keys = pd.concat(
        [df["unit_key"].dropna() for _name, df in method_specs if not df.empty],
        ignore_index=True,
    )
    if all_unit_keys.empty:
        return

    if is_monthly:
        units = sorted({int(m) for m in all_unit_keys.unique()})
        x_pos = np.arange(len(units))
        x_ticklabels = [calendar.month_abbr[m] for m in units]
        x_label = "Month"
    elif is_seasonal:
        present = set(all_unit_keys.astype(str).unique())
        units = [s for s in SEASON_ORDER if s in present]
        x_pos = np.arange(len(units))
        x_ticklabels = units
        x_label = "Season"
    elif is_annual:
        units = sorted({int(y) for y in all_unit_keys.unique()})
        x_pos = np.arange(len(units))
        x_ticklabels = None
        x_label = "Year"
    else:
        units = sorted({int(d) for d in all_unit_keys.unique()})
        x_pos = np.arange(len(units))
        x_ticklabels = None
        x_label = "Day of Year"

    # Use a 2x2 layout (up to 3 method panels + 1 dedicated legend panel)
    n_methods = len(method_specs)
    if n_methods == 1:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [4, 1]})
        axes_flat = [axes[0]]
        legend_ax = axes[1]
        left_col_indices = {0}
    else:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
        axes_flat = list(axes.flatten())
        legend_ax = axes_flat[3]
        left_col_indices = {0, 2}

    for panel_idx, (method_name, method_df) in enumerate(method_specs[:3]):
        ax = axes_flat[panel_idx]
        df_q = method_df[method_df["Q"] == q_var].copy()
        y_arr = _get_effect_series(df_q, units, "unit_key", effect_order)

        if is_seasonal or len(units) == 1:
            bottom = np.zeros(len(x_pos), dtype=float)
            for i in range(len(labels)):
                ax.bar(
                    x_pos,
                    y_arr[i],
                    bottom=bottom,
                    color=effect_colors[i],
                    alpha=0.85,
                    width=0.7,
                )
                bottom += y_arr[i]
        else:
            ax.stackplot(x_pos, y_arr, colors=effect_colors, alpha=0.82)

        ax.set_title(method_name, fontsize=15, fontweight="bold")
        if panel_idx in left_col_indices:
            ax.set_ylabel("Fraction of Explained Variance", fontsize=13)
        ax.set_xlabel(x_label, fontsize=13)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.1, 0.2))
        ax.tick_params(axis="y", labelsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        if is_monthly or is_seasonal or len(units) == 1:
            ax.set_xlim(-0.5, len(units) - 0.5)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_ticklabels if x_ticklabels else [str(u) for u in units], fontsize=11)
        elif is_annual:
            ax.set_xlim(0, max(1, len(units) - 1))
            tick_indices = [i for i, yr in enumerate(units) if yr % 20 == 0]
            if not tick_indices:
                step = max(1, len(units) // 5)
                tick_indices = list(range(0, len(units), step))
            ax.set_xticks(tick_indices)
            ax.set_xticklabels([str(units[i]) for i in tick_indices], fontsize=11)
        elif is_doy:
            ax.set_xlim(0, max(1, len(units) - 1))
            step = 50 if len(units) > 60 else max(1, len(units) // 6)
            tick_indices = list(range(0, len(units), step))
            ax.set_xticks(tick_indices)
            ax.set_xticklabels([str(units[i]) for i in tick_indices], fontsize=11)

    # Hide unused subplot if exactly 2 methods in 2x2 grid
    if n_methods == 2:
        axes_flat[2].axis("off")

    legend_ax.axis("off")
    handles = [
        mpatches.Patch(facecolor=effect_colors[i], edgecolor="black", label=labels[i])
        for i in range(len(labels))
    ]
    legend_ax.legend(handles=handles, loc="center", ncol=1, fontsize=12, frameon=True)

    plt.subplots_adjust(wspace=0.2, hspace=0.28, bottom=0.08, top=0.92)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved temporal UQ comparison -> {output_file}")


def plot_uq_temporal_comparisons(
    uq_dir: str | Path,
    output_dir: str | Path,
    nonlinear_dir: Optional[str | Path] = None,
    dpi: int = 600,
) -> List[Path]:
    """Generate temporal comparison plots across all available scales and UQ methods."""
    configure_theme(font_size=14)
    uq_path = Path(uq_dir)
    nl_path = Path(nonlinear_dir) if nonlinear_dir else uq_path
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    available_methods: List[Tuple[str, pd.DataFrame]] = []

    hier_df = normalize_uq_q_column(load_csv_safe(uq_path / "hierarchical_uncertainty_all_scales.csv"))
    if not hier_df.empty:
        hier_df = hier_df[hier_df["effect"] != "Residual"].copy()
        available_methods.append(("Hierarchical", hier_df))

    nl_frames = _load_nonlinear_frames(nl_path)
    if "random_forest" in nl_frames:
        available_methods.append(("Random Forest", nl_frames["random_forest"]))
    if "gam_spline" in nl_frames:
        available_methods.append(("GAM Spline", nl_frames["gam_spline"]))

    if not available_methods:
        print(f"  Skipping temporal UQ plots: no UQ results found in {uq_path}.")
        return []

    all_dfs = [df for _name, df in available_methods]
    q_vars = sorted(set().union(*[set(df["Q"].dropna().astype(str)) for df in all_dfs]))
    effect_order, labels, effect_colors = build_effect_order(all_dfs)

    saved_files: List[Path] = []
    for scale_name, filename in SCALE_OUTPUT_FILENAMES.items():
        scale_methods = [
            (name, _add_unit_key(df[df["scale"] == scale_name], scale_name))
            for name, df in available_methods
            if not df[df["scale"] == scale_name].empty
        ]
        if not scale_methods:
            continue

        for q_var in q_vars:
            target = out_path / filename
            if len(q_vars) > 1:
                target = target.with_name(f"{target.stem}_{q_var}{target.suffix}")
            _plot_single_scale(
                scale_name=scale_name,
                method_specs=scale_methods,
                q_var=q_var,
                effect_order=effect_order,
                labels=labels,
                effect_colors=effect_colors,
                output_file=target,
                dpi=dpi,
            )
            saved_files.append(target)

    return saved_files


def plot_multi_area_uq_temporal_comparisons(
    area_uq_dirs: Dict[str, str | Path],
    output_dir: str | Path,
    dpi: int = 600,
) -> List[Path]:
    """Generate 3x3 (watersheds x UQ methods) temporal comparison plots for each scale.

    Rows correspond to watersheds and columns correspond to UQ methods
    (Hierarchical, Random Forest, GAM Spline), producing one combined figure
    per temporal scale (monthly_mean, monthly_max, seasonal_mean, seasonal_max,
    annual_mean, annual_max, doy).
    """
    configure_theme(font_size=13)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    method_display_order = ["Hierarchical", "Random Forest", "GAM Spline"]
    area_records: List[Dict] = []

    for area_label, uq_dir in area_uq_dirs.items():
        uq_path = Path(uq_dir)
        methods_map: Dict[str, pd.DataFrame] = {}

        hier_df = normalize_uq_q_column(load_csv_safe(uq_path / "hierarchical_uncertainty_all_scales.csv"))
        if not hier_df.empty:
            methods_map["Hierarchical"] = hier_df[hier_df["effect"] != "Residual"].copy()

        nl_frames = _load_nonlinear_frames(uq_path)
        if "random_forest" in nl_frames:
            methods_map["Random Forest"] = nl_frames["random_forest"]
        if "gam_spline" in nl_frames:
            methods_map["GAM Spline"] = nl_frames["gam_spline"]

        if not methods_map:
            print(f"  Skipping '{area_label}': no UQ results found in {uq_path}.")
            continue

        q_vars = sorted(
            set().union(*[set(df["Q"].dropna().astype(str)) for df in methods_map.values()])
        )
        if not q_vars:
            continue

        area_records.append(
            {
                "label": area_label,
                "q_var": q_vars[0],
                "methods": methods_map,
            }
        )

    if not area_records:
        return []

    all_dfs = [df for rec in area_records for df in rec["methods"].values()]
    effect_order, labels, effect_colors = build_effect_order(all_dfs)

    present_methods = [
        m for m in method_display_order if any(m in rec["methods"] for rec in area_records)
    ]
    if not present_methods:
        return []

    n_rows = len(area_records)
    n_cols = len(present_methods)
    saved_files: List[Path] = []

    for scale_name, base_filename in SCALE_OUTPUT_FILENAMES.items():
        is_seasonal = "seasonal" in scale_name
        is_annual = "annual" in scale_name
        is_doy = scale_name == "doy"
        is_monthly = "monthly" in scale_name

        # Collect scale-filtered frames per (area, method)
        scale_grid: List[List[pd.DataFrame]] = []
        unit_series_list: List[pd.Series] = []
        for rec in area_records:
            row_dfs: List[pd.DataFrame] = []
            for m_name in present_methods:
                df_m = rec["methods"].get(m_name, pd.DataFrame())
                if not df_m.empty:
                    sub = df_m[(df_m["scale"] == scale_name) & (df_m["Q"] == rec["q_var"])]
                    sub = _add_unit_key(sub, scale_name) if not sub.empty else pd.DataFrame()
                else:
                    sub = pd.DataFrame()
                if not sub.empty:
                    unit_series_list.append(sub["unit_key"].dropna())
                row_dfs.append(sub)
            scale_grid.append(row_dfs)

        if not unit_series_list:
            continue

        all_unit_keys = pd.concat(unit_series_list, ignore_index=True)
        if all_unit_keys.empty:
            continue

        if is_monthly:
            units = sorted({int(m) for m in all_unit_keys.unique()})
            x_pos = np.arange(len(units))
            x_ticklabels = [calendar.month_abbr[m] for m in units]
            x_label = "Month"
        elif is_seasonal:
            present = set(all_unit_keys.astype(str).unique())
            units = [s for s in SEASON_ORDER if s in present]
            x_pos = np.arange(len(units))
            x_ticklabels = units
            x_label = "Season"
        elif is_annual:
            units = sorted({int(y) for y in all_unit_keys.unique()})
            x_pos = np.arange(len(units))
            x_ticklabels = None
            x_label = "Year"
        else:
            units = sorted({int(d) for d in all_unit_keys.unique()})
            x_pos = np.arange(len(units))
            x_ticklabels = None
            x_label = "Day of Year"

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(5.3 * n_cols, 3.2 * n_rows),
            sharex="col",
            sharey="row",
            squeeze=False,
        )

        for r_idx, rec in enumerate(area_records):
            for c_idx, m_name in enumerate(present_methods):
                ax = axes[r_idx, c_idx]
                df_cell = scale_grid[r_idx][c_idx]
                if not df_cell.empty:
                    y_arr = _get_effect_series(df_cell, units, "unit_key", effect_order)
                    if is_seasonal or len(units) == 1:
                        bottom = np.zeros(len(x_pos), dtype=float)
                        for i in range(len(labels)):
                            ax.bar(
                                x_pos,
                                y_arr[i],
                                bottom=bottom,
                                color=effect_colors[i],
                                alpha=0.85,
                                width=0.68,
                            )
                            bottom += y_arr[i]
                    else:
                        ax.stackplot(x_pos, y_arr, colors=effect_colors, alpha=0.82)

                if r_idx == 0:
                    ax.set_title(m_name, fontsize=16, fontweight="bold", pad=10)
                if c_idx == 0:
                    ax.set_ylabel(rec["label"], fontsize=14, fontweight="bold", labelpad=8)

                ax.set_ylim(0, 1)
                ax.set_yticks(np.arange(0, 1.1, 0.2))
                ax.tick_params(axis="y", labelsize=11.5)
                ax.grid(axis="y", linestyle="--", alpha=0.45)

                if is_monthly or is_seasonal or len(units) == 1:
                    ax.set_xlim(-0.5, len(units) - 0.5)
                    ax.set_xticks(x_pos)
                    if r_idx == n_rows - 1:
                        ax.set_xticklabels(
                            x_ticklabels if x_ticklabels else [str(u) for u in units],
                            fontsize=11,
                        )
                elif is_annual:
                    ax.set_xlim(0, max(1, len(units) - 1))
                    tick_indices = [i for i, yr in enumerate(units) if yr % 20 == 0]
                    if not tick_indices:
                        step = max(1, len(units) // 5)
                        tick_indices = list(range(0, len(units), step))
                    ax.set_xticks(tick_indices)
                    if r_idx == n_rows - 1:
                        ax.set_xticklabels([str(units[i]) for i in tick_indices], fontsize=11.5)
                elif is_doy:
                    ax.set_xlim(0, max(1, len(units) - 1))
                    step = 50 if len(units) > 60 else max(1, len(units) // 6)
                    tick_indices = list(range(0, len(units), step))
                    ax.set_xticks(tick_indices)
                    if r_idx == n_rows - 1:
                        ax.set_xticklabels([str(units[i]) for i in tick_indices], fontsize=11.5)

        fig.tight_layout(w_pad=1.2, h_pad=0.9)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()
        fig_w = fig.get_figwidth()
        fig_h = fig.get_figheight()

        x_center = 0.5 * (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1)
        y_center = 0.5 * (axes[-1, 0].get_position().y0 + axes[0, 0].get_position().y1)
        left_x = min(
            inv.transform((ax.get_tightbbox(renderer).x0, 0.0))[0]
            for ax in axes[:, 0]
        )
        bottom_y = min(
            inv.transform((0.0, ax.get_tightbbox(renderer).y0))[1]
            for ax in axes[-1, :]
        )

        fig.supylabel(
            "Fraction of Explained Variance",
            fontsize=15,
            x=left_x - 0.14 / fig_w,
            y=y_center,
            ha="right",
        )
        supxlabel = fig.supxlabel(
            x_label,
            fontsize=15,
            x=x_center,
            y=bottom_y - 0.12 / fig_h,
            va="top",
        )
        fig.canvas.draw()
        label_bottom_y = inv.transform((0.0, supxlabel.get_window_extent(renderer).y0))[1]

        handles = [
            mpatches.Patch(facecolor=effect_colors[i], edgecolor="black", label=labels[i])
            for i in range(len(labels))
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(x_center, label_bottom_y - 0.14 / fig_h),
            ncol=len(handles),
            fontsize=12,
            frameon=True,
            title="Uncertainty Source",
            title_fontsize=12.5,
            columnspacing=1.2,
            handletextpad=0.5,
        )

        stem = Path(base_filename).stem
        out_file = out_path / f"{stem}_all_areas.png"
        plt.savefig(out_file, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved_files.append(out_file)
        print(f"  Saved multi-area temporal UQ comparison -> {out_file}")

    return saved_files
