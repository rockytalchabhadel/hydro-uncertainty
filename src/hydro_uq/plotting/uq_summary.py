"""Summary comparison plot across temporal scales: Hierarchical vs Random Forest vs GAM Spline."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydro_uq.config import ALL_SCALES, FACTOR_DISPLAY_ORDER
from hydro_uq.plotting.style import (
    build_effect_colors,
    canonicalize_effect_label,
    configure_theme,
    effect_display_label,
    load_csv_safe,
    normalize_model_key,
    normalize_uq_q_column,
    resolve_first_existing,
)


NONLINEAR_METHOD_STYLES = {
    "random_forest": ("Random Forest", 0.80, "\\\\"),
    "gam_spline": ("GAM Spline", 0.80, ".."),
}


def _prepare_summary(df_clean: pd.DataFrame, is_nonlinear: bool = False) -> pd.DataFrame:
    if df_clean.empty:
        return pd.DataFrame(columns=["scale", "Q", "effect", "frac_of_total", "frac_norm"])

    if is_nonlinear:
        df_summary = df_clean[["scale", "Q", "effect", "frac_of_total"]].copy()
        totals = df_summary.groupby(["scale", "Q"])["frac_of_total"].sum().rename("total")
        df_summary = df_summary.merge(totals, on=["scale", "Q"], how="left")
        df_summary["frac_norm"] = df_summary["frac_of_total"] / df_summary["total"].where(
            df_summary["total"] > 0, 1.0
        )
        return df_summary.drop(columns=["total"])

    df_work = df_clean.copy()
    df_work["effect"] = df_work["effect"].astype(str).apply(canonicalize_effect_label)
    df_summary = (
        df_work.groupby(["scale", "Q", "effect"], as_index=False)["frac_of_total"]
        .mean()
        .fillna(0.0)
    )

    inter_mask = df_summary["effect"].str.contains(":", regex=False, na=False)
    inter_rows = df_summary[inter_mask].copy()
    if not inter_rows.empty:
        inter_rows["effect"] = (
            inter_rows["effect"]
            .astype(str)
            .str.count(":")
            .add(1)
            .map({2: "Combination (2-way)", 3: "Combination (3-way)", 4: "Combination (4-way)"})
        )
        combo_rows = inter_rows.groupby(["scale", "Q", "effect"], as_index=False)["frac_of_total"].sum()
    else:
        combo_rows = pd.DataFrame(columns=["scale", "Q", "effect", "frac_of_total"])

    df_summary = pd.concat([df_summary[~inter_mask], combo_rows], ignore_index=True)

    interaction_buckets = ["Combination (2-way)", "Combination (3-way)", "Combination (4-way)"]
    comp_mask = df_summary["effect"].isin(FACTOR_DISPLAY_ORDER + interaction_buckets)
    comp_sum = (
        df_summary[comp_mask]
        .groupby(["scale", "Q"])["frac_of_total"]
        .sum()
        .rename("comp_sum")
    )
    df_summary = df_summary.merge(comp_sum, on=["scale", "Q"], how="left")
    df_summary["comp_sum"] = df_summary["comp_sum"].fillna(0.0)
    df_summary["frac_norm"] = np.where(
        comp_mask & (df_summary["comp_sum"] > 0),
        df_summary["frac_of_total"] / df_summary["comp_sum"],
        0.0,
    )
    return df_summary.drop(columns=["comp_sum"])


def _load_method_summaries(
    uq_dir: str | Path,
    nonlinear_dir: Optional[str | Path] = None,
) -> List[Dict]:
    """Load and summarize Hierarchical, Random Forest, and GAM Spline UQ tables."""
    uq_path = Path(uq_dir)
    nl_path = Path(nonlinear_dir) if nonlinear_dir else uq_path

    method_specs: List[Dict] = []

    hier_file = uq_path / "hierarchical_uncertainty_all_scales.csv"
    df_hier = normalize_uq_q_column(load_csv_safe(hier_file))
    if not df_hier.empty:
        method_specs.append(
            {
                "name": "Hierarchical",
                "data": df_hier,
                "alpha": 0.90,
                "hatch": None,
                "is_nonlinear": False,
            }
        )

    cv_file = resolve_first_existing(nl_path, ["nonlinear_model_cv_summary.csv"])
    imp_file = resolve_first_existing(
        nl_path, ["nonlinear_importance_by_unit.csv", "nonlinear_tree_importance_by_unit.csv"]
    )
    inter_file = resolve_first_existing(
        nl_path, ["nonlinear_interactions_by_unit.csv", "nonlinear_shap_interactions_by_unit.csv"]
    )

    df_cv = normalize_uq_q_column(load_csv_safe(cv_file))
    df_imp = normalize_uq_q_column(load_csv_safe(imp_file))
    df_inter = normalize_uq_q_column(load_csv_safe(inter_file))

    if not df_cv.empty and not df_imp.empty:
        df_cv = df_cv.copy()
        df_cv["model"] = normalize_model_key(df_cv["model"])
        df_cv = df_cv.rename(columns={"cv_r2_mean_avg": "frac_of_total"})

        df_imp = df_imp.copy()
        df_imp["model"] = normalize_model_key(df_imp["model"])
        df_imp = df_imp[
            df_imp["model"].isin(NONLINEAR_METHOD_STYLES.keys())
            & df_imp["factor"].isin(FACTOR_DISPLAY_ORDER)
        ].copy()

        df_main = (
            df_imp.groupby(["scale", "Q", "model", "factor"], as_index=False)["importance"]
            .mean()
            .rename(columns={"factor": "effect", "importance": "frac_of_total"})
        )

        df_combo = pd.DataFrame(columns=["scale", "Q", "model", "effect", "frac_of_total"])
        if not df_inter.empty and "order" in df_inter.columns:
            df_inter = df_inter.copy()
            df_inter["model"] = normalize_model_key(df_inter["model"])
            df_inter = df_inter[df_inter["order"].isin([2, 3, 4])].copy()
            df_inter["effect"] = df_inter["order"].map(
                {2: "Combination (2-way)", 3: "Combination (3-way)", 4: "Combination (4-way)"}
            )
            # Sum individual interaction terms within each temporal unit first, then average across units
            if "temporal_unit" in df_inter.columns:
                df_combo_unit = (
                    df_inter.groupby(["scale", "temporal_unit", "Q", "model", "effect"], as_index=False)[
                        "interaction_importance"
                    ]
                    .sum()
                )
                df_combo = (
                    df_combo_unit.groupby(["scale", "Q", "model", "effect"], as_index=False)[
                        "interaction_importance"
                    ]
                    .mean()
                    .rename(columns={"interaction_importance": "frac_of_total"})
                )
            else:
                df_combo = (
                    df_inter.groupby(["scale", "Q", "model", "effect"], as_index=False)[
                        "interaction_importance"
                    ]
                    .sum()
                    .rename(columns={"interaction_importance": "frac_of_total"})
                )

        for model_key, (display_name, alpha, hatch) in NONLINEAR_METHOD_STYLES.items():
            cv_m = df_cv[df_cv["model"] == model_key][["scale", "Q", "frac_of_total"]].copy()
            main_m = df_main[df_main["model"] == model_key][["scale", "Q", "effect", "frac_of_total"]].copy()
            combo_m = (
                df_combo[df_combo["model"] == model_key][["scale", "Q", "effect", "frac_of_total"]].copy()
                if not df_combo.empty
                else pd.DataFrame(columns=["scale", "Q", "effect", "frac_of_total"])
            )
            non_empty = [f for f in (main_m, combo_m) if not f.empty]
            comp_m = (
                pd.concat(non_empty, ignore_index=True)
                if non_empty
                else pd.DataFrame(columns=["scale", "Q", "effect", "frac_of_total"])
            )
            if cv_m.empty and comp_m.empty:
                continue
            method_specs.append(
                {
                    "name": display_name,
                    "data": comp_m,
                    "cv_data": cv_m,
                    "alpha": alpha,
                    "hatch": hatch,
                    "is_nonlinear": True,
                }
            )

    if not method_specs:
        return []

    method_summaries = []
    for spec in method_specs:
        is_nl = spec["is_nonlinear"]
        summary = _prepare_summary(spec["data"], is_nonlinear=is_nl)
        if is_nl and "cv_data" in spec:
            explained = (
                spec["cv_data"]
                .groupby(["scale", "Q"], as_index=False)["frac_of_total"]
                .mean()
                .rename(columns={"frac_of_total": "explained_total"})
            )
        else:
            explained = (
                summary[summary["effect"] != "Residual"]
                .groupby(["scale", "Q"], as_index=False)["frac_of_total"]
                .sum()
                .rename(columns={"frac_of_total": "explained_total"})
            )
        method_summaries.append({**spec, "summary": summary, "explained_total": explained})

    return method_summaries


def plot_uq_summary(
    uq_dir: str | Path,
    output_file: str | Path,
    nonlinear_dir: Optional[str | Path] = None,
    dpi: int = 600,
) -> Optional[Path]:
    """Generate two-row UQ summary bar chart across all available scales and methods."""
    configure_theme()
    uq_path = Path(uq_dir)
    method_summaries = _load_method_summaries(uq_path, nonlinear_dir=nonlinear_dir)
    if not method_summaries:
        print(f"  Skipping UQ summary plot: no valid UQ CSV files found in {uq_path}.")
        return None

    q_vars = sorted(
        set().union(*[set(s["summary"]["Q"].dropna().astype(str).unique()) for s in method_summaries])
    )
    if not q_vars:
        return None

    present_scales = set().union(
        *[set(s["summary"]["scale"].dropna().astype(str).unique()) for s in method_summaries]
    )
    scale_order = [s for s in ALL_SCALES if s in present_scales]
    scale_order.extend(s for s in sorted(present_scales) if s not in scale_order)

    present_effects = set().union(*[set(s["summary"]["effect"].dropna().astype(str)) for s in method_summaries])
    main_effects = [e for e in FACTOR_DISPLAY_ORDER if e in present_effects]
    inter_effects = [
        e for e in ["Combination (2-way)", "Combination (3-way)", "Combination (4-way)"]
        if e in present_effects
    ]
    effects = main_effects + inter_effects
    effect_colors = build_effect_colors(effects)

    fig, axes = plt.subplots(2, len(q_vars), figsize=(8 * len(q_vars), 8.0), sharex="col")
    if len(q_vars) == 1:
        axes = np.array(axes).reshape(2, 1)

    num_methods = len(method_summaries)
    bar_width = 0.65 / max(num_methods, 1)
    x_pos = np.arange(len(scale_order))
    scale_labels = [s.replace("_", "\n") for s in scale_order]

    for idx, q_var in enumerate(q_vars):
        ax_top = axes[0, idx]
        ax_bot = axes[1, idx]

        explained_max = 1.0
        for m_idx, spec in enumerate(method_summaries):
            df_expl = spec["explained_total"][spec["explained_total"]["Q"] == q_var]
            offset = (m_idx - (num_methods - 1) / 2.0) * bar_width
            vals = []
            for scale in scale_order:
                row = df_expl[df_expl["scale"] == scale]
                vals.append(float(row["explained_total"].iloc[0]) if len(row) > 0 else 0.0)
            if vals:
                explained_max = max(explained_max, max(vals))
            ax_top.bar(
                x_pos + offset,
                vals,
                bar_width,
                color="lightgray",
                alpha=spec["alpha"],
                hatch=spec["hatch"],
                edgecolor="black",
                linewidth=0.5,
            )

        for m_idx, spec in enumerate(method_summaries):
            df_qm = spec["summary"][spec["summary"]["Q"] == q_var]
            bottom = np.zeros(len(scale_order))
            offset = (m_idx - (num_methods - 1) / 2.0) * bar_width
            for eff in effects:
                df_eff = df_qm[df_qm["effect"] == eff]
                vals = []
                for scale in scale_order:
                    row = df_eff[df_eff["scale"] == scale]
                    vals.append(float(row["frac_norm"].iloc[0]) if len(row) > 0 else 0.0)
                ax_bot.bar(
                    x_pos + offset,
                    vals,
                    bar_width,
                    bottom=bottom,
                    color=effect_colors[eff],
                    alpha=spec["alpha"],
                    hatch=spec["hatch"],
                    edgecolor="black",
                    linewidth=0.5,
                )
                bottom += np.asarray(vals, dtype=float)

        if len(q_vars) > 1 or q_var != "Q":
            ax_top.set_title(q_var, fontsize=12, fontweight="bold")
        ax_top.set_ylim(0, max(1.05, explained_max * 1.05))
        ax_top.set_yticks(np.arange(0, 1.1, 0.2))
        ax_top.tick_params(axis="x", labelbottom=False)
        ax_top.tick_params(axis="y", labelsize=10)
        ax_top.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.7)

        ax_bot.set_xlabel("Temporal Scale", fontsize=10)
        if idx == 0:
            ax_top.set_ylabel("Explained Variance / Grouped CV $R^2$", fontsize=10)
            ax_bot.set_ylabel("Normalized Explained Variance Composition", fontsize=10)
        ax_bot.set_xticks(x_pos)
        ax_bot.set_xticklabels(scale_labels, fontsize=10)
        ax_bot.set_ylim(0, 1.05)
        ax_bot.set_yticks(np.arange(0, 1.1, 0.2))
        ax_bot.tick_params(axis="y", labelsize=10)
        ax_bot.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.7)

    effect_handles = [
        mpatches.Patch(facecolor=effect_colors[e], edgecolor="black", label=effect_display_label(e))
        for e in effects
    ]
    method_handles = [
        mpatches.Patch(
            facecolor="gray",
            edgecolor="black",
            alpha=spec["alpha"],
            hatch=spec["hatch"],
            label=spec["name"],
        )
        for spec in method_summaries
    ]
    combined = (
        effect_handles
        + [mpatches.Patch(facecolor="none", edgecolor="none", label="--- Methods ---")]
        + method_handles
    )
    axes[1, -1].legend(
        handles=combined,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=10,
        framealpha=0.9,
    )

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved UQ summary plot -> {out_path}")
    return out_path


def plot_multi_area_uq_summary(
    area_uq_dirs: Dict[str, str | Path],
    output_file: str | Path,
    dpi: int = 600,
) -> Optional[Path]:
    """Generate a combined 2-row x N-column UQ summary comparison across watersheds.

    Each column corresponds to one watershed:
      - Top row: Explained Variance (Hierarchical) / Grouped CV R^2 (RF, GAM)
      - Bottom row: Normalized Explained Variance Composition across factors & interactions
    """
    configure_theme()

    loaded_areas: List[Dict] = []
    for area_label, uq_dir in area_uq_dirs.items():
        summaries = _load_method_summaries(uq_dir)
        if not summaries:
            print(f"  Skipping '{area_label}': no valid UQ CSV files found in {uq_dir}.")
            continue
        q_vars = sorted(
            set().union(*[set(s["summary"]["Q"].dropna().astype(str).unique()) for s in summaries])
        )
        if not q_vars:
            continue
        loaded_areas.append(
            {
                "label": area_label,
                "q_var": q_vars[0],
                "method_summaries": summaries,
            }
        )

    if not loaded_areas:
        return None

    present_scales = set().union(
        *[
            set(s["summary"]["scale"].dropna().astype(str).unique())
            for area in loaded_areas
            for s in area["method_summaries"]
        ]
    )
    scale_order = [s for s in ALL_SCALES if s in present_scales]
    scale_order.extend(s for s in sorted(present_scales) if s not in scale_order)

    present_effects = set().union(
        *[
            set(s["summary"]["effect"].dropna().astype(str))
            for area in loaded_areas
            for s in area["method_summaries"]
        ]
    )
    main_effects = [e for e in FACTOR_DISPLAY_ORDER if e in present_effects]
    inter_effects = [
        e for e in ["Combination (2-way)", "Combination (3-way)", "Combination (4-way)"]
        if e in present_effects
    ]
    effects = main_effects + inter_effects
    effect_colors = build_effect_colors(effects)

    n_cols = len(loaded_areas)
    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=(5.6 * n_cols, 7.6),
        sharex="col",
        sharey="row",
        squeeze=False,
    )

    x_pos = np.arange(len(scale_order))
    scale_labels = [s.replace("_", "\n") for s in scale_order]
    explained_max = 1.0

    for c_idx, area in enumerate(loaded_areas):
        ax_top = axes[0, c_idx]
        ax_bot = axes[1, c_idx]
        q_var = area["q_var"]
        method_summaries = area["method_summaries"]
        num_methods = len(method_summaries)
        bar_width = 0.68 / max(num_methods, 1)

        for m_idx, spec in enumerate(method_summaries):
            df_expl = spec["explained_total"][spec["explained_total"]["Q"] == q_var]
            offset = (m_idx - (num_methods - 1) / 2.0) * bar_width
            vals = []
            for scale in scale_order:
                row = df_expl[df_expl["scale"] == scale]
                vals.append(float(row["explained_total"].iloc[0]) if len(row) > 0 else 0.0)
            if vals:
                explained_max = max(explained_max, max(vals))
            ax_top.bar(
                x_pos + offset,
                vals,
                bar_width,
                color="lightgray",
                alpha=spec["alpha"],
                hatch=spec["hatch"],
                edgecolor="black",
                linewidth=0.5,
            )

        for m_idx, spec in enumerate(method_summaries):
            df_qm = spec["summary"][spec["summary"]["Q"] == q_var]
            bottom = np.zeros(len(scale_order))
            offset = (m_idx - (num_methods - 1) / 2.0) * bar_width
            for eff in effects:
                df_eff = df_qm[df_qm["effect"] == eff]
                vals = []
                for scale in scale_order:
                    row = df_eff[df_eff["scale"] == scale]
                    vals.append(float(row["frac_norm"].iloc[0]) if len(row) > 0 else 0.0)
                ax_bot.bar(
                    x_pos + offset,
                    vals,
                    bar_width,
                    bottom=bottom,
                    color=effect_colors[eff],
                    alpha=spec["alpha"],
                    hatch=spec["hatch"],
                    edgecolor="black",
                    linewidth=0.5,
                )
                bottom += np.asarray(vals, dtype=float)

        ax_top.set_title(area["label"], fontsize=16, fontweight="bold", pad=10)
        ax_top.set_yticks(np.arange(0, 1.1, 0.2))
        ax_top.tick_params(axis="x", labelbottom=False)
        ax_top.tick_params(axis="y", labelsize=12)
        ax_top.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.7)

        ax_bot.set_xticks(x_pos)
        ax_bot.set_xticklabels(scale_labels, fontsize=11.5)
        ax_bot.set_ylim(0, 1.05)
        ax_bot.set_yticks(np.arange(0, 1.1, 0.2))
        ax_bot.tick_params(axis="y", labelsize=12)
        ax_bot.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.7)

        if c_idx == 0:
            ax_top.set_ylabel("Explained Fraction", fontsize=14)
            ax_bot.set_ylabel("Normalized Decomposition", fontsize=14)

    for c_idx in range(n_cols):
        axes[0, c_idx].set_ylim(0, max(1.05, explained_max * 1.05))

    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    fig_w = fig.get_figwidth()
    fig_h = fig.get_figheight()
    x_center = 0.5 * (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1)
    bottom_y = min(
        inv.transform((0.0, ax.get_tightbbox(renderer).y0))[1]
        for ax in axes[1, :]
    )

    supxlabel = fig.supxlabel(
        "Temporal Scale",
        fontsize=14,
        x=x_center,
        y=bottom_y - 0.12 / fig_h,
        va="top",
    )
    fig.canvas.draw()
    label_bottom_y = inv.transform((0.0, supxlabel.get_window_extent(renderer).y0))[1]

    # Collect unique method styles in canonical display order across areas
    seen_methods: Dict[str, Dict] = {}
    for area in loaded_areas:
        for spec in area["method_summaries"]:
            seen_methods.setdefault(spec["name"], spec)

    effect_handles = [
        mpatches.Patch(facecolor=effect_colors[e], edgecolor="black", label=effect_display_label(e))
        for e in effects
    ]
    method_handles = [
        mpatches.Patch(
            facecolor="gray",
            edgecolor="black",
            alpha=spec["alpha"],
            hatch=spec["hatch"],
            label=name,
        )
        for name, spec in seen_methods.items()
    ]

    legend_top_y = label_bottom_y - 0.16 / fig_h
    leg_factors = fig.legend(
        handles=effect_handles,
        loc="upper left",
        bbox_to_anchor=(0.0, legend_top_y),
        ncol=len(effect_handles),
        fontsize=12,
        frameon=True,
        title="Uncertainty Source",
        title_fontsize=12.5,
        columnspacing=1.0,
        handletextpad=0.5,
    )
    leg_methods = fig.legend(
        handles=method_handles,
        loc="upper left",
        bbox_to_anchor=(0.5, legend_top_y),
        ncol=len(method_handles),
        fontsize=12,
        frameon=True,
        title="Uncertainty Quantification Method",
        title_fontsize=12.5,
        columnspacing=1.1,
        handletextpad=0.5,
    )

    # Measure both legend boxes and center them side-by-side on a single row
    fig.canvas.draw()
    bb_f = inv.transform(leg_factors.get_window_extent(renderer))
    bb_m = inv.transform(leg_methods.get_window_extent(renderer))
    w_f = bb_f[1, 0] - bb_f[0, 0]
    w_m = bb_m[1, 0] - bb_m[0, 0]
    gap = 0.25 / fig_w
    start_x = x_center - 0.5 * (w_f + gap + w_m)
    leg_factors.set_bbox_to_anchor((start_x, legend_top_y), transform=fig.transFigure)
    leg_methods.set_bbox_to_anchor((start_x + w_f + gap, legend_top_y), transform=fig.transFigure)

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved multi-area UQ summary plot -> {out_path}")
    return out_path
