"""Optional geospatial study-area watershed and river network overview map."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import warnings

import matplotlib.pyplot as plt


def plot_study_area_map(
    study_area_dir: str | Path,
    output_file: str | Path,
    dpi: int = 300,
) -> Optional[Path]:
    """Create a watershed overview + individual river-network map from GeoJSON files.

    Requires optional ``geopandas`` (and optionally ``contextily`` for OSM basemap tiles).
    """
    try:
        import geopandas as gpd
    except ImportError:
        print("  Skipping study-area map: 'geopandas' is not installed (install with `pip install .[geo]`).")
        return None

    try:
        import contextily as ctx
    except ImportError:
        ctx = None

    sa_dir = Path(study_area_dir)
    if not sa_dir.exists():
        print(f"  Skipping study-area map: directory not found ({sa_dir}).")
        return None

    watershed_files = sorted(
        p for p in sa_dir.glob("*.json") if not p.stem.endswith("_river")
    )
    if not watershed_files:
        print(f"  Skipping study-area map: no watershed *.json files in {sa_dir}.")
        return None

    def _prettify(stem: str) -> str:
        return stem.replace("_", " ").replace("-", " ").title()

    watersheds = []
    for path in watershed_files:
        gdf = gpd.read_file(path)
        if gdf.empty:
            continue
        if gdf.crs is None:
            gdf = gdf.set_crs(epsg=4326)
        gdf = gdf.to_crs(epsg=4326)
        dissolved = gdf[["geometry"]].dissolve().reset_index(drop=True)
        dissolved["watershed"] = _prettify(path.stem)
        watersheds.append((path, dissolved))

    if not watersheds:
        return None

    watersheds_3857 = [w.to_crs(epsg=3857) for _, w in watersheds]
    areas_km2 = [w.to_crs(epsg=6933).geometry.area.sum() / 1_000_000 for _, w in watersheds]
    all_3857 = gpd.GeoDataFrame(
        gpd.pd.concat(watersheds_3857, ignore_index=True), geometry="geometry", crs="EPSG:3857"
    )

    rivers_3857 = {}
    for ws_path, w in watersheds:
        river_path = ws_path.with_name(f"{ws_path.stem}_river.json")
        if river_path.exists():
            rgdf = gpd.read_file(river_path)
            if not rgdf.empty:
                if rgdf.crs is None:
                    rgdf = rgdf.set_crs(epsg=4326)
                rivers_3857[w["watershed"].iloc[0]] = rgdf.to_crs(epsg=3857)

    palette = ["#74c476", "#e08f8f", "#9ecae1", "#fdae6b", "#bcbddc"]
    n_ws = len(watersheds_3857)
    fig = plt.figure(figsize=(max(10, 4.5 * n_ws), 9))
    gs = fig.add_gridspec(2, n_ws, height_ratios=[1.05, 1.0], hspace=0.14, wspace=0.05)
    ax_all = fig.add_subplot(gs[0, :])

    for idx, gdf_ws in enumerate(watersheds_3857):
        gdf_ws.plot(
            ax=ax_all,
            facecolor=palette[idx % len(palette)],
            edgecolor="black",
            linewidth=1.0,
            alpha=0.5,
            zorder=3,
        )

    minx, miny, maxx, maxy = all_3857.total_bounds
    pad_x = max((maxx - minx) * 0.05, 15_000)
    pad_y = max((maxy - miny) * 0.05, 50_000)
    ax_all.set_xlim(minx - pad_x, maxx + pad_x)
    ax_all.set_ylim(miny - pad_y, maxy + pad_y)

    if ctx is not None:
        try:
            ctx.add_basemap(ax_all, source=ctx.providers.OpenStreetMap.Mapnik, attribution_size=7)
        except Exception as exc:
            warnings.warn(f"Could not load OSM basemap tiles: {exc}")

    ax_all.set_title("Study Area Watersheds", fontsize=16, fontweight="bold")
    ax_all.set_axis_off()

    for idx, (gdf_ws, area) in enumerate(zip(watersheds_3857, areas_km2)):
        ax = fig.add_subplot(gs[1, idx])
        name = gdf_ws["watershed"].iloc[0]
        gdf_ws.plot(
            ax=ax,
            facecolor=palette[idx % len(palette)],
            edgecolor="black",
            linewidth=1.0,
            alpha=0.5,
            zorder=3,
        )
        if name in rivers_3857:
            try:
                clipped = gpd.clip(rivers_3857[name], gdf_ws)
            except Exception:
                clipped = rivers_3857[name]
            if not clipped.empty:
                clipped.plot(ax=ax, color="#1d4ed8", linewidth=1.0, alpha=0.95, zorder=4)

        bminx, bminy, bmaxx, bmaxy = gdf_ws.total_bounds
        px = max((bmaxx - bminx) * 0.05, 1500)
        py = max((bmaxy - bminy) * 0.05, 1500)
        ax.set_xlim(bminx - px, bmaxx + px)
        ax.set_ylim(bminy - py, bmaxy + py)
        if ctx is not None:
            try:
                ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, attribution_size=7)
            except Exception:
                pass
        ax.set_title(f"{name}\nDrainage Area: {area:,.1f} km²", fontsize=12)
        ax.set_axis_off()

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved study-area map -> {out_path}")
    return out_path
