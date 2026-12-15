"""Build SWAT-style pcp1.pcp and tmp1.tmp files from NASA/GDDP-CMIP6 via Earth Engine.

- Precipitation (``pr``) -> ``pcp1.pcp`` fixed-width format (kg m-2 s-1 -> mm/day via * 86400)
- Temperature (``tasmax``, ``tasmin``) -> ``tmp1.tmp`` fixed-width format (K -> degC via - 273.15)
- Historical (default 1981-2014) + scenario (default 2015-2100) combined in one file per model-scenario pair
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd


DEFAULT_CMIP6_MODELS: List[str] = [
    "ACCESS-CM2",
    "ACCESS-ESM1-5",
    "BCC-CSM2-MR",
    "CMCC-CM2-SR5",
    "CMCC-ESM2",
    "CNRM-CM6-1",
    "CNRM-ESM2-1",
    "CanESM5",
    "EC-Earth3",
    "EC-Earth3-Veg-LR",
    "FGOALS-g3",
    "GFDL-ESM4",
    "GISS-E2-1-G",
    "HadGEM3-GC31-LL",
    "HadGEM3-GC31-MM",
    "INM-CM4-8",
    "INM-CM5-0",
    "IPSL-CM6A-LR",
    "KACE-1-0-G",
    "KIOST-ESM",
    "MIROC-ES2L",
    "MIROC6",
    "MPI-ESM1-2-HR",
    "MPI-ESM1-2-LR",
    "MRI-ESM2-0",
    "NESM3",
    "NorESM2-LM",
    "NorESM2-MM",
    "TaiESM1",
    "UKESM1-0-LL",
]

DEFAULT_CMIP6_SCENARIOS: List[str] = ["ssp245", "ssp585"]

DEFAULT_HIST_START = 1981
DEFAULT_HIST_END = 2014
DEFAULT_FUT_START = 2015
DEFAULT_FUT_END = 2100
DEFAULT_SCALE_M = 25000
DEFAULT_CPU_UTILIZATION = 0.8


@dataclass
class CMIP6DownloadConfig:
    """Configuration for NASA/GDDP-CMIP6 SWAT weather file downloads."""

    template_pcp: Path = Path("pcp1.pcp")
    template_tmp: Path = Path("tmp1.tmp")
    output_dir: Path = Path("GDDP_CMIP6_PCP_TMP")
    models: List[str] = field(default_factory=lambda: list(DEFAULT_CMIP6_MODELS))
    scenarios: List[str] = field(default_factory=lambda: list(DEFAULT_CMIP6_SCENARIOS))
    hist_start: int = DEFAULT_HIST_START
    hist_end: int = DEFAULT_HIST_END
    fut_start: int = DEFAULT_FUT_START
    fut_end: int = DEFAULT_FUT_END
    scale_m: int = DEFAULT_SCALE_M
    cpu_utilization: float = DEFAULT_CPU_UTILIZATION
    max_workers: Optional[int] = None
    ee_project: Optional[str] = None
    skip_existing: bool = False


def _import_ee() -> Any:
    """Lazily import Google Earth Engine Python API."""
    try:
        import ee  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Google Earth Engine API ('earthengine-api') is required for CMIP6 downloads. "
            "Install with: pip install earthengine-api  (or pip install -e '.[climate]')"
        ) from exc
    return ee


def _ee_initialize(ee_mod: Any, project: Optional[str] = None) -> None:
    if project:
        ee_mod.Initialize(project=project)
    else:
        ee_mod.Initialize()


def authenticate_ee(project: Optional[str] = None) -> Any:
    """Authenticate and initialize Google Earth Engine, returning the ``ee`` module."""
    ee = _import_ee()
    try:
        _ee_initialize(ee, project=project)
        print("Earth Engine already authenticated.")
    except Exception:
        print("Authenticating with Earth Engine...")
        ee.Authenticate()
        _ee_initialize(ee, project=project)
        print("Earth Engine authenticated successfully.")
    return ee


def load_metadata_from_pcp(template_path: Path) -> pd.DataFrame:
    """Build site metadata DataFrame from ``pcp1.pcp`` header lines (Lati/Long/Elev)."""
    with template_path.open("r", encoding="ascii", errors="ignore") as handle:
        _header = handle.readline()
        lati_line = handle.readline().strip()
        long_line = handle.readline().strip()
        elev_line = handle.readline().strip()

    def parse_values(line: str, label: str) -> List[float]:
        parts = line.split()
        if not parts or not parts[0].lower().startswith(label.lower()):
            raise ValueError(f"Expected '{label}' line in {template_path.name}, got: {line!r}")
        values = [float(v) for v in parts[1:]]
        if not values:
            raise ValueError(f"No values found in '{label}' line of {template_path.name}")
        return values

    latitudes = parse_values(lati_line, "Lati")
    longitudes = parse_values(long_line, "Long")
    elevations = parse_values(elev_line, "Elev")

    n_sites = len(latitudes)
    if len(longitudes) != n_sites or len(elevations) != n_sites:
        raise ValueError(
            "Mismatch in station count parsed from pcp1.pcp header: "
            f"Lati={len(latitudes)}, Long={len(longitudes)}, Elev={len(elevations)}"
        )

    return pd.DataFrame(
        {
            "site": list(range(1, n_sites + 1)),
            "latitude": latitudes,
            "longitude": longitudes,
            "elevation": elevations,
        }
    )


def read_header(template_path: Path, output_name: str) -> List[str]:
    """Read first four lines from a SWAT template file and update the filename in line 1."""
    with template_path.open("r", encoding="ascii", errors="ignore") as handle:
        header_line = handle.readline().rstrip("\r\n")
        lati_line = handle.readline().rstrip("\r\n")
        long_line = handle.readline().rstrip("\r\n")
        elev_line = handle.readline().rstrip("\r\n")

    if "pcp1.pcp" in header_line:
        header_line = header_line.replace("pcp1.pcp", output_name)
    if "tmp1.tmp" in header_line:
        header_line = header_line.replace("tmp1.tmp", output_name)

    return [header_line, lati_line, long_line, elev_line]


def iter_year_dates(year: int) -> List[datetime]:
    """Return all calendar dates for ``year``."""
    dates: List[datetime] = []
    current = datetime(year, 1, 1)
    end = datetime(year, 12, 31)
    while current <= end:
        dates.append(current)
        current += timedelta(days=1)
    return dates


def build_points_fc(metadata_df: pd.DataFrame, ee_mod: Optional[Any] = None) -> Any:
    """Build an Earth Engine ``FeatureCollection`` from site metadata."""
    ee = ee_mod or _import_ee()
    features = []
    for _, row in metadata_df.iterrows():
        features.append(
            ee.Feature(
                ee.Geometry.Point([float(row["longitude"]), float(row["latitude"])]),
                {"site": int(row["site"])},
            )
        )
    return ee.FeatureCollection(features)


def sample_year(
    collection: Any,
    points_fc: Any,
    year: int,
    bands: List[str],
    scale_m: int = DEFAULT_SCALE_M,
    ee_mod: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Sample a single year for ``bands`` at all station points in ``points_fc``."""
    ee = ee_mod or _import_ee()
    start = ee.Date(f"{year}-01-01")
    end = ee.Date(f"{year + 1}-01-01")
    year_col = collection.filterDate(start, end).select(bands)

    def sample_image(img: Any) -> Any:
        date_str = ee.Date(img.get("system:time_start")).format("YYYY-MM-dd")
        samples = img.sampleRegions(
            collection=points_fc,
            properties=["site"],
            scale=scale_m,
            geometries=False,
        )
        return samples.map(lambda f: f.set("date", date_str))

    samples_fc = year_col.map(sample_image).flatten()
    return samples_fc.getInfo()["features"]


def build_year_maps(
    features: List[Dict[str, Any]],
    bands: Sequence[str],
) -> Dict[str, Dict[int, Dict[str, float]]]:
    """Build ``date -> site_id -> band -> value`` mapping from EE feature dictionaries."""
    data: Dict[str, Dict[int, Dict[str, float]]] = {}
    for feature in features:
        props = feature.get("properties", {})
        date = props.get("date")
        site = props.get("site")
        if date is None or site is None:
            continue

        try:
            site_id = int(float(site))
        except (TypeError, ValueError):
            continue

        date_entry = data.setdefault(str(date), {})
        site_entry = date_entry.setdefault(site_id, {})

        for band in bands:
            value = props.get(band)
            if value is None:
                continue
            site_entry[band] = float(value)

    return data


def format_pcp_value(value: float) -> str:
    """Format precipitation as fixed-width 5 chars with 1 decimal (e.g., ``016.3``)."""
    return f"{value:05.1f}"


def format_tmax(value: float) -> str:
    """Format maximum temperature as fixed-width 5 chars (e.g., ``017.2``)."""
    return f"{value:05.1f}"


def format_tmin(value: float) -> str:
    """Format minimum temperature as 5 chars total: positive (``002.5``) or negative (``-02.5``)."""
    return f"{value:05.1f}"


def write_pcp_file(
    output_path: Path,
    template_path: Path,
    site_ids: Sequence[int],
    collections: Dict[int, Any],
    points_fc: Any,
    start_year: int = DEFAULT_HIST_START,
    end_year: int = DEFAULT_FUT_END,
    scale_m: int = DEFAULT_SCALE_M,
    ee_mod: Optional[Any] = None,
) -> None:
    """Write a SWAT ``.pcp`` file for a model-scenario pair."""
    header_lines = read_header(template_path, output_path.name)

    with output_path.open("w", encoding="ascii", newline="\n") as handle:
        for line in header_lines:
            handle.write(line + "\n")

        for year in range(start_year, end_year + 1):
            print(f"    Precip year {year}...")
            features = sample_year(
                collections[year],
                points_fc,
                year,
                ["pr"],
                scale_m=scale_m,
                ee_mod=ee_mod,
            )
            year_map = build_year_maps(features, ["pr"])

            for dt in iter_year_dates(year):
                date_str = dt.strftime("%Y-%m-%d")
                doy = dt.timetuple().tm_yday
                line = f"{dt.year}{doy:03d}"
                for site_id in site_ids:
                    pr = 0.0
                    if date_str in year_map and site_id in year_map[date_str]:
                        pr_raw = year_map[date_str][site_id].get("pr")
                        if pr_raw is not None:
                            pr = pr_raw * 86400.0  # kg m-2 s-1 -> mm/day
                    line += format_pcp_value(pr)
                handle.write(line + "\n")


def write_tmp_file(
    output_path: Path,
    template_path: Path,
    site_ids: Sequence[int],
    collections: Dict[int, Any],
    points_fc: Any,
    start_year: int = DEFAULT_HIST_START,
    end_year: int = DEFAULT_FUT_END,
    scale_m: int = DEFAULT_SCALE_M,
    ee_mod: Optional[Any] = None,
) -> None:
    """Write a SWAT ``.tmp`` file for a model-scenario pair."""
    header_lines = read_header(template_path, output_path.name)

    with output_path.open("w", encoding="ascii", newline="\n") as handle:
        for line in header_lines:
            handle.write(line + "\n")

        for year in range(start_year, end_year + 1):
            print(f"    Temp year {year}...")
            features = sample_year(
                collections[year],
                points_fc,
                year,
                ["tasmax", "tasmin"],
                scale_m=scale_m,
                ee_mod=ee_mod,
            )
            year_map = build_year_maps(features, ["tasmax", "tasmin"])

            for dt in iter_year_dates(year):
                date_str = dt.strftime("%Y-%m-%d")
                doy = dt.timetuple().tm_yday
                line = f"{dt.year}{doy:03d}"
                for site_id in site_ids:
                    tmax = 0.0
                    tmin = 0.0
                    if date_str in year_map and site_id in year_map[date_str]:
                        data = year_map[date_str][site_id]
                        if data.get("tasmax") is not None:
                            tmax = data["tasmax"] - 273.15
                        if data.get("tasmin") is not None:
                            tmin = data["tasmin"] - 273.15
                    line += format_tmax(tmax)
                    line += format_tmin(tmin)
                handle.write(line + "\n")


def process_model_scenario(
    model: str,
    scenario: str,
    template_pcp: Path,
    template_tmp: Path,
    output_dir: Path,
    site_ids: Sequence[int],
    points_fc: Any,
    hist_start: int = DEFAULT_HIST_START,
    hist_end: int = DEFAULT_HIST_END,
    fut_end: int = DEFAULT_FUT_END,
    scale_m: int = DEFAULT_SCALE_M,
    ee_project: Optional[str] = None,
    skip_existing: bool = False,
    ee_mod: Optional[Any] = None,
) -> Tuple[str, str, bool, Optional[str]]:
    """Build both ``.pcp`` and ``.tmp`` outputs for one model-scenario pair."""
    try:
        ee = ee_mod or _import_ee()
        # Ensure each worker thread has an EE client initialized.
        _ee_initialize(ee, project=ee_project)

        pcp_name = f"{model}_{scenario}_pcp1.pcp"
        tmp_name = f"{model}_{scenario}_tmp1.tmp"
        pcp_path = output_dir / pcp_name
        tmp_path = output_dir / tmp_name

        if skip_existing and pcp_path.exists() and tmp_path.exists():
            print(f"Skipping existing {model} {scenario} ({pcp_name}, {tmp_name}).")
            return model, scenario, True, None

        print(f"Processing model={model}, scenario={scenario}...")

        base_collection = ee.ImageCollection("NASA/GDDP-CMIP6")

        hist_col = base_collection.filter(ee.Filter.eq("model", model)).filter(
            ee.Filter.eq("scenario", "historical")
        )
        fut_col = base_collection.filter(ee.Filter.eq("model", model)).filter(
            ee.Filter.eq("scenario", scenario)
        )

        year_collections: Dict[int, Any] = {
            year: (hist_col if year <= hist_end else fut_col)
            for year in range(hist_start, fut_end + 1)
        }

        if not (skip_existing and pcp_path.exists()):
            print(f"  Writing {pcp_name}...")
            write_pcp_file(
                output_path=pcp_path,
                template_path=template_pcp,
                site_ids=site_ids,
                collections=year_collections,
                points_fc=points_fc,
                start_year=hist_start,
                end_year=fut_end,
                scale_m=scale_m,
                ee_mod=ee,
            )

        if not (skip_existing and tmp_path.exists()):
            print(f"  Writing {tmp_name}...")
            write_tmp_file(
                output_path=tmp_path,
                template_path=template_tmp,
                site_ids=site_ids,
                collections=year_collections,
                points_fc=points_fc,
                start_year=hist_start,
                end_year=fut_end,
                scale_m=scale_m,
                ee_mod=ee,
            )

        print(f"  Completed {model} {scenario}\n")
        return model, scenario, True, None

    except Exception as exc:
        msg = str(exc)
        print(f"  Error processing {model} {scenario}: {msg}\n")
        return model, scenario, False, msg


def download_cmip6_swat(
    config: Optional[CMIP6DownloadConfig] = None,
    ee_mod: Optional[Any] = None,
) -> Dict[str, Any]:
    """Download NASA/GDDP-CMIP6 daily precip and temp into SWAT ``.pcp``/``.tmp`` files."""
    cfg = config or CMIP6DownloadConfig()
    template_pcp = Path(cfg.template_pcp)
    template_tmp = Path(cfg.template_tmp)
    output_dir = Path(cfg.output_dir)

    if not template_pcp.exists():
        raise FileNotFoundError(f"Template precipitation file not found: {template_pcp}")
    if not template_tmp.exists():
        raise FileNotFoundError(f"Template temperature file not found: {template_tmp}")

    output_dir.mkdir(parents=True, exist_ok=True)

    ee = ee_mod or authenticate_ee(project=cfg.ee_project)
    metadata_df = load_metadata_from_pcp(template_pcp)
    site_ids = [int(site) for site in metadata_df["site"].values]
    points_fc = build_points_fc(metadata_df, ee_mod=ee)

    failed_models: set[str] = set()
    failed_jobs: List[Tuple[str, str, str]] = []
    completed_jobs: List[Tuple[str, str]] = []

    cpu_count = os.cpu_count() or 1
    if cfg.max_workers is not None:
        max_workers = max(1, int(cfg.max_workers))
    else:
        max_workers = max(1, int(cpu_count * cfg.cpu_utilization))
    print(f"Running with up to {max_workers} workers (CPU cores: {cpu_count}).")

    jobs = [(model, scenario) for model in cfg.models for scenario in cfg.scenarios]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                process_model_scenario,
                model=model,
                scenario=scenario,
                template_pcp=template_pcp,
                template_tmp=template_tmp,
                output_dir=output_dir,
                site_ids=site_ids,
                points_fc=points_fc,
                hist_start=cfg.hist_start,
                hist_end=cfg.hist_end,
                fut_end=cfg.fut_end,
                scale_m=cfg.scale_m,
                ee_project=cfg.ee_project,
                skip_existing=cfg.skip_existing,
                ee_mod=ee,
            )
            for model, scenario in jobs
        ]

        for future in as_completed(futures):
            model, scenario, ok, error = future.result()
            if ok:
                completed_jobs.append((model, scenario))
            else:
                failed_models.add(model)
                failed_jobs.append((model, scenario, error or "Unknown error"))

    print("\n" + "=" * 80)
    if failed_models:
        print(f"Failed models ({len(failed_models)}): {', '.join(sorted(failed_models))}")
    if failed_jobs:
        print(f"Failed model-scenario jobs: {len(failed_jobs)}")
    succeeded_models = len(cfg.models) - len(failed_models)
    print(f"Successfully processed models: {succeeded_models}/{len(cfg.models)}")

    return {
        "output_dir": output_dir,
        "completed_jobs": completed_jobs,
        "failed_models": sorted(failed_models),
        "failed_jobs": failed_jobs,
        "succeeded_models": succeeded_models,
        "total_models": len(cfg.models),
    }


def add_download_arguments(parser: argparse.ArgumentParser) -> None:
    """Register NASA/GDDP-CMIP6 download arguments on an argparse parser."""
    parser.add_argument(
        "--template-pcp",
        default="pcp1.pcp",
        help="Path to template SWAT pcp1.pcp file providing station coordinates and header (default: pcp1.pcp).",
    )
    parser.add_argument(
        "--template-tmp",
        default="tmp1.tmp",
        help="Path to template SWAT tmp1.tmp file providing header metadata (default: tmp1.tmp).",
    )
    parser.add_argument(
        "--output-dir",
        default="GDDP_CMIP6_PCP_TMP",
        help="Directory to write downloaded model-scenario .pcp and .tmp files (default: GDDP_CMIP6_PCP_TMP).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_CMIP6_MODELS),
        help="CMIP6 GCM names to download (default: all 30 NASA/GDDP-CMIP6 models).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(DEFAULT_CMIP6_SCENARIOS),
        help="Future SSP scenarios to combine with historical runs (default: ssp245 ssp585).",
    )
    parser.add_argument(
        "--hist-start",
        type=int,
        default=DEFAULT_HIST_START,
        help=f"Historical start year (default: {DEFAULT_HIST_START}).",
    )
    parser.add_argument(
        "--hist-end",
        type=int,
        default=DEFAULT_HIST_END,
        help=f"Historical end year (default: {DEFAULT_HIST_END}).",
    )
    parser.add_argument(
        "--fut-start",
        type=int,
        default=DEFAULT_FUT_START,
        help=f"Future scenario start year (default: {DEFAULT_FUT_START}).",
    )
    parser.add_argument(
        "--fut-end",
        type=int,
        default=DEFAULT_FUT_END,
        help=f"Future scenario end year (default: {DEFAULT_FUT_END}).",
    )
    parser.add_argument(
        "--scale-m",
        type=int,
        default=DEFAULT_SCALE_M,
        help=f"Earth Engine sampling scale in meters (default: {DEFAULT_SCALE_M}).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Maximum concurrent download threads (default: 80%% of CPU cores).",
    )
    parser.add_argument(
        "--ee-project",
        default=None,
        help="Optional Google Cloud / Earth Engine project ID passed to ee.Initialize(project=...).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip model-scenario output files that already exist on disk.",
    )


def build_download_config_from_args(args: argparse.Namespace) -> CMIP6DownloadConfig:
    """Create a ``CMIP6DownloadConfig`` from parsed CLI arguments."""
    return CMIP6DownloadConfig(
        template_pcp=Path(args.template_pcp),
        template_tmp=Path(args.template_tmp),
        output_dir=Path(args.output_dir),
        models=list(args.models),
        scenarios=list(args.scenarios),
        hist_start=args.hist_start,
        hist_end=args.hist_end,
        fut_start=args.fut_start,
        fut_end=args.fut_end,
        scale_m=args.scale_m,
        max_workers=args.max_workers,
        ee_project=args.ee_project,
        skip_existing=args.skip_existing,
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download NASA/GDDP-CMIP6 daily precip and temp into SWAT .pcp and .tmp files."
    )
    add_download_arguments(parser)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    download_cmip6_swat(build_download_config_from_args(args))


if __name__ == "__main__":
    main()
