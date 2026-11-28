"""Groundwater-data registration, validation, and clearance preparation.

The TPDC/figshare product is a continuous groundwater-level dataset, not a
binary "safe/unsafe" map. It can only become a clearance layer after matching
water-level elevation, DEM vertical datum, pit-bottom elevation, uncertainty,
and a project engineering clearance threshold. This module therefore never
converts missing inputs into a cleared site.
"""
from __future__ import annotations
from pathlib import Path
from typing import Mapping
import json
import re
import numpy as np
import pandas as pd

DATASET = {
    "title": "Underground well water level observation grid dataset from 2005 to 2022",
    "doi": "10.6084/m9.figshare.27160197.v1",
    "source_doi": "10.11888/Terre.tpdc.301342",
    "landing": "https://api.figshare.com/v2/articles/27160197",
    "download": "https://ndownloader.figshare.com/files/49586979",
    "archive_name": "GWs_cn_1km.zip",
    "archive_size_bytes": 9147684284,
    "archive_md5": "315199e497fec3346483854a04246c24",
    "period": "2005-01 to 2022-12",
    "resolution": "1 km monthly",
    "source_description": "China Geological Environment Monitoring Groundwater Level Yearbook; cleaned and IDW-interpolated by dataset authors",
}


def resolve(root: str | Path, value: object) -> Path | None:
    if value in (None, "", False):
        return None
    p = Path(str(value))
    return p if p.is_absolute() else Path(root) / p


def inspect_local_dataset(root: str | Path, cfg: Mapping) -> dict[str, object]:
    spec = cfg.get("groundwater_integration", {})
    raw_dir = resolve(root, spec.get("monthly_raster_dir"))
    archive = resolve(root, spec.get("archive_path"))
    clearance = resolve(root, spec.get("clearance_raster"))
    dem = resolve(root, spec.get("dem_raster"))
    pit_bottom = resolve(root, spec.get("pit_bottom_table"))
    monthly = sorted(raw_dir.rglob("*.tif")) if raw_dir and raw_dir.exists() else []
    annual_dir = resolve(root, spec.get("annual_raster_dir"))
    annual = sorted(annual_dir.glob("GWs*.tif")) if annual_dir and annual_dir.exists() else []
    dem_present = bool(dem and (dem.exists() or str(dem).lower().endswith(".zip")))
    return {
        "dataset_title": DATASET["title"], "dataset_source_doi": DATASET["source_doi"],
        "figshare_doi": DATASET["doi"], "archive_path": str(archive) if archive else "",
        "archive_present": bool(archive and archive.exists()),
        "monthly_raster_dir": str(raw_dir) if raw_dir else "", "monthly_raster_count": len(monthly),
        "annual_raster_dir": str(annual_dir) if annual_dir else "", "annual_raster_count": len(annual),
        "clearance_raster": str(clearance) if clearance else "", "clearance_raster_present": bool(clearance and clearance.exists()),
        "dem_raster": str(dem) if dem else "", "dem_present": dem_present,
        "pit_bottom_table": str(pit_bottom) if pit_bottom else "", "pit_bottom_present": bool(pit_bottom and pit_bottom.exists()),
        "level_data_available": bool(monthly or annual),
        "clearance_status": (
            "verified_binary_clearance_layer_available" if clearance and clearance.exists() else
            "derived_clearance_from_annual_groundwater_and_dem" if annual and dem_present and spec.get("pit_depth_m") is not None else
            "level_data_available_but_clearance_not_derived" if (monthly or annual) else
            "groundwater_level_data_not_downloaded"
        ),
        "missing_requirements": "; ".join(x for x, ok in [
            ("monthly or annual groundwater rasters", bool(monthly or annual)),
            ("common-datum DEM", dem_present),
            ("pit-bottom elevation/depth for each pit", bool(pit_bottom and pit_bottom.exists()) or spec.get("pit_depth_m") is not None),
            ("project engineering vertical-clearance threshold", bool(spec.get("minimum_vertical_clearance_m") is not None)),
            ("conservative groundwater uncertainty buffer", bool(spec.get("uncertainty_buffer_m") is not None)),
            ("uncertainty/quality mask", bool(spec.get("uncertainty_policy"))),
        ] if not ok),
        "authoritative_source": DATASET["landing"],
    }


def write_audit(root: str | Path, cfg: Mapping, audit_dir: str | Path) -> dict[str, object]:
    status = inspect_local_dataset(root, cfg)
    out = Path(audit_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "groundwater_dataset_manifest.json").write_text(json.dumps({**DATASET, "local_status": status}, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([status]).to_csv(out / "groundwater_integration_status.csv", index=False, encoding="utf-8-sig")
    return status


def sample_monthly_levels(raster_dir: str | Path, lon: np.ndarray, lat: np.ndarray) -> pd.DataFrame:
    """Sample all locally extracted monthly rasters; does not infer clearance."""
    import rasterio
    from rasterio.warp import transform
    rows = []
    files = sorted(Path(raster_dir).rglob("GWs_*.tif"))
    for path in files:
        match = re.search(r"GWs_(\d{4}-\d{2})\.tif$", path.name)
        with rasterio.open(path) as src:
            xs, ys = transform("EPSG:4326", src.crs, lon.tolist(), lat.tolist())
            values = np.asarray([v[0] for v in src.sample(zip(xs, ys))], dtype=float)
            if src.nodata is not None: values[values == src.nodata] = np.nan
        for i, value in enumerate(values):
            rows.append({"pit_index": i, "month": match.group(1) if match else path.stem, "groundwater_level_raw": value, "source_raster": str(path)})
    return pd.DataFrame(rows)



def _open_dem(root: str | Path, dem_path: str | Path, member: str | None = None):
    """Open a standalone DEM or a GeoTIFF inside a ZIP using GDAL VSI."""
    import rasterio
    path = Path(dem_path)
    if path.suffix.lower() == ".zip":
        m = member or "dem_1km_clip/dem_1km_clip.tif"
        return rasterio.open(f"/vsizip/{path.as_posix()}/{m}")
    return rasterio.open(path)


def sample_annual_groundwater_clearance(
    root: str | Path, cfg: Mapping, lon: np.ndarray, lat: np.ndarray,
    area_m2: np.ndarray, boundary_points: int = 8,
) -> dict[str, np.ndarray | bool | str]:
    """Sample conservative groundwater clearance at pit centre/perimeter points.

    Annual rasters are interpreted as groundwater-level elevations.  The
    conservative groundwater surface is the maximum annual mean (2005-2022)
    at each sample.  Pit bottom = DEM surface - configured burial depth.  A
    clearance is accepted only when bottom - (GW + uncertainty buffer) >= the
    minimum separation.  Missing raster values are unknown, never cleared.

    The source rasters cover only part of the national envelope.  The function
    therefore treats out-of-extent and nodata samples as ``unknown`` and uses
    warning-free finite reductions when an individual pit has no valid annual
    groundwater value.
    """
    import math
    import rasterio
    from rasterio.warp import transform

    root = Path(root)
    spec = cfg.get("groundwater_integration", {})
    annual_dir = resolve(root, spec.get("annual_raster_dir"))
    dem_path = resolve(root, spec.get("dem_raster"))
    member = spec.get("dem_archive_member")
    n = len(lon)

    def empty(source: str) -> dict[str, np.ndarray | bool | str]:
        return {
            "available": False,
            "risk": np.zeros(n, dtype=bool),
            "unknown": np.ones(n, dtype=bool),
            "clearance_m": np.full(n, np.nan),
            "surface_elevation_m": np.full(n, np.nan),
            "groundwater_elevation_m": np.full(n, np.nan),
            "pit_bottom_elevation_m": np.full(n, np.nan),
            "source": source,
        }

    if annual_dir is None or not annual_dir.exists() or dem_path is None or not dem_path.exists():
        return empty("missing annual groundwater or DEM")
    files = sorted(annual_dir.glob("GWs*.tif"))
    if not files:
        return empty("no annual groundwater rasters")

    k = max(0, int(boundary_points))
    angles = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False) if k else np.array([])
    sample_lon: list[float] = []
    sample_lat: list[float] = []
    pit_ids: list[int] = []
    for i in range(n):
        r = math.sqrt(max(float(area_m2[i]), 0.0) / math.pi)
        points = [(float(lon[i]), float(lat[i]))]
        for angle in angles:
            points.append(
                (
                    float(lon[i])
                    + r * math.cos(angle)
                    / (111_320.0 * max(math.cos(math.radians(float(lat[i]))), 0.2)),
                    float(lat[i]) + r * math.sin(angle) / 111_320.0,
                )
            )
        for x, y in points:
            sample_lon.append(x)
            sample_lat.append(y)
            pit_ids.append(i)

    slon = np.asarray(sample_lon, dtype=float)
    slat = np.asarray(sample_lat, dtype=float)
    ids = np.asarray(pit_ids, dtype=int)

    with _open_dem(root, dem_path, member) as dem:
        xs, ys = transform("EPSG:4326", dem.crs, slon.tolist(), slat.tolist())
        surf = np.asarray([value[0] for value in dem.sample(zip(xs, ys))], dtype=float)
        dem_nodata = dem.nodata
    if dem_nodata is not None:
        surf[surf == dem_nodata] = np.nan
    surf[~np.isfinite(surf)] = np.nan

    annual_values: list[np.ndarray] = []
    for path in files:
        with rasterio.open(path) as src:
            xs, ys = transform("EPSG:4326", src.crs, slon.tolist(), slat.tolist())
            values = np.asarray([value[0] for value in src.sample(zip(xs, ys))], dtype=float)
            if src.nodata is not None:
                values[values == src.nodata] = np.nan
            values[~np.isfinite(values)] = np.nan
            annual_values.append(values)

    # Masked maximum avoids RuntimeWarning for pits with no valid annual value.
    annual_stack = np.ma.masked_invalid(np.vstack(annual_values))
    gw = np.asarray(annual_stack.max(axis=0).filled(np.nan), dtype=float)
    gw[~np.isfinite(gw)] = np.nan

    depth = float(spec.get("pit_depth_m", 5.0))
    buffer = float(spec.get("uncertainty_buffer_m", 0.0))
    minimum = float(spec.get("minimum_vertical_clearance_m", 1.0))
    bottom = surf - depth
    clearance = bottom - (gw + buffer)
    unknown = ~np.isfinite(surf) | ~np.isfinite(gw)
    risk = (~unknown) & (clearance < minimum)

    def aggregate(values: np.ndarray, operation: str) -> np.ndarray:
        result = np.full(n, np.nan, dtype=float)
        for i in range(n):
            selected = np.asarray(values[ids == i])
            finite = selected[np.isfinite(selected)]
            if finite.size == 0:
                continue
            if operation == "min":
                result[i] = float(np.min(finite))
            elif operation == "max":
                result[i] = float(np.max(finite))
            elif operation == "mean":
                result[i] = float(np.mean(finite))
            else:  # pragma: no cover - internal programming guard
                raise ValueError(f"Unknown groundwater aggregation operation: {operation}")
        return result

    risk_by_pit = np.asarray([bool(np.asarray(risk)[ids == i].any()) for i in range(n)], dtype=bool)
    unknown_by_pit = np.asarray([bool(np.asarray(unknown)[ids == i].any()) for i in range(n)], dtype=bool)
    return {
        "available": True,
        "risk": risk_by_pit,
        "unknown": unknown_by_pit,
        "clearance_m": aggregate(clearance, "min"),
        "surface_elevation_m": aggregate(surf, "mean"),
        "groundwater_elevation_m": aggregate(gw, "max"),
        "pit_bottom_elevation_m": aggregate(bottom, "min"),
        "source": (
            f"{len(files)} annual groundwater rasters; maximum annual mean + "
            f"{buffer:g} m buffer; DEM {dem_path}"
        ),
    }
