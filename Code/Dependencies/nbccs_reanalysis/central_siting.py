from __future__ import annotations

"""Planning-level above-ground central-storage siting and haul distances.

The central route is not allowed to silently use a sensitive source pit as the
warehouse location.  This module searches for a nearby 2023 land-use cell that
is a configured barren/unused candidate and rejects candidates whose footprint
sample intersects the connected ecological-function or nature-reserve layers.
The result is a planning candidate, not a parcel approval or road-network
route.  Haul distance is a transparent great-circle distance multiplied by the
same 1.25 road-detour factor used by the legacy 2--5 km allocation code.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd


def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(float(lat1)), math.radians(float(lat2))
    dp = math.radians(float(lat2) - float(lat1))
    dl = math.radians(float(lon2) - float(lon1))
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2*r*math.asin(min(1.0, math.sqrt(a)))


def _candidate_offsets(radius_km: float, step_km: float = 1.0):
    n = max(1, int(math.ceil(radius_km / step_km)))
    out = []
    for i in range(-n, n+1):
        for j in range(-n, n+1):
            d = math.hypot(i, j) * step_km
            if d <= radius_km + 1e-9:
                out.append((d, i, j))
    return sorted(out)


def _sample_raster(src, lon, lat):
    from rasterio.warp import transform
    x, y = transform("EPSG:4326", src.crs, [float(lon)], [float(lat)])
    v = float(next(src.sample([(x[0], y[0])]))[0])
    if not np.isfinite(v) or (src.nodata is not None and v == src.nodata) or v == 128:
        return None
    return v


def _safe_union(path: Path, typecode_filter=False):
    if not path or not path.exists():
        return None
    import geopandas as gpd
    try:
        gdf = gpd.read_file(path)
    except (UnicodeDecodeError, ValueError):
        gdf = gpd.read_file(path, encoding="GBK")
    if typecode_filter and "TYPECODE" in gdf.columns:
        gdf = gdf[pd.to_numeric(gdf["TYPECODE"], errors="coerce").isin([4, 5])]
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    # Some project polygons contain invalid rings; repair only for the
    # planning-level exclusion test and retain the source layer unchanged.
    try:
        gdf["geometry"] = gdf.geometry.make_valid()
    except Exception:
        gdf["geometry"] = gdf.geometry.buffer(0)
    if gdf.empty:
        return None
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif str(gdf.crs) != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")
    return gdf.geometry.unary_union


def _risk(geom, lon, lat):
    if geom is None:
        return False
    from shapely.geometry import Point
    return bool(geom.intersects(Point(float(lon), float(lat))))


def _sample_points(lon, lat, area_m2):
    r = math.sqrt(max(float(area_m2), 0.0) / math.pi)
    pts = [(float(lon), float(lat))]
    for a in np.linspace(0, 2*np.pi, 8, endpoint=False):
        pts.append((float(lon) + r*math.cos(a)/(111320*max(math.cos(math.radians(float(lat))), 0.2)),
                    float(lat) + r*math.sin(a)/111320))
    return pts


def _screen_candidate(src, lon, lat, area_m2, eco, protected, eligible_subclasses):
    # A candidate is a land-use raster cell, not a parcel.  Enforce a
    # conservative cell-capacity check before accepting the equivalent
    # warehouse footprint; a later parcel/BoQ survey is still required.
    cell_area_m2 = abs(float(src.res[0]) * float(src.res[1]))
    if float(area_m2) > cell_area_m2:
        return False, "candidate_cell_capacity_insufficient"
    vals = []
    for x, y in _sample_points(lon, lat, area_m2):
        v = _sample_raster(src, x, y)
        if v is None:
            return False, "landuse_nodata"
        code = int(v)
        if eligible_subclasses and code not in eligible_subclasses:
            return False, "central_landuse_conflict"
        if _risk(eco, x, y):
            return False, "ecological_sensitive_conflict"
        if _risk(protected, x, y):
            return False, "protected_area_conflict"
        vals.append(code)
    return True, "screened_non_sensitive_candidate"


def _weighted_centroid(g):
    lat = pd.to_numeric(g["pit_lat"], errors="coerce")
    lon = pd.to_numeric(g["pit_lon"], errors="coerce")
    w = pd.to_numeric(g.get("dry_total_t", 1.0), errors="coerce").fillna(0.0)
    ok = lat.notna() & lon.notna() & np.isfinite(lat) & np.isfinite(lon)
    if not ok.any():
        return (np.nan, np.nan)
    w = w.where(ok, 0.0).clip(lower=0.0)
    if float(w.sum()) <= 0:
        w = ok.astype(float)
    return (float(np.average(lat[ok], weights=w[ok])), float(np.average(lon[ok], weights=w[ok])))


def _candidate_cells(src, lon, lat, radius_km, subclasses):
    """Return nearby candidate raster-cell centres ordered by distance."""
    from rasterio.warp import transform
    from rasterio.windows import from_bounds
    from rasterio.transform import xy

    x0, y0 = transform("EPSG:4326", src.crs, [float(lon)], [float(lat)])
    x0, y0 = float(x0[0]), float(y0[0])
    radius_m = float(radius_km) * 1000.0
    window = from_bounds(x0-radius_m, y0-radius_m, x0+radius_m, y0+radius_m, src.transform)
    window = window.round_offsets().round_lengths()
    data = src.read(1, window=window, masked=True)
    if data.size == 0:
        return []
    arr = np.asarray(data)
    mask = np.ma.getmaskarray(data)
    rows, cols = np.where((~mask) & np.isin(arr, list(subclasses)))
    if len(rows) == 0:
        return []
    r0, c0 = int(window.row_off), int(window.col_off)
    xx, yy = xy(src.transform, r0 + rows, c0 + cols, offset="center")
    lons, lats = transform(src.crs, "EPSG:4326", list(xx), list(yy))
    lons, lats = np.asarray(lons, dtype=float), np.asarray(lats, dtype=float)
    # Vectorized haversine for the candidate ranking.
    rr = 6371.0088
    p1 = np.radians(float(lat)); p2 = np.radians(lats)
    dp = p2 - p1; dl = np.radians(lons - float(lon))
    aa = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    dd = 2*rr*np.arcsin(np.minimum(1.0, np.sqrt(aa)))
    keep = dd <= float(radius_km) + 1e-6
    order = np.argsort(dd[keep])
    vals = [(float(dd[keep][i]), float(lats[keep][i]), float(lons[keep][i])) for i in order]
    return vals


def plan_central_sites(screened_pits: pd.DataFrame, allocation: pd.DataFrame, cfg: dict, root: Path) -> pd.DataFrame:
    """Return screened planning nodes and transparent planning haul distances.

    A central node is only labelled ``screened_non_sensitive_candidate`` when
    its raster footprint and both connected exclusion layers pass.  If a
    nearby land-cover candidate exists but no candidate passes the exclusion
    layers, its coordinates and haul are retained as a *lower-bound planning
    proxy* and explicitly labelled unverified.  No source-pit centroid is
    silently treated as a warehouse.  Distances are road-equivalent estimates
    (great-circle distance × the legacy 1.25 detour factor), not road-network
    shortest paths because no national road graph is present in the package.
    """
    spatial = cfg.get("spatial_screening", {})
    raster_path = Path(str(spatial.get("landuse_raster", "")))
    if not raster_path.is_absolute():
        raster_path = root.parent / raster_path
    if not raster_path.exists():
        raise FileNotFoundError(f"central siting land-use raster not found: {raster_path}")
    eco_path = Path(str(spatial.get("ecological_sensitive_layer", "")))
    prot_path = Path(str(spatial.get("protected_area_layer", "")))
    if not eco_path.is_absolute(): eco_path = root.parent / eco_path
    if not prot_path.is_absolute(): prot_path = root.parent / prot_path
    eco = _safe_union(eco_path, typecode_filter=True)
    protected = _safe_union(prot_path, typecode_filter=False)
    try:
        from shapely.prepared import prep
        eco = prep(eco) if eco is not None else None
        protected = prep(protected) if protected is not None else None
    except Exception:
        pass
    subclasses = set(int(x) for x in spatial.get("central_candidate_subclasses", spatial.get("local_candidate_subclasses", [61, 62, 63, 65])))
    detour = float(cfg.get("transport_model", {}).get("road_detour_factor", 1.25))
    search_km = float(cfg.get("central_siting", {}).get("search_radius_km", 50.0))
    max_candidates = int(cfg.get("central_siting", {}).get("max_candidates_per_county", 250))
    rows = []
    with __import__("rasterio").open(raster_path) as src:
        for _, ar in allocation.iterrows():
            cid = ar.get("county_id")
            gp = screened_pits[pd.to_numeric(screened_pits["county_id"], errors="coerce") == float(cid)]
            gp = gp[pd.to_numeric(gp.get("central_dry_total_t", gp.get("dry_total_t", 0.0)), errors="coerce").fillna(0.0) > 0]
            lat0, lon0 = _weighted_centroid(gp)
            area = float(pd.to_numeric(pd.Series([ar.get("central_gross_site_footprint_m2", 0.0)]), errors="coerce").fillna(0).iloc[0])
            site_lat, site_lon = np.nan, np.nan
            status = "no_coordinate"
            candidate_count = 0
            candidate_land_distance = np.nan
            if np.isfinite(lat0) and np.isfinite(lon0) and area > 0:
                candidates = _candidate_cells(src, lon0, lat0, search_km, subclasses)
                candidate_count = len(candidates)
                if candidates:
                    candidate_land_distance = candidates[0][0] * detour
                # Test the nearest candidate cells first.  Keep the nearest
                # land-cover candidate as an auditable lower-bound proxy if
                # exclusion screening rejects every candidate.
                first_land = candidates[0] if candidates else None
                for _, cand_lat, cand_lon in candidates[:max_candidates]:
                    ok, why = _screen_candidate(src, cand_lon, cand_lat, area, eco, protected, subclasses)
                    if ok:
                        site_lat, site_lon, status = cand_lat, cand_lon, why
                        break
                if status != "screened_non_sensitive_candidate":
                    if first_land is not None:
                        _, site_lat, site_lon = first_land
                        if len(candidates) > max_candidates:
                            status = "candidate_screening_limit_unverified"
                        else:
                            status = "candidate_land_sensitive_unverified"
                    else:
                        status = "no_barren_unused_candidate_within_search_radius"
            haul = np.nan
            if np.isfinite(site_lat) and np.isfinite(site_lon) and not gp.empty:
                d, w = [], []
                for _, pr in gp.iterrows():
                    plat, plon = pr.get("pit_lat"), pr.get("pit_lon")
                    mass = float(pd.to_numeric(pd.Series([pr.get("central_dry_total_t", pr.get("dry_total_t", 0.0))]), errors="coerce").fillna(0).iloc[0])
                    if pd.notna(plat) and pd.notna(plon) and mass > 0:
                        d.append(_haversine_km(plat, plon, site_lat, site_lon) * detour); w.append(mass)
                haul = float(np.average(d, weights=w)) if w and sum(w) > 0 else np.nan
            elif not gp.empty and status == "no_barren_unused_candidate_within_search_radius":
                # No eligible barren/unused land cell was found inside the
                # explicit search radius. Use the search-radius-equivalent
                # distance only as a transparent conservative lower-bound
                # planning proxy. It is not an actual road distance and the
                # warehouse coordinates remain unresolved (NaN).
                haul = search_km * detour
            rows.append({
                "county_id": cid, "central_site_lat": site_lat, "central_site_lon": site_lon,
                "central_site_screening_status": status,
                "central_site_screened_away_from_sensitive": status == "screened_non_sensitive_candidate",
                "central_site_candidate_land_classes": ";".join(str(x) for x in sorted(subclasses)),
                "central_additional_transport_distance_km": haul,
                "central_candidate_land_lower_bound_distance_km": candidate_land_distance,
                "central_haul_distance_is_lower_bound": status != "screened_non_sensitive_candidate" and np.isfinite(haul),
                "central_site_candidate_count_within_search_radius": candidate_count,
                "central_site_footprint_m2_screened": area,
                "central_candidate_cell_capacity_m2": abs(float(src.res[0]) * float(src.res[1])),
                "central_haul_distance_basis": "road-equivalent planning estimate = pit-to-candidate great-circle distance x 1.25 detour; no national road-network shortest path available",
                "central_site_screening_basis": "2023 1-km land-use candidate cells 61/62/63/65 only + connected TYPECODE 4/5 ecology and nature-reserve exclusion; centre plus 8-point equivalent-footprint screen; planning candidate only; no settlement/impervious fallback",
            })
    return pd.DataFrame(rows)
