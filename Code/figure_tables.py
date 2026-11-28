"""Verify and rebuild national summaries and county calculations for the main figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"


def quantiles(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    values = table[columns].quantile([.05, .25, .50, .75, .95]).T
    values.columns = ["p05", "p25", "median", "p75", "p95"]
    values.insert(0, "mean", table[columns].mean())
    values.insert(0, "n", table[columns].count())
    values.index.name = "series"
    return values.reset_index()


def land_depth(county: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    active = county.loc[(county.administrative_area_m2 > 0) & (county.baseline_footprint_m2 > 0)].copy()
    area = active.baseline_footprint_m2
    admin = active.administrative_area_m2
    active["baseline_admin_pct"] = 100 * area / admin
    active["constant_volume_footprint_m2"] = np.maximum(area / 2, np.minimum(area, .0002 * admin))
    active["constant_volume_depth_m"] = 5 * area / active.constant_volume_footprint_m2
    active["constant_volume_admin_pct"] = 100 * active.constant_volume_footprint_m2 / admin
    base_weighted = 100 * area.sum() / admin.sum()
    optimized_weighted = 100 * active.constant_volume_footprint_m2.sum() / admin.sum()
    metrics = [
        ("matched_counties", len(active)), ("counties_deepened", int((active.constant_volume_depth_m > 5 + 1e-12).sum())),
        ("baseline_area_weighted_pct", base_weighted), ("optimized_area_weighted_pct", optimized_weighted),
        ("relative_reduction_pct", 100 * (1 - optimized_weighted / base_weighted)),
    ]
    assert len(active) == 2724
    assert metrics[1][1] == 222
    np.testing.assert_allclose(5 * area, active.constant_volume_depth_m * active.constant_volume_footprint_m2)
    return active, pd.DataFrame(metrics, columns=["metric", "value"])


def region_shares() -> pd.DataFrame:
    frames = []
    for panel, source, province_filename, quantity in [
        ("2b", "Residue", "Figure2_residue_province_EN.csv", "total_tCO2_per_year"),
        ("2i", "Energy crops", "Figure2_energy_crop_province_EN.csv", "tCO2_per_year"),
    ]:
        regions = pd.read_csv(DATA / f"Figure{panel}_regions.csv").set_index("region", verify_integrity=True)
        provinces = pd.read_csv(DATA / province_filename).set_index("province", verify_integrity=True)
        assert len(regions) == 6 and len(provinces) == 31
        assert set(provinces.region) == set(regions.index)
        np.testing.assert_allclose(provinces.groupby("region")[quantity].sum().reindex(regions.index),
                                   regions.tCO2_per_year, atol=.01, rtol=1e-12)
        display = pd.read_csv(DATA / f"Figure{panel}_plot.csv").set_index("region", verify_integrity=True)
        assert set(display.index) == set(regions.index)
        display = display.reindex(regions.index)
        regions.insert(0, "resource", source)
        regions["recalculated_share_pct"] = 100 * regions.tCO2_per_year / regions.tCO2_per_year.sum()
        np.testing.assert_allclose(regions.reported_share_pct, regions.recalculated_share_pct, atol=.005, rtol=0)
        np.testing.assert_allclose(display.underlying_GtCO2_per_year, regions.tCO2_per_year / 1e9, atol=1e-12, rtol=0)
        np.testing.assert_allclose(display.underlying_share_pct, regions.recalculated_share_pct, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            display.ring_label_as_printed_pct, regions.recalculated_share_pct,
            atol=.05, rtol=0,
        )
        # Preserve labels from the submitted artwork alongside calculated shares.
        result = regions.join(display[["bar_label_as_printed_GtCO2_per_year", "ring_label_as_printed_pct"]])
        result["printed_minus_calculated_percentage_points"] = (
            result.ring_label_as_printed_pct - result.recalculated_share_pct
        )
        frames.append(result.reset_index())
    return pd.concat(frames, ignore_index=True)


def mixed_summary() -> pd.DataFrame:
    destination = pd.read_csv(DATA / "Figure6_county_deployment.csv")
    routes = pd.read_csv(DATA / "Figure6_routes.csv")
    capacity = pd.read_csv(DATA / "Figure6_county_capacity.csv")
    stages = pd.read_csv(DATA / "Figure6_cost_components.csv")
    retained = destination.retained_tco2.sum()
    net = destination.net_tco2.sum()
    cost = destination.cost_usd.sum()
    np.testing.assert_allclose(routes.assigned_retained_tco2.sum(), retained)
    np.testing.assert_allclose(routes.annualized_modeled_net_tco2.sum(), net)
    np.testing.assert_allclose(routes.annualized_cost_usd.sum(), cost)
    np.testing.assert_allclose(stages.annualized_cost_usd.sum(), cost)
    np.testing.assert_allclose(capacity.occupied_20yr_m2.sum(), routes.occupied_20yr_m2.sum())
    mask = destination.net_tco2 > 0
    assert destination.loc[~mask, "usd_per_net_tco2"].isna().all()
    np.testing.assert_allclose(destination.loc[mask, "usd_per_net_tco2"],
                               destination.loc[mask, "cost_usd"] / destination.loc[mask, "net_tco2"])
    values = [
        ("retained_MtCO2_per_year", retained / 1e6), ("operating_emissions_MtCO2e_per_year", (retained - net) / 1e6),
        ("operational_net_MtCO2e_per_year", net / 1e6), ("equivalent_annual_cost_billion_USD", cost / 1e9),
        ("USD_per_operational_net_tCO2e", cost / net),
        ("wet_weighted_distance_km", destination.wet_payload_km.sum() / destination.wet_payload.sum()),
        ("occupied_year20_km2", capacity.occupied_20yr_m2.sum() / 1e6),
    ]
    np.testing.assert_array_equal(np.round([value for _, value in values], 2),
                                  [689.18, 3.68, 685.50, 15.34, 22.38, 27.82, 8407.17])
    return pd.DataFrame(values, columns=["metric", "value"])


def rebuild(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    resource_draws = pd.read_csv(DATA / "resource_potential_draws.csv")
    resource_stats = quantiles(resource_draws, list(resource_draws.columns[1:]))
    residue = resource_stats.iloc[0]
    np.testing.assert_array_equal(np.round(residue[["mean", "p05", "p95"]].to_numpy(dtype=float), 2),
                                  [.69, .59, .82])
    draws = pd.read_csv(DATA / "Figure3a_cost_draws.csv")
    cost_stats = quantiles(draws, list(draws.columns[1:]))
    recorded = pd.read_csv(DATA / "Figure3a_reported_statistics.csv")
    merged = cost_stats.merge(recorded, left_on="series", right_on="pathway", validate="one_to_one")
    assert len(merged) == 6
    for actual, published in [("mean", "mean"), ("median", "median"), ("p05", "p05"), ("p95", "p95")]:
        np.testing.assert_allclose(merged[actual], merged[f"{published}_USD_per_tCO2"], rtol=0, atol=1e-8)
    bars = pd.read_csv(DATA / "Figure3b_stage_bars.csv")
    stage_cols = ["Capture & compression", "Transport", "Storage", "Revenue / benefit"]
    np.testing.assert_allclose(bars[stage_cols].sum(axis=1), bars["Net total"], atol=1e-10)
    manuscript = pd.read_csv(DATA / "Table1_main_manuscript.csv").set_index("Pathway", verify_integrity=True)
    pathway_map = {
        "NBCCS lowest-cost case": "NBCCS Low-cost", "NBCCS mid-cost case": "NBCCSMedian-cost",
        "NBCCS highest-cost case": "NBCCSHigh-cost", "CCS": "Coal-fired CCS", "BECCS": "BECCS", "BBCCS": "BBCCS",
    }
    bars["Pathway"] = bars["Technology/scenario"].map(pathway_map)
    bars = bars.set_index("Pathway", verify_integrity=True)
    assert set(bars.index) == set(manuscript.index)
    column_map = dict(zip([*stage_cols, "Net total"], [
        "Capture/compression subtotal", "Transport subtotal", "Storage subtotal", "Revenue subtotal", "Net cost",
    ]))
    for model_column, manuscript_column in column_map.items():
        np.testing.assert_array_equal(bars[model_column].reindex(manuscript.index).round(2), manuscript[manuscript_column])
    county = pd.read_csv(DATA / "Figure4a_cost_observations.csv")
    cost_county = quantiles(county, list(county.columns))
    assert cost_county.loc[cost_county.series == "overall", "n"].item() == 2726
    map_cost = pd.read_csv(DATA / "Figure4_county_maps.csv").overall
    counts = pd.cut(map_cost[map_cost > 0], [0, 20, 30, 50, np.inf], right=False).value_counts(sort=False)
    np.testing.assert_array_equal(counts.to_numpy(), [2568, 81, 33, 42])
    classes = counts.rename("count").reset_index()
    classes["share_pct"] = 100 * classes["count"] / classes["count"].sum()
    depth, depth_summary = land_depth(pd.read_csv(DATA / "Figure5a_county_administrative.csv"))
    archived = pd.read_csv(DATA / "Figure5b_exact_source_crosscheck.csv")
    matched = depth.merge(archived, on="county_id", suffixes=("", "_archive"), validate="one_to_one")
    assert len(matched) == len(depth)
    for name in ("constant_volume_depth_m", "constant_volume_footprint_m2"):
        np.testing.assert_allclose(matched[name], matched[name + "_archive"], rtol=1e-12)
    admin_pct = depth.baseline_admin_pct
    baseline_stats = quantiles(pd.DataFrame({"county_share_pct": admin_pct}), ["county_share_pct"])
    baseline_stats["area_weighted_pct"] = 100 * depth.baseline_footprint_m2.sum() / depth.administrative_area_m2.sum()
    baseline_stats["max_pct"] = admin_pct.max()
    baseline_stats["share_of_counties_below_0_005_pct"] = 100 * (admin_pct < .005).mean()
    baseline_stats["share_of_counties_above_0_020_pct"] = 100 * (admin_pct > .020).mean()
    available = pd.read_csv(DATA / "Figure5c_county_available.csv")
    available = available.loc[(available.available_land_m2 > 0) & (available.pit_area_m2 > 0)]
    assert len(available) == 2722
    available_pct = 100 * available.pit_area_m2 / available.available_land_m2
    available_weighted = 100 * available.pit_area_m2.sum() / available.available_land_m2.sum()
    available_stats = quantiles(pd.DataFrame({"county_share_pct": available_pct}), ["county_share_pct"])
    available_stats["area_weighted_pct"] = available_weighted
    available_stats["max_pct"] = available_pct.max()
    available_stats["share_of_counties_below_0_005_pct"] = 100 * (available_pct < .005).mean()
    available_stats["share_of_counties_above_0_020_pct"] = 100 * (available_pct > .020).mean()
    available_stats["count_above_0_50_pct"] = (available_pct > .50).sum()
    routes = pd.read_csv(DATA / "Figure6_routes.csv")
    routes["occupied_20yr_km2"] = routes.occupied_20yr_m2 / 1e6
    routes["retained_share_pct"] = 100 * routes.assigned_retained_tco2 / routes.assigned_retained_tco2.sum()
    tables = {
        "Figure2_region_shares": region_shares(), "Resource_potential_statistics": resource_stats,
        "Figure3a_cost_statistics": cost_stats,
        "Figure4a_quartiles": cost_county, "Figure4b_cost_classes": classes,
        "Figure5a_summary": baseline_stats, "Figure5b_depth": depth, "Figure5b_summary": depth_summary,
        "Figure5c_summary": available_stats, "Figure6_national_summary": mixed_summary(), "Figure6_route_bars": routes,
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"{name} {len(table)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "Reproduced" / "Figures")
    rebuild(parser.parse_args().output)
