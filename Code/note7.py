"""Recompute the independent electricity and cumulative mitigation cases in Note 7."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import truncnorm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "Note7"
YEARS = np.arange(2026, 2061)
FX = 7.1428


def monte_carlo(seed: int, draws: int = 10_000) -> pd.DataFrame:
    """Replay the original CNY-denominated biomass model and the separate coal model."""
    inputs = pd.read_csv(DATA / "biomass_feedstocks.csv")
    rng = np.random.RandomState(seed)
    hours = rng.triangular(5500, 6294, 7000, draws)
    capital = rng.uniform(8000, 10000, draws)
    fixed_om = rng.triangular(700, 900, 1100, draws)
    efficiency = rng.triangular(.25, .275, .30, draws)
    salvage = rng.triangular(.10, .15, .20, draws)
    annualized = capital * (1 - salvage / 1.08**20) * .08 / (1 - 1.08**-20)
    biomass_costs = {}
    for row in inputs.itertuples(index=False):
        forestry = row.feedstock == "Forestry residues"
        procurement = truncnorm.rvs(
            -1, 1, loc=row.original_procurement_mean_CNY_per_t, scale=50,
            size=draws, random_state=rng
        )
        distance = rng.triangular(20, 30, 40, draws)
        pretreatment_bounds = (12.4, 13.8, 15.2) if forestry else (12.2, 15.3, 18.4)
        pretreatment = rng.triangular(*(np.array(pretreatment_bounds) * FX), size=draws)
        yield_kwh = 1000 * row.dry_LHV_MJ_per_kg * efficiency / 3.6
        fuel = procurement + distance + pretreatment  # original tariff 1 CNY/t/km
        biomass_costs[row.feedstock] = 1000 / FX * ((annualized + fixed_om) / hours + fuel / yield_kwh)

    rng = np.random.RandomState(seed)
    coal_efficiency = truncnorm.rvs(
        (.38 - .42) / .015, (.45 - .42) / .015, loc=.42, scale=.015,
        size=draws, random_state=rng
    )
    coal_hours = rng.triangular(4000, 4500, 5500, draws)
    carbon = rng.triangular(.56, .593, .63, draws)
    coal_mwh = 600 * coal_hours
    coal_kg = 3600 * coal_mwh / (23 * coal_efficiency)
    intensity = coal_kg * carbon * (44 / 12) / (1000 * coal_mwh)
    data = pd.DataFrame(biomass_costs)
    data["biomass_LCOE_USD_per_MWh"] = np.average(
        data.to_numpy(), axis=1, weights=inputs.relative_weight
    )
    data["coal_direct_tCO2_per_MWh"] = intensity
    data.insert(0, "draw", np.arange(1, draws + 1))
    return data


def electricity(simulations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Eqs. S27–S28 with the original unrounded simulation means and source prices."""
    reference = pd.read_csv(DATA / "electricity_milestones.csv").set_index("year", verify_integrity=True)
    if not reference.index.is_monotonic_increasing or reference.index[0] > YEARS[0] or reference.index[-1] < YEARS[-1]:
        raise ValueError("Electricity milestones must be ordered and bracket all modeled years.")
    mix = reference.reindex(reference.index.union(YEARS)).interpolate(method="index").loc[YEARS] / 10
    supply = mix.drop(columns="total")
    np.testing.assert_allclose(supply.sum(axis=1), mix.total, atol=1e-10, rtol=0)
    biomass = simulations.biomass_LCOE_USD_per_MWh.mean()
    intensity = simulations.coal_direct_tCO2_per_MWh.mean()
    coal, nbccs = 357 / FX, 194 / FX
    combined = coal + intensity * nbccs
    saving = biomass - combined
    carbon_ceiling = 690 / intensity
    residue_ceiling = (.30 / 3.6) * (285.600 * 15.2 + 147.412 * 18.5)
    records = []
    for share in (.25, .50, .75, 1.00):
        for year, aggregate in mix.biomass_and_other_renewables.items():
            replaced = min(share * aggregate, residue_ceiling, carbon_ceiling)
            records.append((year, share, aggregate, replaced, replaced * intensity, replaced * saving / 1000))
    substitution = pd.DataFrame(records, columns=[
        "year", "assumed_eligible_fraction", "aggregate_TWh", "substitution_TWh",
        "offset_assigned_MtCO2", "saving_billion_USD",
    ])
    if ((substitution.substitution_TWh < 0) | (substitution.offset_assigned_MtCO2 > 690 + 1e-9)).any():
        raise ValueError("Electricity substitution exceeds the modeled carbon allocation.")
    upper = substitution.query("assumed_eligible_fraction == 1").set_index("year")
    after = supply.copy()
    after["coal"] += upper.substitution_TWh
    after["biomass_and_other_renewables"] -= upper.substitution_TWh
    np.testing.assert_allclose(after.sum(axis=1), supply.sum(axis=1), rtol=0, atol=1e-10)
    metrics = {
        "biomass_LCOE": biomass, "coal_LCOE": coal, "NBCCS_engineering_unit_cost": nbccs,
        "coal_direct_intensity": intensity, "combined_cost": combined, "unit_saving": saving,
        "IEA_ex_carbon_saving": biomass - (51.97 + intensity * nbccs),
        "IRENA_saving": 66 - combined, "operational_net_cost_saving": biomass - (coal + intensity * 22.38),
        "carbon_limited_ceiling_TWh": carbon_ceiling,
        "residue_ceiling_TWh": residue_ceiling, "upper_cumulative_TWh": upper.substitution_TWh.sum(),
        "upper_saving_billion_USD": upper.saving_billion_USD.sum(),
        "half_eligible_saving_billion_USD": substitution.query("assumed_eligible_fraction == .50").saving_billion_USD.sum(),
    }
    return pd.concat({"reference": supply, "upper_bound": after}, axis=1), substitution, pd.DataFrame(
        metrics.items(), columns=["metric", "value"]
    )


def mitigation() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Eqs. S29–S30. Retention and operating CO2e cases retain their own units."""
    milestones = pd.read_csv(DATA / "mitigation_milestones.csv")
    if not (milestones.year.diff().dropna() > 0).all() or milestones.year.iloc[0] > YEARS[0] or milestones.year.iloc[-1] < YEARS[-1]:
        raise ValueError("Mitigation milestones must be ordered and bracket all modeled years.")
    demands = np.interp(YEARS, milestones.year, milestones.demand_Gt_CO2_per_year)
    details, windows = [], []
    cases = [("Central", .69, True), ("No carry-forward", .69, False), ("Lower", .59, True),
             ("Upper", .82, True), ("Operational net CO2e", .68550, True)]
    for case, supply, carry in cases:
        balance = 0.0
        first_residual = None
        for year, demand in zip(YEARS, demands):
            start = balance
            used = min(demand, start + supply)
            residual = max(0.0, demand - used)
            unused = max(0.0, start + supply - used)
            balance = unused if carry else 0.0
            details.append((case, year, demand, supply, start, used, residual, balance,
                            0.0 if carry else unused))
            if first_residual is None and residual > 1e-12:
                first_residual = int(year)
                windows.append((case, supply, carry, first_residual, first_residual - YEARS[0],
                                start, residual))
    annual = pd.DataFrame(details, columns=[
        "case", "year", "demand_Gt", "supply_Gt", "opening_balance_Gt", "allocated_Gt",
        "residual_Gt", "closing_balance_Gt", "unused_expired_Gt",
    ])
    np.testing.assert_allclose(annual.allocated_Gt + annual.residual_Gt, annual.demand_Gt, rtol=0, atol=1e-12)
    np.testing.assert_allclose(annual.allocated_Gt + annual.closing_balance_Gt + annual.unused_expired_Gt,
                               annual.opening_balance_Gt + annual.supply_Gt, rtol=0, atol=1e-12)
    summary = pd.DataFrame(windows, columns=[
        "case", "annual_supply_Gt", "carry_forward", "first_residual_year",
        "window_years", "balance_before_first_residual_Gt", "first_residual_Gt",
    ])
    np.testing.assert_array_equal(summary.first_residual_year, [2047, 2037, 2044, 2049, 2046])
    np.testing.assert_allclose(summary.balance_before_first_residual_Gt,
                               [.092, 0, .722, .962, .912], atol=1e-12)
    np.testing.assert_allclose(summary.iloc[0].first_residual_Gt, .918, atol=1e-12)
    return annual, summary


def write_outputs(output: Path, seed: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    simulations = monte_carlo(seed)
    columns = ["biomass_LCOE_USD_per_MWh", "coal_direct_tCO2_per_MWh"]
    stats = simulations[columns].agg(["mean", "std"]).T.join(
        simulations[columns].quantile([.05, .50, .95]).T
    )
    mix, substitution, metrics = electricity(simulations)
    if seed == 42:
        np.testing.assert_allclose(stats.loc[columns[0], ["mean", .05, .95]].to_numpy(dtype=float),
                                   [85.8706100711673, 79.85226076687994, 92.27265741692431], atol=1e-11, rtol=0)
        checks = metrics.set_index("metric").value
        np.testing.assert_array_equal(checks.loc[
            ["combined_cost", "unit_saving", "carbon_limited_ceiling_TWh", "residue_ceiling_TWh",
             "upper_cumulative_TWh", "upper_saving_billion_USD", "half_eligible_saving_billion_USD"]
        ].round(2).to_numpy(), [72.11, 13.76, 846.81, 589.02, 16494.50, 226.96, 130.87])
    mix.columns = [f"{scenario}_{source}_TWh" for scenario, source in mix.columns]
    annual, windows = mitigation()
    tables = {
        "S18_draws": simulations, "S18_statistics": stats,
        "S19_annual_mix": mix.reset_index(), "S20_eligible_shares": substitution,
        "S32_recalculated": metrics, "S21_annual": annual, "S33_windows": windows,
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=name.endswith("_statistics"))
    print(stats.to_string())
    print(metrics.to_string(index=False))
    print(windows.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "Reproduced" / "Note7")
    parser.add_argument("--seed", type=int, default=42, help="Original simulation seed (42)")
    args = parser.parse_args()
    write_outputs(args.output, args.seed)
