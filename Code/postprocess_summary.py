"""Cross-check the compact published-result tables and write summary tables."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Results"
OUTPUT = ROOT / "Postprocessed"


def read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(f"{label}: {actual} != {expected}")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    summary = json.loads((RESULTS / "spatial_optimization_summary.json").read_text(encoding="utf-8"))
    balance = json.loads((RESULTS / "national_balance_audit.json").read_text(encoding="utf-8"))
    underground = read_csv("underground_three_scenario_summary.csv")
    stages = read_csv("hybrid_cost_stages.csv")
    distance = read_csv("transport_distance_bins.csv")
    retained = float(summary["source_retained_tco2"]) / 1e6
    assigned = float(summary["assigned_retained_tco2"]) / 1e6
    net = float(summary["annualized_modeled_operational_net_MtCO2"])
    ghg = float(balance["GHG_total_MtCO2e_per_year"])
    annual_cost = float(summary["annualized_modeled_cost_billion_USD"])
    unit_cost = float(summary["levelized_USD_per_modeled_net_tCO2"])
    close(retained, assigned, "full source allocation")
    close(retained, float(summary["belowground_retained_MtCO2"]) +
          float(summary["aboveground_retained_MtCO2"]), "route mass")
    close(retained - ghg, net, "operational net removal")
    close(annual_cost * 1e3 / net, unit_cost, "mixed unit cost")
    close(sum(float(row["annualized_cost_usd"]) for row in stages) / 1e9,
          annual_cost, "cost components")
    close(sum(float(row["retained_MtCO2_per_year"]) for row in distance),
          retained, "transport distance bins")
    by_case = {row["scenario"]: row for row in underground}
    if set(by_case) != {"low", "median", "high"}:
        raise ValueError("Expected three underground configurations")
    rows: list[dict[str, object]] = []
    for case in ("low", "median", "high"):
        row = by_case[case]
        case_retained = float(row["retained_MtCO2e"])
        case_ghg = float(row["operating_GHG_MtCO2e"])
        case_net = float(row["net_MtCO2e"])
        case_cost = float(row["EAC_billion_USD"])
        case_unit = float(row["USD_per_net_tCO2e"])
        close(case_retained - case_ghg, case_net, f"{case} net removal")
        close(case_cost * 1e3 / case_net, case_unit, f"{case} unit cost")
        rows.append({"configuration": f"underground_{case}",
                     "retained_MtCO2_per_year": f"{case_retained:.2f}",
                     "operating_GHG_MtCO2e_per_year": f"{case_ghg:.2f}",
                     "operational_net_MtCO2e_per_year": f"{case_net:.2f}",
                     "annual_cost_billion_USD": f"{case_cost:.2f}",
                     "USD_per_net_tCO2e": f"{case_unit:.2f}"})
    rows.append({"configuration": "mixed_low_cost",
                 "retained_MtCO2_per_year": f"{retained:.2f}",
                 "operating_GHG_MtCO2e_per_year": f"{ghg:.2f}",
                 "operational_net_MtCO2e_per_year": f"{net:.2f}",
                 "annual_cost_billion_USD": f"{annual_cost:.2f}",
                 "USD_per_net_tCO2e": f"{unit_cost:.2f}"})
    OUTPUT.mkdir(exist_ok=True)
    write_csv(OUTPUT / "scenario_comparison.csv", rows)
    cost_rows = [{"stage": row["stage"],
                  "annual_cost_billion_USD": f"{float(row['annualized_cost_usd']) / 1e9:.2f}",
                  "USD_per_net_tCO2e": f"{float(row['usd_per_annualized_modeled_net_tco2']):.2f}"}
                 for row in stages]
    write_csv(OUTPUT / "mixed_cost_components.csv", cost_rows)
    audit = {"checks_passed": True, "source": "compact result files in Results/",
             "case_count": len(rows), "component_count": len(stages),
             "transport_bin_count": len(distance),
             "rounding": "two decimal places in presentation tables; checks use full precision"}
    (OUTPUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
