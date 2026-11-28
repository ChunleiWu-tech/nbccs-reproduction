"""Audit original underground finance and the common 20-year spatial ledger.

Only the original annualized-capital function is executed, through its AST.
This audit does not execute the original GIS, spreadsheet or simulation code.
"""
from pathlib import Path
from zipfile import ZipFile
import ast
import csv
import hashlib
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
O = Path(__file__).resolve().parents[1]
R = O.parent
T = O / "Results"
source = O / "Inputs/Original_process/original_low_process.py"
initial = (R / "经济性分析/六面覆膜/空间分布/位置和面积/LP版本/生物质收集"
           / "新建文本文档.txt")
raw = source.read_bytes()
tree = ast.parse(raw.decode("utf-8-sig"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scalar_constants():
    values = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                values[target.id] = value
            elif isinstance(target, ast.Tuple) and isinstance(value, tuple):
                values.update({part.id: item for part, item in zip(target.elts, value)
                               if isinstance(part, ast.Name)})
    return values


def original_paragraphs(filename, term):
    with ZipFile(O / "Originals" / filename) as z:
        doc = ET.fromstring(z.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    body = doc.find("w:body", ns)
    matches = []
    for i, node in enumerate(body):
        text = "".join(node.itertext())
        # itertext includes all element text and preserves the original words.
        if term.lower() in text.lower():
            matches.append({"body_child_index": i, "text": text})
    return matches


constants = scalar_constants()
rate = float(constants["r"])
years = int(constants["project_life"])
replacement = int(constants["replacement_cycle"])
insurance = float(constants["ins_rate"])
maintenance = float(constants["maint_rate"])
assert (rate, years, replacement, insurance, maintenance) == (.08, 20, 10, .005, .04)

fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
          and node.name == "annualized_capex_general")
namespace = {"np": np}
exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
             str(source), "exec"), namespace)
annualize = namespace["annualized_capex_general"]
crf = rate / (1 - (1 + rate) ** (-years))
salvages = (.10, .15, .20)
capital_checks = []
rows = []
for salvage in salvages:
    inv = np.array([1.0, 100000.0, 600000.0])
    original_eac = annualize(inv, replacement, years, rate,
                             np.full(inv.shape, salvage))
    # Independent cash-flow formulation: purchase at t=0, net replacement
    # purchase at t=10, final residual receipt at t=20.
    pv = inv + inv * (1 - salvage) * (1 + rate) ** (-replacement)
    pv -= inv * salvage * (1 + rate) ** (-years)
    independent_eac = pv * crf
    np.testing.assert_allclose(original_eac, independent_eac, rtol=1e-14)
    capital_checks.append({
        "salvage_fraction": salvage,
        "original_EAC_per_unit_initial_investment": float(original_eac[0]),
        "independent_EAC_per_unit_initial_investment": float(independent_eac[0]),
        "annual_insurance_plus_maintenance_per_unit_investment": insurance + maintenance,
        "all_test_investments_match": True,
    })
    rows.append({"check": f"reusable_equipment_salvage_{salvage:.2f}",
                 "calculated": float(original_eac[0]), "expected": float(independent_eac[0]),
                 "unit": "annual USD / initial USD", "status": "pass",
                 "basis": "Original function versus independent t0/t10/t20 cash flows"})

operating_years = np.arange(1, years + 1)
discount = (1 + rate) ** (-operating_years)
annuity = float(discount.sum())
cohort_factor = float(np.dot(discount, operating_years) / annuity)
physical_factor = float(operating_years.mean())
capital_eac_factor = float(np.sum((1 + rate) ** (-np.arange(years))) / annuity)
np.testing.assert_allclose(capital_eac_factor, 1 + rate, rtol=1e-14)
np.testing.assert_allclose(cohort_factor, 8.036947794212344, rtol=1e-14)
np.testing.assert_allclose(physical_factor, 10.5, rtol=1e-14)

names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
inflation_names = sorted(name for name in names if "inflation" in name.lower()
                         or name in {"r_real", "r_nominal"})
assert not inflation_names
same_hash = sha256(initial) == sha256(source) if initial.exists() else None
if same_hash is not None:
    assert same_hash

for name, calculated, expected, unit in (
        ("project_period", years, 20, "years"),
        ("financial_discount_rate", rate, .08, "fraction/year"),
        ("equipment_replacement_cycle", replacement, 10, "years"),
        ("annual_insurance_rate", insurance, .005, "fraction of investment/year"),
        ("annual_machinery_maintenance_rate", maintenance, .04, "fraction of investment/year"),
        ("end_year_annuity_present_value_factor", annuity, 9.818147407449286, "years"),
        ("start_year_new_capacity_EAC_factor", capital_eac_factor, 1.08, "annual USD / annual new investment USD"),
        ("end_year_cumulative_rent_and_monitoring_factor", cohort_factor, 8.036947794212344, "annual cohorts"),
        ("undiscounted_mean_physical_inventory_factor", physical_factor, 10.5, "annual cohorts")):
    np.testing.assert_allclose(calculated, expected, rtol=1e-13)
    rows.append({"check": name, "calculated": calculated, "expected": expected,
                 "unit": unit, "status": "pass", "basis": "Original constants or independent explicit cash-flow sum"})

summary_file = T / "spatial_optimization_summary.json"
summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}
snapshot_keys = ("project_years", "discount_rate", "discounted_cumulative_inventory_factor",
                 "physical_GHG_mean_inventory_factor", "annualized_modeled_cost_billion_USD",
                 "levelized_USD_per_modeled_net_tCO2", "capital_payment_dates",
                 "new_capacity_capital_timing_factor", "financial_horizon_basis")
report = {
    "audit_status": "original_finance_and_common_ledger_formula_checks_pass",
    "source": {"packaged_file": str(source.relative_to(O)),
               "packaged_SHA256": sha256(source), "initial_workspace_file": str(initial),
               "initial_workspace_file_available": initial.exists(),
               "initial_workspace_SHA256": sha256(initial) if initial.exists() else None,
               "packaged_source_matches_initial_workspace_source": same_hash,
               "annualized_capex_function_lines": [fn.lineno, fn.end_lineno]},
    "original_finance": {"project_years": years, "discount_rate": rate,
                         "equipment_replacement_cycle_years": replacement,
                         "salvage_fraction_min_mode_max": list(salvages),
                         "annual_machinery_insurance_rate": insurance,
                         "annual_machinery_maintenance_rate": maintenance,
                         "capital_recovery_factor": crf,
                         "equipment_cash_flow_times": {"initial_purchase": 0,
                             "replacement_less_old_salvage": 10, "final_salvage_receipt": 20},
                         "inflation_or_real_rate_variables_in_actual_source": inflation_names,
                         "price_treatment": "The executable source discounts fixed-base capital costs at 8%; it contains no inflation escalation or real-rate conversion.",
                         "maintenance_scope": "Original 0.5% insurance and 4% maintenance apply to the original shared machinery; they are not evidence of rain-canopy upkeep rates.",
                         "monitoring_original_treatment": "Original function lines 676-690 adds device purchase in full to the annual monitoring cost, with insurance, maintenance, energy, sampling and labour. It does not call the reusable-equipment annuity function.",
                         "original_inventory_scope": "Original annual excavation, rent and monitoring refer to one annual activity footprint. The original executable code did not contain the 20-cohort cumulative stock ledger."},
    "capital_function_checks": capital_checks,
    "aligned_spatial_accounting": {
        "years": years, "discount_rate": rate,
        "new_canopy_and_monitor_installation_payment_times": list(range(years)),
        "continuing_operating_payment_times": list(range(1, years + 1)),
        "timing_status": "Explicit common accounting convention extending the original t0 investment anchor; not a construction-payment schedule supplied by the canopy quotation.",
        "new_annual_capacity_EAC_formula": "I * sum((1+r)^(-t), t=0..19) / sum((1+r)^(-t), t=1..20) = (1+r)*I",
        "new_annual_capacity_EAC_factor": capital_eac_factor,
        "cumulative_rent_and_monitoring_EAC_formula": "annual-cohort operating cost * sum(t*(1+r)^(-t), t=1..20) / sum((1+r)^(-t), t=1..20)",
        "cumulative_rent_and_monitoring_EAC_factor": cohort_factor,
        "physical_inventory_mean_factor": physical_factor,
        "physical_carbon_discounted": False,
        "shared_cutoff": "Both below-ground and above-ground routes share the same project cutoff at t=20. This is a 20-year planning and cost comparison, not a permanent stewardship-liability estimate or a verified preservation duration.",
        "capacity_reuse": "Filled sealed capacity remains occupied; each new annual inflow requires new capacity. Twenty annual inflows cannot use only one annual capacity investment.",
        "depreciation": "No separate depreciation cash expense is added to the capital cash flows.",
        "post_horizon_obligations": "Not modeled for either route; no additional 100-year or perpetual duty is imposed on only one route.",
        "canopy_asset_life": "Not established by the 20-year project period or the five-year source warranty; no unsupported renewal or residual credit is inserted.",
    },
    "original_document_evidence": {
        "MS0509_life_cycle_cost_paragraphs": original_paragraphs("MS0509.docx", "equipment lifespan"),
        "SM0508_inflation_paragraphs": original_paragraphs("SM0508.docx", "inflation rate"),
        "consistency_finding": "The original SI prose about equal inflation and discount differs from the actual executable finance. The current methods must state the executable 8% fixed-base convention explicitly."
    },
    "current_summary_snapshot_for_traceability_only": {key: summary[key] for key in snapshot_keys if key in summary},
    "full_cost_closure_claimed": False,
    "scope": "This audit establishes source fidelity, common project timing and financial arithmetic. It does not supply missing site quantities, post-warranty engineering prices or construction-emission inventories."
}
(T / "original_finance_alignment_audit.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
with (T / "original_finance_alignment_audit.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["check", "calculated", "expected", "unit", "status", "basis"])
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps({"audit_status": report["audit_status"], "source_hash_match": same_hash,
                  "new_capacity_EAC_factor": capital_eac_factor,
                  "cumulative_operating_factor": cohort_factor,
                  "physical_inventory_factor": physical_factor}, ensure_ascii=False, indent=2))
