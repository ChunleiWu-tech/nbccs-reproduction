"""Conditioned carbon counterfactual and post-evaluation stewardship diagnostics.

These scenarios do not replace the operational result or infer observed no-project
residue fates. They keep the modeled site allocation and process inputs fixed.
"""
from pathlib import Path
import csv, json, math

root = Path(__file__).resolve().parents[1]
results = root / 'Results'
s = json.loads((results/'spatial_optimization_summary.json').read_text(encoding='utf-8'))
stages = {r['stage']: float(r['annualized_cost_usd']) for r in csv.DictReader((results/'hybrid_cost_stages.csv').open(encoding='utf-8-sig'))}
retained = s['source_retained_tco2'] / 1e6
gross = retained / .95
net = s['annualized_modeled_operational_net_MtCO2']
ope = retained - net
eac = s['annualized_modeled_cost_billion_USD']

rows=[]
for baseline_retained_fraction in (0,.05,.10,.20):
    baseline_carbon=gross*baseline_retained_fraction
    conditional=retained-baseline_carbon-ope
    rows.append({'baseline_retained_fraction':baseline_retained_fraction,
                 'no_project_carbon_remaining_MtCO2':baseline_carbon,
                 'project_retained_MtCO2':retained,
                 'project_operating_emissions_MtCO2e':ope,
                 'conditional_additional_balance_MtCO2e':conditional,
                 'fixed_project_EAC_billion_USD':eac,
                 'USD_per_conditional_tCO2e':eac*1000/conditional,
                 'scope':'Retained-carbon-only counterfactual; no avoided burning, energy substitution, soil-carbon or nutrient-replacement credit'})
with (results/'counterfactual_retained_carbon_sensitivity.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

F=s['discounted_cumulative_inventory_factor']
annual_cohort_cost=(stages['Land lease']+stages['Monitoring operation']+stages['Aboveground building upkeep'])/F
full_stock_annual_cost=annual_cohort_cost*20
care=[]
for rate in (.04,.08):
    annuity=sum((1+rate)**(-t) for t in range(1,21))
    for horizon in (40,100):
        pv=sum(full_stock_annual_cost*(1+rate)**(-t) for t in range(21,horizon+1))
        add_eac=pv/annuity
        care.append({'post_opening_horizon_years':horizon,'rate_for_future_care_PV':rate,
          'fixed_20_cohort_rent_monitoring_upkeep_USD_per_year':full_stock_annual_cost,
          'future_care_PV_USD':pv,'future_care_equivalent_annual_USD_over_first_20_years':add_eac,
          'increment_USD_per_operational_net_tCO2e':add_eac/(net*1e6),
          'scope':'Additional land rent, monitoring operation and building repairs/insurance; 20-year base engineering charges held at 8%; no post-horizon asset renewal or closure'})
with (results/'post20_rent_monitoring_upkeep_sensitivity.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=care[0]);w.writeheader();w.writerows(care)

assert abs(rows[0]['conditional_additional_balance_MtCO2e']-net)<1e-9
assert abs(rows[0]['USD_per_conditional_tCO2e']-s['levelized_USD_per_modeled_net_tCO2'])<1e-9
print(json.dumps({'gross_MtCO2':gross,'counterfactual':rows,'care':care},indent=2))
