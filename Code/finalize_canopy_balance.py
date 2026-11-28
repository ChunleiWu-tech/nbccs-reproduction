"""Principal operational net; unsupported canopy embodied emissions are not zero.
Industrial material factors are used only for supplementary transfer sensitivity.
"""
from pathlib import Path
import json,numpy as np,pandas as pd
O=Path(__file__).resolve().parents[1];T=O/'Results'
a=pd.read_csv(T/'full_source_assignments.csv');p=T/'spatial_optimization_summary.json'
s=json.loads(p.read_text(encoding='utf-8'));e=json.loads((O/'Code/engineering_parameters.json').read_text(encoding='utf-8'))
assert a['Building structural materials_ghg_kg_per_retained_tco2'].eq(0).all()
net=float(a.annualized_modeled_net_tco2.sum());area=float((a.active_area_ratio*a.assigned_retained_tco2*a.aboveground).sum())
cost=float(a.annualized_cost_usd.sum())
st=pd.read_csv(T/'hybrid_cost_stages.csv');# Keep explicitly priced canopy repair and insurance.
assert len(st)==14 and np.isclose(st.annualized_cost_usd.sum(),cost)
st.to_csv(T/'hybrid_cost_stages.csv',index=False,encoding='utf-8-sig')
s.update(annualized_modeled_net_MtCO2=net/1e6,annualized_modeled_operational_net_MtCO2=net/1e6,
 levelized_USD_per_modeled_net_tCO2=cost/net,building_material_production_MtCO2e_per_year=None,
 aboveground_new_covered_area_m2_per_year=area,building_material_factor_kgCO2e_per_building_m2=None,
 building_material_factor_source='No matched canopy material inventory;267.1kgCO2e/m2 factory value is sensitivity-only',
 cost_ratio_definition='Equivalent annual quantified expenditure / undiscounted mean annual operational net removal over20-year planning horizon',
 known_cost_stage_count=14,cost_status=e['cost_status'],cost_complete=True,process_boundary_cost_complete=True,full_installed_project_cost_certified=False,
 emissions_boundary='Quantified collection, transport, below-ground earthwork, injection, compaction, and monitoring only; dedicated drainage, connection infrastructure and separate handling are outside the specified scenario. Canopy, liner/equipment manufacture, fuel supply, land-carbon changes and additional preservation methane remain unquantified.',
 unpriced_site_requirements=e['unpriced_site_requirements'],upkeep_basis=e['building_upkeep_basis'],
 construction_cost_CNY_per_covered_m2_including_VAT=e['construction_subtotal_CNY_per_covered_m2'],
 cost_boundary=e['cost_status'],
 canopy_source_url=e['quote_url'],canopy_price_status='Public itemized project budget plus separately sourced fire allowance; not final settlement or national average',
 canopy_asset_life_years=e['book_life_years'],canopy_included_maintenance_years=0,
 physical_carbon_discounted=False,physical_GHG_mean_inventory_factor=10.5)
p.write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
factors=np.linspace(0,560,113)
pd.DataFrame({'construction_factor_kgCO2e_per_m2':factors,
 'modeled_annualized_net_MtCO2':net/1e6-area*factors/1e9,
 'levelized_USD_per_modeled_net_tCO2':cost/(net-area*factors/1000),
 'status':'Transferred industrial-factor sensitivity only;0means unquantified principal boundary, not evidence of zero canopy emissions'}).to_csv(T/'construction_factor_sensitivity.csv',index=False,encoding='utf-8-sig')
pd.DataFrame([{'source':'Zhao et al2025 Table2','DOI':'10.1016/j.jobe.2025.114372','industrial_mean_kgCO2e_m2':267.1,'source_SD':18.7,'factory_sample_count':9,'principal_canopy_factor':False,'scope':'Supplementary unvalidated transfer sensitivity only; not a rain-canopy measurement'}]).to_csv(T/'construction_GHG_source.csv',index=False,encoding='utf-8-sig')
print(json.dumps({k:s[k] for k in ['annualized_modeled_net_MtCO2','annualized_modeled_cost_billion_USD','levelized_USD_per_modeled_net_tCO2','aboveground_retained_MtCO2']},indent=2))
