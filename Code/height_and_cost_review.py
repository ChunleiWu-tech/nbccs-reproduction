"""Reconcile the5m scenario and expose evidence gaps separately from arithmetic."""
from pathlib import Path
import json,hashlib,csv
import numpy as np,pandas as pd
O=Path(__file__).resolve().parents[1];T=O/'Results';E=json.loads((O/'Code/engineering_parameters.json').read_text(encoding='utf-8'))
s=json.loads((T/'spatial_optimization_summary.json').read_text(encoding='utf-8'))
s.pop('discounted_book_value_inventory_factor',None)
s.pop('maintenance_average_investment_fraction',None)
s['height_price_match_status']=E.get('height_price_match_status','Height and construction price remain a transferred planning scenario')
(T/'spatial_optimization_summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
a=pd.read_csv(T/'full_source_assignments.csv');ab=a[a.aboveground]
area=float((ab.active_area_ratio*ab.assigned_retained_tco2).sum());vol=area*5
prices=[['Site preparation and compaction',5.,'Lingqiu2022','1200m2 x5CNY/m2 =6000CNY'],['Concrete floor and column foundations',63.,'Lingqiu2022','216m3 x350CNY/m3 /1200m2'],['Floor/foundation labor',12.,'Lingqiu2022','1200m2 x12CNY/m2; source prose has a unit typo'],['Steel frame and roof',370.,'Lingqiu2022','1200m2 x370CNY/m2'],['Fire-protection budget transfer',168000/10597,'Xintian2023 PDF56 printed53','168000CNY /10597m2; source6sets x28000CNY/set; area normalization is a budget proxy']]
pd.DataFrame(prices,columns=['item','CNY_per_covered_m2','source','calculation']).to_csv(T/'canopy_official_price_items.csv',index=False,encoding='utf-8-sig')
rows=[]
for h in [4,5,7.5,10]:
 rows.append({'effective_stack_m':h,'fixed_aboveground_volume_m3_per_annual_cohort':vol,'covered_m2_per_annual_cohort':vol/h,'relative_footprint_to_5m':5/h,'minimum_eave_from_OSU_clearance_m':h+.6096,'height_budget_status':'Principal planning scenario; exact structural/module performance not certified' if h==5 else 'Geometry-only comparison; no matched higher/lower shed and handling quotation; no cost advantage claimed','canopy_unit_price_transferred_to_this_height':h==5})
pd.DataFrame(rows).to_csv(T/'height_geometry_comparison.csv',index=False,encoding='utf-8-sig')
# Renewal sensitivity at15years: five earliest cohorts renew within the common
# evaluation end (opening times15..19). Do not add20years after each new cohort.
r=.08;D=sum((1+r)**(-y) for y in range(1,21));I=area*E['construction_subtotal_CNY_per_covered_m2']/E['CNY_per_USD']
renew=I*(1+E['engineering_services_and_reserve_rate'])*sum((1+r)**(-y) for y in range(15,20))/D
net=s['annualized_modeled_net_MtCO2']*1e6
life={'principal_budget_service_life_years':20,'basis':'OSU typical farm-building15-20year range; budgeting scenario, not certification','sensitivity_service_life_years':15,'replacement_years_within_common_horizon':[15,16,17,18,19],'annualized_replacement_cost_USD':renew,'increment_USD_per_operational_net_tCO2':renew/net,'total_priced_budget_USD_per_operational_net_tCO2':s['levelized_USD_per_modeled_net_tCO2']+renew/net,'allocation':'5m principal allocation held fixed; not separately optimized','same_unit_replacement_price':True,'no_duplicate_depreciation':True}
(T/'canopy_lifetime_sensitivity.json').write_text(json.dumps(life,ensure_ascii=False,indent=2),encoding='utf-8')
st=pd.read_csv(T/'hybrid_cost_stages.csv');ledger=pd.read_csv(T/'independent_annual_inventory_cashflow.csv')
eac=ledger.discounted_cost_USD.sum()/D
assert np.isclose(eac,st.annualized_cost_usd.sum(),rtol=1e-12)
assert np.isclose(eac,a.annualized_cost_usd.sum(),rtol=1e-12)
gate={'stack_height_m':5,'source_inventory_removed_tCO2':0,'priced_stage_count':len(st),'assignment_stage_cashflow_reconciliation_pass':True,'EAC_billion_USD':eac/1e9,'priced_budget_USD_per_operational_net_tCO2':eac/net,'all_required_costs_within_specified_process_boundary_closed':True,'final_full_cost_certified':False,'unresolved_requirements_within_priced_boundary':[],'excluded_activities':E['boundary_excluded_activities'],'boundary_conditions':E['boundary_conditions'],'reason':'All14 modeled cost stages have explicit quantities and prices. Services and contingency use a disclosed source-budget ratio. Boundary closure does not certify an installed project or establish that5m stacking needs no handling.','permit_describing_as_closed_process_boundary_cost':True,'permit_describing_as_final_full_installed_cost':False,'common_financial_boundary':'Original20years,8%; common machines retain original10year replacement and residual/repair/insurance; both routes end at year20'}
(T/'cost_closure_gate.json').write_text(json.dumps(gate,ensure_ascii=False,indent=2),encoding='utf-8')
pd.DataFrame(columns=['requirement','status','zero_cost_assumed']).to_csv(T/'unpriced_site_requirements.csv',index=False,encoding='utf-8-sig')
sources=[{'input':'Civil works and canopy','value':'450CNY/m2','source':'Lingqiu2022 itemized public budget','url':E['quote_url'],'scope':'Site preparation5+concrete63+civil labor12+frame/roof370; no duplicate foundation, tax or installation charge; not a settled project or height-certified sealed design'}, {'input':'Fire budget and height context','value':'168000/10597=15.853543CNY/m2; minimum eave6.5m','source':'Xintian2023 plan PDF37 and56','url':'https://www.xt.gov.cn/xtnyncj/0300/202412/f79bc389db3b46a89bf5712c2d8cff59/files/a4f4eff4010041ae8ef73ec071b0c681.pdf','scope':'Six fire sets budget; area transfer is a model allowance, not a fire design'}, {'input':'Building upkeep','value':'repair0.7%+insurance0.3% of initial investment annually;15-20year typical building life;2ft clearance','source':'OSU BAE1716','url':'https://extension.okstate.edu/fact-sheets/round-bale-hay-storage','scope':'Transfer budget rates; no US tax or additional depreciation; no previous unrelated5year warranty credit'}, {'input':'Independent height/price check','value':'6.15m building;6000m2;2832704.85CNY total estimate','source':'Jiayuguan2022 owner procurement announcement','url':'https://manage.gsei.com.cn/index.php/cms/item-view-id-382185-page-1','scope':'Building height is not eave clearance. Independent comparison only, not averaged or added to Lingqiu'}, {'input':'Common prices','value':'11shared groups unchanged','source':'Original underground process','url':'Inputs/Original_process/original_low_process.py','scope':'Actual route quantities and destination rent applied; no separate aboveground transport premium'}, {'input':'Engineering services and reserve','value':'(63.05+8.81)/817.77 of added civil/fire capital','source':'Hongsibu2021 approved agricultural-project estimate','url':E['engineering_services_source_url'],'scope':'Transferred aggregate budget ratio, including management, supervision, estimate/settlement/final accounts, soil conservation, environmental assessment, survey/design/review and contingency. No corresponding drainage/electric/road works are transferred.'}]
pd.DataFrame(sources).to_csv(T/'engineering_source_register.csv',index=False,encoding='utf-8-sig')
manifest=[]
for p in sorted((O/'Inputs/Engineering_primary').iterdir()):
 if p.is_file():manifest.append({'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size})
pd.DataFrame(manifest).to_csv(T/'engineering_source_files_sha256.csv',index=False,encoding='utf-8-sig')
status=gate|{'canopy_construction_budget_CNY_m2':E['construction_subtotal_CNY_per_covered_m2'],'price_threshold_used_as_constraint':False,'fig6_panels':['cost and components','destination storage route','transport','cumulative land capacity'],'original_net_maps_location':'SI Note6.2;S14/S15'}
(T/'engineering_cost_acceptance_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(gate,ensure_ascii=False,indent=2))

items=[('Construction management',8.18),('Construction supervision',9.81),('Control estimate and bill of quantities',4.09),('Completion settlement review',4.09),('Final accounts preparation and review',1.64),('Soil and water conservation',4.50),('Environmental assessment',4.91),('Geological survey',4.09),('Design',20.44),('Design review',1.31)]
rows=[{'item':k,'source_amount_10000_CNY':v,'source_construction_base_10000_CNY':817.77,'item_ratio_for_diagnostic_only':v/817.77} for k,v in items]
rows += [{'item':'Published other-fee total used in model','source_amount_10000_CNY':63.05,'source_construction_base_10000_CNY':817.77,'item_ratio_for_diagnostic_only':63.05/817.77},{'item':'Published contingency budget','source_amount_10000_CNY':8.81,'source_construction_base_10000_CNY':817.77,'item_ratio_for_diagnostic_only':8.81/817.77}]
pd.DataFrame(rows).to_csv(T/'engineering_services_source_items.csv',index=False,encoding='utf-8-sig')
# Published rounded subitems sum63.06; adopt explicit total63.05 once rather than silently changing the primary source.
(T/'engineering_services_ratio_audit.json').write_text(json.dumps({'source_date':'2021-06-29','source_url':E['engineering_services_source_url'],'published_construction_10000_CNY':817.77,'published_other_fees_10000_CNY':63.05,'rounded_other_subitems_sum_10000_CNY':sum(v for k,v in items),'rounding_difference_10000_CNY':sum(v for k,v in items)-63.05,'published_contingency_10000_CNY':8.81,'adopted_combined_ratio':71.86/817.77,'adopted_additional_CNY_per_covered_m2':E['construction_subtotal_CNY_per_covered_m2']*71.86/817.77,'applies_only_to_added_civil_fire_capital':True,'ongoing_repair_insurance_applies_to_services_or_reserve':False,'empirically_validated_site_fee':False},indent=2),encoding='utf-8')
