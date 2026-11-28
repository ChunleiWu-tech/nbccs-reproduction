"""Independent physical-activity and year-by-year equivalent-expenditure reconciliation."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
O=Path(__file__).resolve().parents[1];T=O/'Results'
a=pd.read_csv(T/'full_source_assignments.csv');s=pd.read_csv(O/'Inputs/township_full_inventory.csv').set_index('source_id')
d=pd.read_csv(O/'Inputs/planning_destination_cells.csv').set_index('destination_id')
ep=json.loads((O/'Code/engineering_parameters.json').read_text(encoding='utf-8'))
summary=json.loads((T/'spatial_optimization_summary.json').read_text(encoding='utf-8'))
w=a.assigned_retained_tco2.to_numpy();above=a.aboveground.to_numpy();src=s.loc[a.source_id];dest=d.loc[a.destination_id]
species=['稻谷','小麦','玉米','其他秸秆','林业生长'];dens=[.2,.2,.2,.2,.26]
v=sum(src[k].to_numpy()/r for k,r in zip(species,dens))/src.retained_tco2.to_numpy()
area=v/np.where(above,ep['aboveground_effective_height_m'],ep['belowground_depth_m'])
wet=src.wet_total_t.to_numpy()/src.retained_tco2.to_numpy()
pore=sum(src[k].to_numpy()/r*(1-r/1.5) for k,r in zip(species,dens))/src.retained_tco2.to_numpy()
np.testing.assert_allclose(area,a.active_area_ratio,rtol=1e-12)
np.testing.assert_allclose(a.aboveground,src.groundwater_sensitive.to_numpy()|dest.groundwater_sensitive.to_numpy())
assert (~dest.groundwater_unknown).all() and (~dest.head_DEM_incompatible).all()
ef=2.68+38.6*(.0032*25+.0006*298)/1000
terms={'Collection':wet/2.9*2.8*ef,'Transport':wet*a.road_km.to_numpy()*.02*ef,
 'Excavation':np.where(above,area*ep['foundation_excavation_m3_per_covered_m2'],v)/165*25*ef,'Nitrogen injection':pore*.225*.6,
 'Compaction':area*5/9000*22*ef,
 'Monitoring':area*a.monitor_devices_per_active_m2.to_numpy()*.6*8760*.6*10.5,
 'Building structural materials':np.zeros(len(a))}
G={k:float(np.dot(w,x)/1e9) for k,x in terms.items()}
for k,x in terms.items():np.testing.assert_allclose(x,a[k+'_ghg_kg_per_retained_tco2'],rtol=1e-12,atol=1e-10)
G.pop('Building structural materials')
net=w.sum()/1e6-sum(G.values());np.testing.assert_allclose(net,summary['annualized_modeled_net_MtCO2'],rtol=1e-12)
st=pd.read_csv(T/'hybrid_cost_stages.csv').set_index('stage').annualized_cost_usd
F=summary['discounted_cumulative_inventory_factor']
rate=summary['discount_rate'];years=summary['project_years'];timing=1+rate
annual_land=float(np.dot(w,area*np.where(above,1.5,1)*dest.land_rent_usd_m2_year.to_numpy()))
annual_monitor=st['Monitoring operation']/F
annual_upkeep=new_upkeep=st['Aboveground building upkeep']/F
new_civil=float(np.dot(w,np.where(above,area*ep['construction_subtotal_CNY_per_covered_m2']/7.1428,0)))
new_services=new_civil*ep['engineering_services_and_reserve_rate']
np.testing.assert_allclose(new_services*timing,st['Engineering services and reserve'],rtol=1e-12)
new_monitor=float(np.dot(w,area*a.monitor_devices_per_active_m2.to_numpy()*25000/7.1428))
np.testing.assert_allclose(new_civil*timing,st['Aboveground construction'],rtol=1e-12)
np.testing.assert_allclose(new_monitor*timing,st['Monitoring installation'],rtol=1e-12)
# Common reusable-machinery charges are already annual equivalents from the
# original capital/replacement/residual calculation, not new cash capital.
annual_flow=st.drop(['Land lease','Monitoring operation','Monitoring installation','Aboveground construction','Aboveground building upkeep','Engineering services and reserve'],errors='ignore').sum()
rows=[]
for y in range(years+1):
    opening_capital=(new_civil+new_monitor+new_services) if y<years else 0.0
    continuing=annual_flow+y*(annual_land+annual_monitor+annual_upkeep) if y>0 else 0.0
    cost=opening_capital+continuing
    discount=(1+rate)**(-y)
    ghg=(sum(G.values())-G['Monitoring']+G['Monitoring']/10.5*y) if y>0 else 0.0
    input_carbon=w.sum() if y>0 else 0.0
    rows.append({'year':y,'retained_input_tCO2':input_carbon,'physical_GHG_tCO2e':ghg*1e6,
      'modeled_net_tCO2':input_carbon-ghg*1e6,'new_capacity_opening_capital_USD':opening_capital,
      'annual_equivalent_common_and_continuing_expenditure_USD':continuing,
      'equivalent_expenditure_USD':cost,'discount_factor':discount,'discounted_cost_USD':cost*discount,
      'occupied_cohorts':y,'new_capital_cohort':y+1 if y<years else 0})
ledger=pd.DataFrame(rows);ledger.to_csv(T/'independent_annual_inventory_cashflow.csv',index=False,encoding='utf-8-sig')
annuity=sum((1+rate)**(-y) for y in range(1,years+1))
eac=ledger.discounted_cost_USD.sum()/annuity
np.testing.assert_allclose(eac,st.sum(),rtol=1e-12)
np.testing.assert_allclose(ledger.modeled_net_tCO2.sum()/years/1e6,net,rtol=1e-12)
report={'retained_input_MtCO2_per_year':w.sum()/1e6,'GHG_MtCO2e_per_year':G,'GHG_total_MtCO2e_per_year':sum(G.values()),
 'mean_annual_modeled_net_MtCO2':net,'EAC_billion_USD':eac/1e9,'USD_per_mean_annual_modeled_net_tCO2':eac/(net*1e6),
 'source_mass_residual_max_tCO2':float((a.groupby('source_id').assigned_retained_tco2.sum()-s.retained_tco2).abs().max()),
 'head_DEM_incompatible_destinations_assigned':int(dest.head_DEM_incompatible.sum()),
 'all_scalar_balance_checks_pass':True,
 'common_financial_evaluation_years':years,'discount_rate':rate,
 'new_capacity_capital_payment_years':'0..19; original t=0 investment convention extended to each cohort',
 'continuing_operation_payment_years':'1..20',
 'new_capacity_capital_EAC_multiplier':timing,
 'common_machinery_cashflow_basis':'Original annual-equivalent capital/replacement/residual and insurance/maintenance charges retained','physical_carbon_discounted':False,'cost_status':ep['cost_status'],
 'unpriced_site_requirements':ep['unpriced_site_requirements'],
 'unquantified_canopy_material_emissions_MtCO2e_per_year':None,
 'reported_net_scope':'Quantified operational net, not full life-cycle net removal',
 'hydrology_status':'Depth-compatible regional-head screening scenario, not validation of unconfined water table or site hydrology'}
(T/'national_balance_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))

route=a.groupby('route')[['assigned_retained_tco2','annualized_modeled_net_tco2','annualized_cost_usd','occupied_20yr_m2']].sum()
route['usd_per_retained_tco2']=route.annualized_cost_usd/route.assigned_retained_tco2
route['usd_per_modeled_net_tco2']=route.annualized_cost_usd/route.annualized_modeled_net_tco2
route.to_csv(T/'route_weighted_cost_balance.csv',encoding='utf-8-sig')
