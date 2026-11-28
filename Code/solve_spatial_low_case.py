"""Full-source conditional spatial strategy, one low-cost economic case.

Expands beyond the preferred 5-km distance where necessary; environmental
exclusions remain fixed. Costs and stewardship follow a 20-year cohort ledger.
Regional groundwater screening does not certify shallow-water/flood safety.
The principal operational net includes quantified direct operations only.
Additional materials, preservation methane and post-horizon liabilities remain unquantified.
"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,hstack,eye,csr_matrix
sys.stdout.reconfigure(encoding='utf-8')
O=Path(__file__).resolve().parents[1]
I=O/'Inputs';T=O/'Results'
s=pd.read_csv(I/'township_full_inventory.csv');d=pd.read_csv(I/'planning_destination_cells.csv')
e=pd.read_csv(I/'candidate_transport_edges.csv',usecols=['source_id','destination_id','total_road_equivalent_km'])
c=pd.read_csv(T/'low_case_county_process_costs.csv').set_index('county_id')
sp=['稻谷','小麦','玉米','其他秸秆','林业生长'];rho=[.2,.2,.2,.2,.26]
fx=7.1428;years=20;rate=.08;discount=(1+rate)**(-np.arange(1,years+1))
D=float(discount.sum());F=float((discount*np.arange(1,years+1)).sum()/D)
engineering=json.loads((Path(__file__).parent/'engineering_parameters.json').read_text(encoding='utf-8'))
cohort_year=np.arange(1,years+1)
# Published Sahoo Eq.12 lifetime-average investment, zero salvage.
# This is an upkeep-cost proxy, not an extra depreciation cash expense.
average_investment_fraction=0.0 # No separately quoted post-warranty maintenance price
book_value_inventory=cohort_year*average_investment_fraction
book_inventory_factor=float((discount*book_value_inventory).sum()/D)
physical_inventory_factor=(years+1)/2
EF=2.68+38.6*(.0032*25+.0006*298)/1000
building=engineering['construction_subtotal_CNY_per_covered_m2']/fx
s['wet_ratio']=s.wet_total_t/s.retained_tco2
s['dry_ratio']=s.dry_total_t/s.retained_tco2
s['volume_ratio']=sum(s[st]/r for st,r in zip(sp,rho))/s.retained_tco2
s['pore_ratio']=sum(s[st]/r*(1-r/1.5) for st,r in zip(sp,rho))/s.retained_tco2
s['active_area_ratio']=s.volume_ratio/5.
# Common reference sealed module: 30 x 10 x 5 m; independent cells remain
# within each planning raster envelope. Geometry is a stated design scenario.
length,width=engineering['module_plan_m']
s['membrane_ratio']=s.active_area_ratio*(2+2*5*(length+width)/(length*width))
group=s.groupby('county_id')[sp+['dry_total_t','wet_total_t','retained_tco2']].sum()
group['volume']=sum(group[st]/r for st,r in zip(sp,rho));group['active_area']=group.volume/5
group['pore']=sum(group[st]/r*(1-r/1.5) for st,r in zip(sp,rho))
group['film_original']=2*group.active_area+4*np.sqrt(group.active_area)*5
common={
 'Farmer compensation':('农户支付','dry_total_t','dry_ratio'),
 'Baling':('打包成本','wet_total_t','wet_ratio'),
 'Natural drying':('干燥成本','wet_total_t','wet_ratio'),
 'Excavation':('挖掘设备','volume','volume_ratio'),
 'Membrane and installation':('膜内衬','film_original','membrane_ratio'),
 'Nitrogen injection':('注氮设备','pore','pore_ratio'),
 'Compaction':('压实设备','active_area','active_area_ratio'),
 'Land lease':('土地租赁','active_area','active_area_ratio')}
units=[]
for label,(cn,qty,ratio) in common.items():
    unit=c[cn+'_annual_usd']/group[qty]
    s[label]=s.county_id.map(unit)*s[ratio]
    units.extend({'county_id':cid,'stage':label,'common_price_usd':value,'activity_basis':qty,
        'aboveground_price_usd':value,
        'belowground_price_usd':value} for cid,value in unit.items())
# Split permanent monitoring devices from continuing operation. Device counts
# follow the source coverage; original cost contains both capital and OPEX.
devices=np.ceil(group.active_area/(50*666.7))
monitor_cap=devices*25000/fx
monitor_operation=c['监测成本_annual_usd']-monitor_cap
assert monitor_operation.ge(0).all()
s['Monitoring installation']=s.county_id.map(monitor_cap/group.active_area)*s.active_area_ratio
s['Monitoring operation']=s.county_id.map(monitor_operation/group.active_area)*s.active_area_ratio*F
s['monitor_devices_per_active_m2']=s.county_id.map(devices/group.active_area)
s['Land lease']*=F
for stage,values in [('Monitoring installation',monitor_cap/group.active_area),('Monitoring operation',(monitor_operation/group.active_area))]:
    units.extend({'county_id':cid,'stage':stage,'common_price_usd':value,'activity_basis':'active_area',
        'aboveground_price_usd':value,'belowground_price_usd':value} for cid,value in values.items())
pd.DataFrame(units).to_csv(T/'low_case_shared_activity_prices.csv',index=False,encoding='utf-8-sig')
# New capacity capital is paid at the opening of each cohort (t=0..19),
# consistent with the original equipment investment at t=0. The price
# register above holds unfinanced installed unit prices for both routes.
capital_timing_factor=1+rate
s['Monitoring installation']*=capital_timing_factor

source_cols=['source_id','county_id','retained_tco2','wet_ratio','volume_ratio','pore_ratio',
 'active_area_ratio','membrane_ratio','monitor_devices_per_active_m2','groundwater_sensitive','groundwater_unknown']+list(common)+['Monitoring installation','Monitoring operation']
e=e.merge(s[source_cols],on='source_id',validate='many_to_one')
e=e.merge(d[['destination_id','groundwater_sensitive','groundwater_unknown','available_m2','land_rent_usd_m2_year']],
 on='destination_id',suffixes=('_source','_destination'),validate='many_to_one')
e=e[~e.groundwater_unknown_destination].reset_index(drop=True)
e['aboveground']=e.groundwater_sensitive_source|e.groundwater_sensitive_destination
e['road_km']=np.maximum(2.,e.total_road_equivalent_km)
e['Transport']=e.wet_ratio*e.road_km/fx
height_ratio=engineering['belowground_depth_m']/engineering['aboveground_effective_height_m']
above=e.aboveground
earth_unit=e.Excavation/e.volume_ratio
film_unit=e['Membrane and installation']/e.membrane_ratio
e.loc[above,'active_area_ratio']*=height_ratio
for label in ['Monitoring installation','Monitoring operation']:
    e.loc[above,label]*=height_ratio
e.loc[above,'Compaction']*=height_ratio
e.loc[above,'membrane_ratio']=e.loc[above,'active_area_ratio']*(2+2*engineering['aboveground_effective_height_m']*(length+width)/(length*width))
e['Membrane and installation']=film_unit*e.membrane_ratio
e.loc[above,'Excavation']=earth_unit[above]*e.loc[above,'active_area_ratio']*engineering['foundation_excavation_m3_per_covered_m2']
e['Land lease']=e.active_area_ratio*np.where(e.aboveground,1.5,1.)*e.land_rent_usd_m2_year*F
e['Aboveground construction']=np.where(e.aboveground,e.active_area_ratio*building*capital_timing_factor,0.)
e['Aboveground building upkeep']=np.where(e.aboveground,e.active_area_ratio*building*(engineering['building_repair_rate_initial_capital']+engineering['building_insurance_rate_initial_capital'])*F,0.)
e['Engineering services and reserve']=np.where(e.aboveground,e.active_area_ratio*building*engineering['engineering_services_and_reserve_rate']*capital_timing_factor,0.)
stages=['Farmer compensation','Baling','Natural drying','Transport','Excavation',
 'Membrane and installation','Nitrogen injection','Compaction','Monitoring installation',
 'Monitoring operation','Land lease','Aboveground construction','Aboveground building upkeep','Engineering services and reserve']
e['levelized_cost_coefficient']=e[stages].sum(axis=1)
e['occupied_annual_area_coefficient']=e.active_area_ratio*np.where(e.aboveground,1.5,1.)
e['occupied_20yr_area_coefficient']=years*e.occupied_annual_area_coefficient

# Source mass is conserved exactly. Each cell shares one capacity across all
# sources, routes and accumulated annual cohorts. No unresolved/disposal sink.
missing=s[~s.source_id.isin(e.source_id)]
if len(missing):
    missing.to_csv(T/'missing_groundwater_destination_sources.csv',index=False,encoding='utf-8-sig')
    summary={'status':'infeasible_candidate_graph','source_retained_tco2':float(s.retained_tco2.sum()),
      'no_eligible_edge_sources':len(missing),'no_eligible_edge_retained_tco2':float(missing.retained_tco2.sum()),
      'inventory_removed_tco2':0.,'final_national_cost_usd_per_net_tco2':None}
    (T/'spatial_optimization_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2));sys.exit(2)
si=s.set_index('source_id').index.get_indexer(e.source_id)
dest=d.set_index('destination_id');di=dest.index.get_indexer(e.destination_id)
cols=np.arange(len(e));q=s.retained_tco2.to_numpy()
Aeq=coo_matrix((np.ones(len(e)),(si,cols)),shape=(len(s),len(e))).tocsr()
potential=np.bincount(di,weights=q[si]*e.occupied_20yr_area_coefficient,minlength=len(d))
binding=np.where(potential>dest.available_m2.to_numpy()+1e-5)[0]
reindex=np.full(len(d),-1,dtype=np.int64);reindex[binding]=np.arange(len(binding))
use=reindex[di]>=0
Aub=coo_matrix((e.occupied_20yr_area_coefficient.to_numpy()[use],(reindex[di[use]],cols[use])),shape=(len(binding),len(e))).tocsr()
print('Solving full inventory:',len(s),'sources,',len(e),'edges,',len(binding),'potentially binding cells',flush=True)
sol=linprog(e.levelized_cost_coefficient.to_numpy(),A_eq=Aeq,b_eq=q,
 A_ub=Aub,b_ub=dest.available_m2.to_numpy()[binding],bounds=(0,None),method='highs')
if not sol.success:
    # Artificial deficits identify where to enlarge the candidate graph; they
    # are never an accepted deployment solution or a reduction in potential.
    phase=linprog(np.r_[np.zeros(len(e)),np.ones(len(s))],
      A_eq=hstack([Aeq,eye(len(s),format='csr')],format='csr'),b_eq=q,
      A_ub=hstack([Aub,csr_matrix((len(binding),len(s)))],format='csr'),
      b_ub=dest.available_m2.to_numpy()[binding],bounds=(0,None),method='highs')
    if phase.success:
        deficits=phase.x[len(e):]
        queue=s.loc[deficits>1e-5,['source_id','county_id','lon','lat','retained_tco2']].copy()
        queue['diagnostic_capacity_deficit_tco2']=deficits[deficits>1e-5]
        queue.to_csv(T/'candidate_expansion_requests.csv',index=False,encoding='utf-8-sig')
        print('Candidate expansion needed:',len(queue),'source neighborhoods;',float(deficits.sum()),'tCO2 diagnostic deficit',flush=True)
    summary={'status':'capacity_graph_infeasible_or_solver_failure','solver_status':int(sol.status),
      'message':sol.message,'source_retained_tco2':float(q.sum()),'inventory_removed_tco2':0.,
      'nearest_candidates_per_source':int(pd.read_csv(I/'candidate_transport_edges.csv',usecols=['source_id']).groupby('source_id').size().max())}
    (T/'spatial_optimization_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2));sys.exit(3)
x=sol.x
np.testing.assert_allclose(Aeq@x,q,rtol=1e-8,atol=1e-4)
occupied=np.bincount(di,weights=x*e.occupied_20yr_area_coefficient,minlength=len(d))
assert np.all(occupied<=dest.available_m2.to_numpy()+1e-2)
a=e.loc[x>1e-8].copy();a['assigned_retained_tco2']=x[x>1e-8]
a['route']=np.where(a.aboveground,'above_ground','below_ground')
a['expansion_beyond_preferred_5km']=a.road_km.gt(5.+1e-8)
a['expansion_reason']=np.where(a.expansion_beyond_preferred_5km,'minimum-cost feasible allocation outside preferred near-source range','within preferred near-source range')

def ghg_parts(frame):
    return {
      'Collection':frame.wet_ratio*(2.8/2.9)*EF,
      'Transport':frame.wet_ratio*frame.road_km*.02*EF,
      'Excavation':np.where(frame.aboveground,frame.active_area_ratio*engineering['foundation_excavation_m3_per_covered_m2'],frame.volume_ratio)/165*25*EF,
      'Nitrogen injection':frame.pore_ratio*.225*.6,
      'Compaction':frame.active_area_ratio*5/9000*22*EF,
      'Monitoring':frame.active_area_ratio*frame.monitor_devices_per_active_m2*.6*8760*.6*physical_inventory_factor,
      'Building structural materials':np.where(frame.aboveground,frame.active_area_ratio*engineering['construction_material_proxy_kgCO2e_per_covered_m2'],0.)}
ghg=ghg_parts(a)
for name,value in ghg.items():a[name+'_ghg_kg_per_retained_tco2']=value
a['operational_deduction_kg_per_retained_tco2']=sum(ghg.values())
a['annualized_modeled_net_tco2']=a.assigned_retained_tco2*(1-a.operational_deduction_kg_per_retained_tco2/1000)
a['annualized_cost_usd']=a.assigned_retained_tco2*a.levelized_cost_coefficient
a['occupied_20yr_m2']=a.assigned_retained_tco2*a.occupied_20yr_area_coefficient
net=float(a.annualized_modeled_net_tco2.sum());cost=float(a.annualized_cost_usd.sum())
stage_rows=[{'stage':name,'annualized_cost_usd':float((a[name]*a.assigned_retained_tco2).sum()),
 'usd_per_annualized_modeled_net_tco2':float((a[name]*a.assigned_retained_tco2).sum()/net)} for name in stages]
np.testing.assert_allclose(sum(v['annualized_cost_usd'] for v in stage_rows),cost,rtol=1e-12)
pd.DataFrame(stage_rows).to_csv(T/'hybrid_cost_stages.csv',index=False,encoding='utf-8-sig')
a.to_csv(T/'full_source_assignments.csv',index=False,encoding='utf-8-sig')
aggregated=a.groupby('county_id').agg(retained_tco2=('assigned_retained_tco2','sum'),
 net_tco2=('annualized_modeled_net_tco2','sum'),annualized_cost_usd=('annualized_cost_usd','sum'),
 occupied_20yr_m2=('occupied_20yr_m2','sum'))
for route in ['above_ground','below_ground']:
    aggregated[route+'_retained_tco2']=a.loc[a.route.eq(route)].groupby('county_id').assigned_retained_tco2.sum().reindex(aggregated.index).fillna(0)
aggregated['usd_per_net_tco2']=aggregated.annualized_cost_usd/aggregated.net_tco2.where(aggregated.net_tco2.gt(0))
aggregated.to_csv(T/'full_source_county_results.csv',encoding='utf-8-sig')
dest['occupied_20yr_m2']=occupied
dest[dest.occupied_20yr_m2.gt(0)].to_csv(T/'occupied_destination_cells.csv',encoding='utf-8-sig')
wet_weights=a.assigned_retained_tco2*a.wet_ratio
summary={'status':'optimal_conditional_planning_allocation','scenario':'own-collection natural-drying low-cost case only',
 'source_retained_tco2':float(q.sum()),'assigned_retained_tco2':float(a.assigned_retained_tco2.sum()),
 'inventory_removed_tco2':0.,'annualized_modeled_operational_net_MtCO2':net/1e6,
 'annualized_modeled_cost_billion_USD':cost/1e9,'levelized_USD_per_modeled_net_tCO2':cost/net,
 'aboveground_retained_MtCO2':float(a.loc[a.aboveground,'assigned_retained_tco2'].sum()/1e6),
 'belowground_retained_MtCO2':float(a.loc[~a.aboveground,'assigned_retained_tco2'].sum()/1e6),
 'occupied_20yr_km2':float(a.occupied_20yr_m2.sum()/1e6),
 'occupied_cells':int(dest.occupied_20yr_m2.gt(0).sum()),
 'outside_preferred_5km_retained_percent':float(a.loc[a.expansion_beyond_preferred_5km,'assigned_retained_tco2'].sum()/q.sum()*100),
 'transport_wet_mass_weighted_mean_km':float(np.average(a.road_km,weights=wet_weights)),
 'transport_maximum_km':float(a.road_km.max()),
 'project_years':years,'discount_rate':rate,'new_capacity_capital_timing_factor':capital_timing_factor,
 'capital_payment_dates':'Opening of cohorts at t=0..19; ongoing expenditures at t=1..20',
 'financial_horizon_basis':'Same20-year common evaluation end as original underground model; no carbon release or permanent-care funding implied','discounted_cumulative_inventory_factor':F,
 'physical_GHG_mean_inventory_factor':physical_inventory_factor,'physical_carbon_discounted':False,
 'aboveground_effective_height_m':engineering['aboveground_effective_height_m'],'belowground_depth_m':5.,'membrane_module_plan_m':engineering['module_plan_m'],
 'discounted_book_value_inventory_factor':book_inventory_factor,
 'maintenance_average_investment_fraction':average_investment_fraction,
 'maintenance_basis':engineering['building_upkeep_basis'],
 'engineering_configuration':engineering['configuration'],'cost_status':engineering['cost_status'],
 'source_mass_max_residual_tco2':float(np.abs(Aeq@x-q).max()),
 'cell_capacity_max_excess_m2':float(np.maximum(0,occupied-dest.available_m2.to_numpy()).max()),
 'cost_boundary':'quantified original process stages + source-based aboveground construction/upkeep/services and reserve + 20-year cohort lease/monitoring; no claim of post-horizon liability closure',
 'emissions_boundary':'quantified direct collection/transport/operation plus cumulative monitoring; no invented building/liner embodied or fuel-supply emissions; source retained carbon assumes preservation',
 'spatial_claim':'original land-fraction planning assumption with whole-cell ecological-function/reserve exclusion; groundwater screening indicator; not permitted parcels or demonstrated engineering safety',
 'optimality_scope':'supplied nearest-candidate graph; exact LP mass/capacity constraints, no facility fixed-charge integer decisions'}
(T/'spatial_optimization_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
# Same full source and single economic scenario, without above-ground or
# environmental siting restrictions: supplementary operational-net reference.
baseline=s.copy();base_dist=pd.read_excel(O/'Inputs/Original_process/original_county_engineering.xlsx',sheet_name='距离信息(道路口径)').set_index('county_id')
km=sum(baseline[st]/(.75 if st=='林业生长' else .8)*baseline.county_id.map(base_dist['distance_'+st]).fillna(0) for st in sp)/baseline.wet_total_t
baseline['road_km']=km;baseline['aboveground']=False
baseline['Transport']=baseline.wet_ratio*km/fx
baseline['annualized_cost_usd']=baseline.retained_tco2*baseline[list(common)+['Transport','Monitoring installation','Monitoring operation']].sum(axis=1)
base_ghg=sum(ghg_parts(baseline).values())
baseline['annualized_net_tco2']=baseline.retained_tco2*(1-base_ghg/1000)
baseline['occupied_20yr_m2']=baseline.active_area_ratio*baseline.retained_tco2*years
baseline_county=baseline.groupby('county_id').agg(retained_tco2=('retained_tco2','sum'),net_tco2=('annualized_net_tco2','sum'),annualized_cost_usd=('annualized_cost_usd','sum'),occupied_20yr_m2=('occupied_20yr_m2','sum'))
baseline_county['usd_per_net_tco2']=baseline_county.annualized_cost_usd/baseline_county.net_tco2.where(baseline_county.net_tco2.gt(0))
baseline_county.to_csv(T/'full_source_no_aboveground_reference.csv',encoding='utf-8-sig')
summary['no_aboveground_reference']={'annualized_modeled_operational_net_MtCO2':float(baseline.annualized_net_tco2.sum()/1e6),
 'annualized_modeled_cost_billion_USD':float(baseline.annualized_cost_usd.sum()/1e9),
 'levelized_USD_per_modeled_net_tCO2':float(baseline.annualized_cost_usd.sum()/baseline.annualized_net_tco2.sum()),
 'occupied_20yr_km2':float(baseline.occupied_20yr_m2.sum()/1e6)}
(T/'spatial_optimization_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
