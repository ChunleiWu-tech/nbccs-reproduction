"""Source-anchored cases and parameter response; no baseline package mutations."""
from pathlib import Path
import csv, hashlib, json, math, sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
O=Path(__file__).resolve().parents[1]; R=O/'Results'; R.mkdir(exist_ok=True)
B=O.parent
P=json.loads((O/'Inputs/literature_parameters.json').read_text(encoding='utf-8'))
s=pd.read_csv(B/'Inputs/refined_source_inventory.csv')
a=pd.read_csv(B/'Results/full_source_assignments.csv')
assert s.source_id.is_unique
carbon_f=.47*s['林业生长']
carbon_a=.45*s[['稻谷','小麦','玉米','其他秸秆']].sum(axis=1)
s['fshare']=carbon_f/(carbon_f+carbon_a)
assert s.fshare.between(0,1).all()
m=a.merge(s[['source_id','fshare']],on='source_id',validate='many_to_one')
assert len(m)==len(a) and m.fshare.notna().all()
np.testing.assert_allclose(a.groupby('source_id').assigned_retained_tco2.sum().reindex(s.source_id),
                          s.retained_tco2,rtol=1e-12,atol=1e-7)
eta_ref=P['reference_eta']
raw={};split=[]
for route,g in m.groupby('route'):
    f=float((g.assigned_retained_tco2*g.fshare).sum())
    ag=float(g.assigned_retained_tco2.sum())-f
    for feed,q in [('agriculture',ag),('forestry',f)]:
        raw[(route,feed)]=q/eta_ref
        split.append({'route':route,'feedstock':feed,'reference_retained_tCO2':q,
                      'normalized_carbon_index_tCO2':q/eta_ref})
ba=sum(v for (route,feed),v in raw.items() if feed=='agriculture')
bf=sum(v for (route,feed),v in raw.items() if feed=='forestry')
nat=json.loads((B/'Results/national_balance_audit.json').read_text(encoding='utf-8'))
systems={}
for row in pd.read_csv(B/'Results/underground_three_scenario_summary.csv').itertuples():
    systems['underground_'+row.scenario]={'E':row.operating_GHG_MtCO2e*1e6,
      'C':row.EAC_billion_USD*1e9,'reference_net':row.net_MtCO2e*1e6,
      'reference_unit_cost':row.USD_per_net_tCO2e}
systems['mixed']={'E':nat['GHG_total_MtCO2e_per_year']*1e6,
  'C':nat['EAC_billion_USD']*1e9,'reference_net':nat['mean_annual_modeled_net_MtCO2']*1e6,
  'reference_unit_cost':nat['USD_per_mean_annual_modeled_net_tCO2']}

def save(name,rows):
    with (R/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def response(name,ea,ef,q=0.):
    assert 0<=ea<=1 and 0<=ef<=1 and 0<=q<=1
    retained=ba*ea+bf*ef
    lost=ba*(1-ea)+bf*(1-ef)
    methane_extra=lost*16/44*q*25  # Existing biogenic CH4 GWP100 convention.
    net=retained-systems[name]['E']-methane_extra
    return {'system':name,'eta_agriculture_at_common_H':ea,'eta_forestry_at_common_H':ef,
      'lost_C_fraction_escaping_as_CH4_C':q,'retained_MtCO2':retained/1e6,
      'operating_GHG_MtCO2e':systems[name]['E']/1e6,'additional_storage_CH4_MtCO2e':methane_extra/1e6,
      'conditional_net_MtCO2e':net/1e6,'fixed_20yr_EAC_billion_USD':systems[name]['C']/1e9,
      'USD_per_conditional_net_tCO2e':systems[name]['C']/net if net>0 else None,
      'net_positive':net>0}

save('feedstock_route_carbon_split.csv',split)
base_checks={}
for name,sysdata in systems.items():
    v=response(name,eta_ref,eta_ref)
    np.testing.assert_allclose(v['conditional_net_MtCO2e']*1e6,sysdata['reference_net'],rtol=1e-12)
    np.testing.assert_allclose(v['USD_per_conditional_net_tCO2e'],sysdata['reference_unit_cost'],rtol=1e-12)
    base_checks[name]=True

# Finite-time landfill analogue; assumes normalized DOC pool / initial carbon=1.
# It is not a fit to dry sealed-module observations. No new carbon probability
# distribution or national climatic assignment is inferred.
ip=P['ipcc_2019']; d0=ip['DOCf_wood_default']
dlo=d0*(1-ip['DOCf_wood_relative_uncertainty']); dhi=d0*(1+ip['DOCf_wood_relative_uncertainty'])
def retained_fraction(d,k,t):return 1-d*(-math.expm1(-k*t))
fod=[];fod_snapshots=[]
for climate in ip['climates']:
    for kind,d,k in [('default',d0,climate['k_per_year']),
                     ('high_retention_corner',dlo,climate['k_min']),
                     ('low_retention_corner',dhi,climate['k_max'])]:
        for t in range(101):
            eta=retained_fraction(d,k,t)
            row={'climate_case':climate['id'],'parameter_case':kind,'DOCf':d,'k_per_year':k,
                 'age_years':t,'eta_carbon_analogue':eta,
                 'scope':'landfill analogue with normalized DOC/initial carbon=1; no project fit'}
            fod.append(row)
            if t in (20,100):fod_snapshots.append(row.copy())
save('IPCC_finite_time_retention_analogue.csv',fod)
save('IPCC_retention_at_20_and_100_years.csv',fod_snapshots)

horizon_summary=[]
for horizon in (20,100):
    selected_age=[row for row in fod_snapshots if row['age_years']==horizon]
    defaults=[row['eta_carbon_analogue'] for row in selected_age if row['parameter_case']=='default']
    corners=[row['eta_carbon_analogue'] for row in selected_age]
    horizon_summary.append({'physical_horizon_years':horizon,
      'default_min_percent':100*min(defaults),'default_max_percent':100*max(defaults),
      'endpoint_envelope_min_percent':100*min(corners),'endpoint_envelope_max_percent':100*max(corners),
      'scope':'Underground wood-class landfill analogue; straw mapping uses IPCC p3.10; DOC/initial carbon=1; no national climate weighting'})
save('IPCC_horizon_range_summary.csv',horizon_summary)


# Direct eta response and empirical gas-conversion anchors stay separate from
# finite-time FOD results, as their measurement horizons are not interchangeable.
anchors=[]
forest_cases=[('reference_95',eta_ref,'reference scenario; not measured project eta'),
              ('IPCC_terminal_lower_corner',1-dhi,'terminal analogue corner, not eta at20years'),
              ('IPCC_terminal_default',1-d0,'terminal analogue, not eta at20years'),
              ('IPCC_terminal_upper_corner',1-dlo,'terminal analogue corner, not eta at20years')]
forest_cases += [(x['id'],x['eta'],x['status']) for x in P['empirical_forestry_anchors']]
for name in systems:
    for label,ef,status in forest_cases:
        for ea in P['agricultural_eta_scenarios']['illustrative_values']:
            anchors.append({'forest_case':label,'forest_evidence_scope':status,
                            **response(name,ea,ef)})
save('source_anchored_retention_cases.csv',anchors)

grid=[]
for name in systems:
    for ea in np.linspace(0,1,101):
        for ef in np.linspace(0,1,101):grid.append(response(name,float(ea),float(ef)))
save('joint_retention_response.csv',grid)

methane=[]
for name in systems:
    for q,label in [(0.,'original operating-emission boundary'),
                    (.45,'anoxic-decay diagnostic: F0.5 x (1-OX0.1), no recovery'),
                    (.5,'anoxic-decay diagnostic: F0.5 x (1-OX0), no recovery')]:
        for ea in np.linspace(0,1,101):
            methane.append({'methane_case':label,**response(name,float(ea),eta_ref,q)})
save('storage_methane_diagnostic.csv',methane)

# One-at-a-time responses permit distinct retention for each feedstock and route.
# The other three groups remain at the reference value; no field performance
# difference between underground and above-ground storage is inferred.
route_cases=[]
for (route,feed),carbon in raw.items():
    for eta in np.linspace(0,1,101):
        retained=(ba+bf)*eta_ref+carbon*(float(eta)-eta_ref)
        net=retained-systems['mixed']['E']
        route_cases.append({'system':'mixed','varied_route':route,'varied_feedstock':feed,
          'varied_eta_at_common_H':float(eta),'other_group_eta':eta_ref,
          'carbon_index_MtCO2':carbon/1e6,'conditional_net_MtCO2e':net/1e6,
          'fixed_20yr_EAC_billion_USD':systems['mixed']['C']/1e9,
          'USD_per_conditional_net_tCO2e':systems['mixed']['C']/net if net>0 else None,
          'net_loss_MtCO2e_per_1_percentage_point_eta_drop':carbon/1e8,
          'additional_storage_CH4_MtCO2e':0.})
save('mixed_feedstock_route_OAT.csv',route_cases)

selected=[]
for name in systems:
    for ea,ef in [(.95,.95),(.9,.95),(.8,.95),(.7,.95),(.95,.861),(.8,.861),(.8,.8),(.95,.9)]:
        selected.append(response(name,ea,ef))
save('selected_results.csv',selected)

# Independent arithmetic checks use CSV inputs/outputs, not response().
grid_read=pd.read_csv(R/'joint_retention_response.csv')
mix_read=grid_read[grid_read.system.eq('mixed')]
expected=(ba*mix_read.eta_agriculture_at_common_H+bf*mix_read.eta_forestry_at_common_H)/1e6-nat['GHG_total_MtCO2e_per_year']
np.testing.assert_allclose(mix_read.conditional_net_MtCO2e,expected,rtol=1e-12,atol=1e-10)
positive=mix_read.net_positive
np.testing.assert_allclose(mix_read.loc[positive,'USD_per_conditional_net_tCO2e'],
 nat['EAC_billion_USD']*1000/mix_read.loc[positive,'conditional_net_MtCO2e'],rtol=1e-12)
assert grid_read.loc[~grid_read.net_positive,'USD_per_conditional_net_tCO2e'].isna().all()
np.testing.assert_allclose(sum(raw.values()),ba+bf,rtol=1e-14)
for (route,feed),carbon in raw.items():
    match=[r for r in route_cases if r['varied_route']==route and r['varied_feedstock']==feed
           and math.isclose(r['varied_eta_at_common_H'],eta_ref)]
    assert len(match)==1
    np.testing.assert_allclose(match[0]['conditional_net_MtCO2e']*1e6,
                              systems['mixed']['reference_net'],rtol=1e-12)
# Discrete 20-year decay accumulation must agree with the closed-form curve.
for climate in ip['climates']:
    k=climate['k_per_year']
    remaining=d0
    for year in range(20):remaining*=math.exp(-k)
    np.testing.assert_allclose(1-d0+remaining,retained_fraction(d0,k,20),rtol=1e-14)

files=[B/'Inputs/refined_source_inventory.csv',B/'Results/full_source_assignments.csv',
       B/'Results/national_balance_audit.json',B/'Results/underground_three_scenario_summary.csv',
       O/'Inputs/literature_parameters.json']
audit={'date':'2026-10-28','base_package':B.name,'reference_eta_only':eta_ref,
 'source_nodes':len(s),'assignments':len(a),'agricultural_initial_carbon_index_MtCO2':ba/1e6,
 'forestry_initial_carbon_index_MtCO2':bf/1e6,'baseline_reproduced':base_checks,
 'independent_grid_arithmetic_pass':True,'discrete_vs_closed_form_FOD_pass':True,
 'feedstock_route_OAT_reference_and_carbon_balance_pass':True,
 'undefined_unit_cost_for_nonpositive_net_pass':True,
 'physical_carbon_is_undiscounted':True,'financial_years':20,'discount_rate':.08,
 'no_empirical_eta_distribution_fitted':True,
 'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
 'scope':'Source-anchored sensitivity with explicit IPCC p3.10 straw-to-wood classification for underground analogues; no fitted project durability; fixed processing/deployment costs.',
 'status':'Share with caveats: agricultural long-term eta and transfer to sealed modules are not empirically calibrated.'}
(R/'validation.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'baseline_checks':base_checks,'selected_mixed':[x for x in selected if x['system']=='mixed'],
                 'IPCC20_eta_min':min(x['eta_carbon_analogue'] for x in fod_snapshots if x['age_years']==20),
                 'IPCC20_eta_max':max(x['eta_carbon_analogue'] for x in fod_snapshots if x['age_years']==20)},indent=2))
