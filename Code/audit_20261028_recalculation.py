from pathlib import Path
import shutil, subprocess, sys, json, hashlib, csv, os
import numpy as np
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
B=Path(__file__).resolve().parents[1];Q=B.parent/(B.name+'_复算核查');Q.mkdir(exist_ok=True);S=Q/'isolated_recalculation'
for folder in ['Code','Results','Sensitivity/Code','Sensitivity/Inputs','Sensitivity/Results']:
 for p in (B/folder).iterdir():
  if p.is_file() and p.suffix in ['.py','.json','.csv']:
   dest=S/folder/p.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
(S/'Inputs').mkdir(parents=True,exist_ok=True)
for name in ['township_full_inventory.csv','planning_destination_cells.csv','refined_source_inventory.csv']:
 shutil.copy2(B/'Inputs'/name,S/'Inputs'/name)
shutil.copytree(B/'Inputs/Original_process',S/'Inputs/Original_process',dirs_exist_ok=True)
executed=[]
for rel in ['Code/independent_balance_review.py','Code/audit_three_scenarios.py','Code/audit_shared_underground_basis.py','Sensitivity/Code/calculate_source_anchored_sensitivity.py']:
 if rel.startswith('Sensitivity/'):
  shutil.copy2(B/'Results/national_balance_audit.json',S/'Results/national_balance_audit.json')
 result=subprocess.run([sys.executable,str(S/rel)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace',env={**os.environ,'PYTHONIOENCODING':'utf-8'})
 (Q/(Path(rel).stem+'.log')).write_text(result.stdout,encoding='utf-8')
 executed.append({'script':rel,'returncode':result.returncode});print(executed[-1],flush=True)
 assert result.returncode==0,result.stdout[-4000:]
checks=[]
for p in (B/'Sensitivity/Results').glob('*.csv'):
 a=pd.read_csv(p);b=pd.read_csv(S/'Sensitivity/Results'/p.name)
 assert a.shape==b.shape and list(a)==list(b),p.name
 for c in a:
  if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
   np.testing.assert_allclose(a[c],b[c],rtol=1e-12,atol=1e-10,equal_nan=True,err_msg=p.name+':'+c)
  else:assert a[c].fillna('').equals(b[c].fillna('')),(p.name,c)
 checks.append({'file':p.name,'rows':len(a),'columns':len(a.columns),'all_values_reproduced':True})
# Independent calculation from the source inventory and raw allocations, without importing the sensitivity functions.
s=pd.read_csv(B/'Inputs/refined_source_inventory.csv').set_index('source_id');a=pd.read_csv(B/'Results/full_source_assignments.csv')
AG=.45*s[['稻谷','小麦','玉米','其他秸秆']].sum(axis=1);F=.47*s['林业生长'];frac=AG/(AG+F)
BA=float((s.retained_tco2*frac).sum())/.95/1e6;BF=float((s.retained_tco2*(1-frac)).sum())/.95/1e6
np.testing.assert_allclose(a.groupby('source_id').assigned_retained_tco2.sum().reindex(s.index),s.retained_tco2,rtol=1e-12,atol=1e-7)
grid=pd.read_csv(B/'Sensitivity/Results/joint_retention_response.csv');meth=pd.read_csv(B/'Sensitivity/Results/storage_methane_diagnostic.csv')
for frame in [grid,meth]:
 expected_ret=BA*frame.eta_agriculture_at_common_H+BF*frame.eta_forestry_at_common_H
 lost=BA+BF-expected_ret
 expected_meth=lost/44*16*frame.lost_C_fraction_escaping_as_CH4_C*25
 expected_net=expected_ret-frame.operating_GHG_MtCO2e-expected_meth
 np.testing.assert_allclose(expected_ret,frame.retained_MtCO2,rtol=1e-12,atol=1e-10)
 np.testing.assert_allclose(expected_meth,frame.additional_storage_CH4_MtCO2e,rtol=1e-12,atol=1e-10)
 np.testing.assert_allclose(expected_net,frame.conditional_net_MtCO2e,rtol=1e-12,atol=1e-10)
 mask=expected_net>0
 np.testing.assert_allclose(frame.loc[mask,'USD_per_conditional_net_tCO2e'],1000*frame.loc[mask,'fixed_20yr_EAC_billion_USD']/expected_net[mask],rtol=1e-12,atol=1e-9)
 assert frame.loc[~mask,'USD_per_conditional_net_tCO2e'].isna().all()
for system,g in grid.groupby('system'):
 z=g.pivot(index='eta_agriculture_at_common_H',columns='eta_forestry_at_common_H',values='conditional_net_MtCO2e').to_numpy()
 assert (np.diff(z,axis=0)>0).all() and (np.diff(z,axis=1)>0).all()
# Published IPCC table values checked again against official PDF pages 3.12, 3.16 and 3.20 on 2026-10-28.
ip=json.loads((B/'Sensitivity/Inputs/literature_parameters.json').read_text(encoding='utf-8'))['ipcc_2019']
assert ip['DOCf_wood_default']==.1 and ip['DOCf_wood_relative_uncertainty']==.9
assert [(c['k_per_year'],c['k_min'],c['k_max']) for c in ip['climates']]==[(.02,.01,.03),(.03,.02,.04),(.025,.02,.04),(.035,.03,.05)]
ipcc=pd.read_csv(B/'Sensitivity/Results/IPCC_finite_time_retention_analogue.csv')
np.testing.assert_allclose(ipcc.eta_carbon_analogue,1-ipcc.DOCf*(1-np.exp(-ipcc.k_per_year*ipcc.age_years)),rtol=1e-13,atol=1e-14)
report={'date':'2026-10-28','base_package':B.name,'scripts':executed,'recalculated_sensitivity_files':checks,'source_mass_conservation':True,'all_four_systems_joint_response_independently_verified':True,'methane_and_nonpositive_cost_checks':True,'agriculture_forestry_monotonicity':True,'agricultural_carbon_index_MtCO2':BA,'forestry_carbon_index_MtCO2':BF,'net_decrease_MtCO2e_per_percentage_point':{'agriculture':BA/100,'forestry':BF/100},'IPCC_parameters_match_official_tables':True,'parameter_scope':'Underground straw-to-wood mapping follows IPCC p3.10; Table3.0 DOCf=.10 is based on wood/branches; no crop-specific measured efficiency is implied.','all_checks_pass':True}
(Q/'independent_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
