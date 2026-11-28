"""Independently reconstruct the underground reference without solving the LP."""
from pathlib import Path
import ast,json,sys
import numpy as np,pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
O=Path(__file__).resolve().parents[1];T=O/'Results';source=O/'Code/solve_spatial_low_case.py'
tree=ast.parse(source.read_text(encoding='utf-8'))
nodes=[]
for node in tree.body:
 if node.lineno>=86:break
 if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {'d','e'} for t in node.targets):continue
 if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='to_csv':continue
 nodes.append(node)
nodes += [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='ghg_parts']
nodes += [n for n in tree.body if 222<=n.lineno<=232 and not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='to_csv')]
env={'__file__':str(source),'__name__':'aligned_underground_reconstruction'}
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),env)
b=env['baseline'];s=json.loads((T/'spatial_optimization_summary.json').read_text(encoding='utf-8'))
net=float(b.annualized_net_tco2.sum());cost=float(b.annualized_cost_usd.sum());q=float(b.retained_tco2.sum())
saved=pd.read_csv(T/'full_source_no_aboveground_reference.csv').set_index('county_id');actual=env['baseline_county']
np.testing.assert_allclose(actual[saved.columns],saved,rtol=1e-12,atol=1e-6)
labels=list(env['common'])+['Transport','Monitoring installation','Monitoring operation']
rows=[{'stage':k,'annualized_cost_usd':float((b[k]*b.retained_tco2).sum()),'usd_per_operational_net_tco2':float((b[k]*b.retained_tco2).sum()/net)} for k in labels]
pd.DataFrame(rows).to_csv(T/'underground_reference_cost_stages.csv',index=False,encoding='utf-8-sig')
ghg=[{'stage':k,'annual_MtCO2e':float((v*b.retained_tco2).sum()/1e9)} for k,v in env['ghg_parts'](b).items() if k!='Building structural materials']
pd.DataFrame(ghg).to_csv(T/'underground_reference_operating_GHG.csv',index=False,encoding='utf-8-sig')
assert abs(sum(r['annualized_cost_usd'] for r in rows)-cost)<1e-4
assert abs(q-sum(r['annual_MtCO2e'] for r in ghg)*1e6-net)<1e-5
out={'all_checks_pass':True,'one_active_underground_reference':True,'retained_MtCO2_per_year':q/1e6,'operational_GHG_MtCO2e_per_year':sum(r['annual_MtCO2e'] for r in ghg),'operational_net_MtCO2_per_year':net/1e6,'EAC_billion_USD':cost/1e9,'USD_per_operational_net_tCO2':cost/net,'same_as_S15_baseline':True,'evaluation_years':20,'discount_rate':.08,'mechanical_replacement_years':10,'mechanical_residual_fraction':'0.10-0.20 according to original equipment','financial_method':'Opening-capital years0-19; continuing costs years1-20; identical cohort discount weights across all compared routes; no extra cash depreciation','hybrid_EAC_billion_USD':s['annualized_modeled_cost_billion_USD'],'hybrid_operational_net_MtCO2_per_year':s['annualized_modeled_net_MtCO2'],'hybrid_USD_per_operational_net_tCO2':s['levelized_USD_per_modeled_net_tCO2'],'deprecated_annual_loose_density_S14_reference':'Archived only; not an active alternative underground reference'}
(T/'aligned_underground_reference_audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2))
