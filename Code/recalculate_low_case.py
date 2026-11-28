"""Rerun only the original own-collection natural-drying low-cost process.

Uses the complete retained-source dry biomass; no purchase-price substitution.
Exports means of annual stage costs rather than multiplying E[cost/Q] by E[Q].
"""
from pathlib import Path
from paths import raw_root, source_path
import ast,sys,json
import numpy as np,pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
R=raw_root();O=Path(__file__).resolve().parents[1]
path=O/'Inputs/Original_process/original_low_process.py'
tree=ast.parse(path.read_text(encoding='utf-8-sig'))
body=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.Assign,ast.AnnAssign,ast.FunctionDef))]
for func in body:
    if isinstance(func,ast.FunctionDef) and func.name=='analyze_county':
        ret=func.body[-1];assert isinstance(ret,ast.Return) and isinstance(ret.value,ast.Dict)
        ret.value.keys.append(ast.Constant('sector_annual_mean_usd'))
        ret.value.values.append(ast.parse('{sec: float(np.mean(val)/EXCHANGE_RATE) for sec,val in sector_map.items()}',mode='eval').body)
namespace={'print':lambda *a,**k:None}
exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),str(path),'exec'),namespace)
namespace['N']=5000
src=pd.read_csv(O/'Inputs/township_full_inventory.csv')
sp=['稻谷','小麦','玉米','其他秸秆','林业生长']
mass=src.groupby('county_id')[sp].sum()
county=pd.read_excel(O/'Inputs/Original_process/County_Inputscounty_data.xlsx').set_index('county_id')
gdp=pd.to_numeric(county['gdp（万元）'],errors='raise');reference=float(gdp.median())
original=pd.read_excel(O/'Inputs/Original_process/original_county_engineering.xlsx',sheet_name='距离信息(道路口径)').set_index('county_id')
rows=[];checkpoint=O/'Results/low_case_county_process_costs.csv'
if checkpoint.exists():
    existing=pd.read_csv(checkpoint);rows=existing.to_dict('records')
done={int(r['county_id']) for r in rows}
for i,(cid,m) in enumerate(mass.iterrows()):
    if int(cid) in done:continue
    np.random.seed(420000+int(cid))
    d={s:float(original.loc[cid,'distance_'+s]) if pd.notna(original.loc[cid,'distance_'+s]) else 3.5 for s in sp}
    result=namespace['analyze_county'](str(int(cid)),str(county.loc[cid,'county_name']),m.to_dict(),d,float(gdp.loc[cid]),reference)
    row={'county_id':int(cid),'county_name':county.loc[cid,'county_name'],
         'recalculated_retained_tco2_MC_mean':result['county_total_co2_mean_t'],
         'recalculated_annual_cost_usd':result['county_total_cost_mean_usd'],
         'reference_retained_tco2':float(src.loc[src.county_id.eq(cid),'retained_tco2'].sum())}
    row.update({k+'_annual_usd':v for k,v in result['sector_annual_mean_usd'].items()})
    assert abs(sum(result['sector_annual_mean_usd'].values())-row['recalculated_annual_cost_usd'])<max(1e-5,row['recalculated_annual_cost_usd']*1e-12)
    rows.append(row)
    if len(rows)%100==0:
        pd.DataFrame(rows).to_csv(checkpoint,index=False,encoding='utf-8-sig')
        print('Low-cost counties recomputed:',len(rows),'/',len(mass),flush=True)
pd.DataFrame(rows).sort_values('county_id').to_csv(checkpoint,index=False,encoding='utf-8-sig')
summary={'scenario':'own collection and natural drying only','county_count':len(rows),'draws_per_county':5000,
  'seed_policy':'420000 + county_id','retained_source_quantity_fixed':True,
  'cost_aggregation':'mean annual stage expenditure; not product of mean unit cost and mean retained carbon',
  'recalculated_annual_cost_usd':float(sum(r['recalculated_annual_cost_usd'] for r in rows)),
  'reference_retained_tco2':float(sum(r['reference_retained_tco2'] for r in rows)),
  'recalculated_retained_tco2_MC_mean':float(sum(r['recalculated_retained_tco2_MC_mean'] for r in rows)),
  'boundary':'Original single-year activity and reusable-equipment finance. Storage cohort expansion/rent requires separate time-consistent extension.'}
(O/'Results/low_case_process_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
