from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd

O=Path(__file__).resolve().parents[1];T=O/'Results'
s=pd.read_csv(T/'underground_three_scenario_summary.csv').set_index('scenario')
st=pd.read_csv(T/'underground_three_scenario_cost_stages.csv')
ghg=pd.read_csv(T/'underground_three_scenario_operating_GHG.csv')
src=pd.read_csv(O/'Inputs/township_full_inventory.csv')
mass=src.groupby('county_id')[['稻谷','小麦','玉米','其他秸秆','林业生长','wet_total_t','retained_tco2']].sum()
discount=np.array([1/(1.08**year) for year in range(1,21)])
payments=np.triu(np.ones((20,20)))
continuing=float((payments@discount).sum()/discount.sum())
opening=sum(1/(1.08**year) for year in range(20))/discount.sum()
np.testing.assert_allclose(continuing,8.036947794212344,rtol=1e-14)
np.testing.assert_allclose(opening,1.08,rtol=1e-14)
negative=[]
for case in s.index:
    c=pd.read_csv(T/f'underground_{case}_county_results.csv').set_index('county_id')
    assert len(c)==2740 and not c.index.duplicated().any()
    np.testing.assert_allclose(c.retained_tco2.reindex(mass.index),mass.retained_tco2,rtol=1e-12)
    q=c.retained_tco2.sum();n=c.net_tco2.sum();a=c.annualized_cost_usd.sum()
    np.testing.assert_allclose([q/1e6,n/1e6,a/1e9,a/n],s.loc[case,['retained_MtCO2e','net_MtCO2e','EAC_billion_USD','USD_per_net_tCO2e']].astype(float),rtol=1e-12)
    np.testing.assert_allclose(st.loc[st.scenario.eq(case),'annualized_cost_usd'].sum(),a,rtol=1e-12)
    np.testing.assert_allclose(ghg.loc[ghg.scenario.eq(case),'annual_MtCO2e'].sum(),(q-n)/1e6,rtol=1e-12)
    if case!='low':
        raw=pd.read_csv(T/f'{case}_case_county_process_costs.csv').set_index('county_id')
        # Independent fiscal reconstruction from original annual ledger.
        area=(mass.iloc[:,:4].sum(axis=1)/.2+mass['林业生长']/.26)/5
        cap=np.ceil(area/33335)*25000/7.1428
        liner_ratio=(area*(2+400/300))/(2*area+20*np.sqrt(area))
        expected=raw.annual_cost_usd+(continuing-1)*raw['土地租赁_annual_usd']
        expected+=(continuing-1)*(raw['监测成本_annual_usd']-cap)+(opening-1)*cap
        column='膜内衬_annual_usd' if case=='median' else '水泥内衬_annual_usd'
        expected+=raw[column]*(liner_ratio-1)
        np.testing.assert_allclose(c.annualized_cost_usd.reindex(expected.index),expected,rtol=1e-12)
    neg=c.loc[c.net_tco2.le(0)].copy();neg['scenario']=case;negative.append(neg.reset_index())
    assert (c.annualized_cost_usd>=0).all()
    positive=c.net_tco2.gt(0)
    np.testing.assert_allclose(c.loc[positive,'usd_per_net_tco2'],c.loc[positive,'annualized_cost_usd']/c.loc[positive,'net_tco2'],rtol=1e-12)
    assert c.loc[~positive,'usd_per_net_tco2'].isna().all()
low=pd.read_csv(T/'full_source_no_aboveground_reference.csv').set_index('county_id')
actual=pd.read_csv(T/'underground_low_county_results.csv').set_index('county_id')
np.testing.assert_allclose(actual[['retained_tco2','net_tco2','annualized_cost_usd']],low[['retained_tco2','net_tco2','annualized_cost_usd']],rtol=1e-14,atol=1e-8)
pd.concat(negative,ignore_index=True).to_csv(T/'underground_nonpositive_net_counties.csv',index=False,encoding='utf-8-sig')
prior=json.loads((T/'numeric_result_hashes_20261111.json').read_text(encoding='utf-8'))
unchanged=[]
for name in ['full_source_assignments.csv','spatial_optimization_summary.json','low_case_county_process_costs.csv','low_case_shared_activity_prices.csv','hybrid_cost_stages.csv','full_source_no_aboveground_reference.csv']:
    assert hashlib.sha256((T/name).read_bytes()).hexdigest()==prior[name],name
    unchanged.append(name)
out={'all_checks_pass':True,'three_original_underground_configurations':True,'county_count_each':2740,'source_inventory_conserved_all_cases':True,'all_cost_and_GHG_stage_sums_match':True,'independent_original_annual_ledger_to_cohort_cashflow_check':True,'low_reference_matches_mixed_shared_basis':True,'unchanged_mixed_and_low_files':unchanged,'nonpositive_net_counties':{case:int(len(df)) for case,df in zip(s.index,negative)},'nonpositive_policy':'All source, costs and signed net quantities included nationally; county unit cost undefined at net<=0.','EAC_opening_multiplier':opening,'EAC_continuing_inventory_multiplier':continuing}
(T/'three_scenario_independent_audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
