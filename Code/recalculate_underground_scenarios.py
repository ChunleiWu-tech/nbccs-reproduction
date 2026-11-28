"""Three underground configurations from the original executable cost models.

The fixed source inventory and low-cost activity/finance ledger are shared
with Figure 6. Original scripts are executed read-only with additional return
values; the sampling order and executable process functions are retained.
"""
from pathlib import Path
import ast,json,sys,hashlib,warnings
warnings.filterwarnings("ignore",category=RuntimeWarning)
import numpy as np,pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
O=Path(__file__).resolve().parents[1];T=O/'Results';I=O/'Inputs/Original_process'
species=['稻谷','小麦','玉米','其他秸秆','林业生长'];density=[.2,.2,.2,.2,.26]
src=pd.read_csv(O/'Inputs/township_full_inventory.csv')
mass=src.groupby('county_id')[species+['wet_total_t','retained_tco2']].sum()
county=pd.read_excel(I/'County_Inputscounty_data.xlsx').set_index('county_id')
gdp=pd.to_numeric(county['gdp（万元）'],errors='raise');gdp_ref=float(gdp.median())
fx=7.1428;years=20;r=.08;discount=(1+r)**(-np.arange(1,years+1))
F=float(np.dot(discount,np.arange(1,years+1))/discount.sum());P=10.5
EF=2.68+38.6*(.0032*25+.0006*298)/1000

def original_namespace(case):
    p=I/f'original_{case}_process.py';tree=ast.parse(p.read_text(encoding='utf-8-sig'))
    body=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.Assign,ast.AnnAssign,ast.FunctionDef))]
    fn=next(n for n in body if isinstance(n,ast.FunctionDef) and n.name=='analyze_county')
    ret=fn.body[-1];assert isinstance(ret,ast.Return)
    additions={'sector_annual_mean_usd':'{sec: float(np.mean(val)/EXCHANGE_RATE) for sec,val in sector_map.items()}',
               'annual_cost_usd':'float(np.mean(total_cost_usd))'}
    if case=='high':
        loop=next(n for n in fn.body if isinstance(n,ast.For) and any(isinstance(a,ast.Name) and a.id=='elec_energy_kWh' for a in ast.walk(n)))
        init=ast.parse('dry_energy_total=np.zeros(N)').body[0];fn.body.insert(fn.body.index(loop),init)
        anchor=next(n for n in loop.body if isinstance(n,ast.Assign) and any(isinstance(a,ast.Name) and a.id=='elec_energy_kWh' for a in n.targets))
        loop.body.insert(loop.body.index(anchor)+1,ast.parse('dry_energy_total += elec_energy_kWh').body[0])
        additions['drying_kwh']='float(np.mean(dry_energy_total))'
    for key,expr in additions.items():ret.value.keys.append(ast.Constant(key));ret.value.values.append(ast.parse(expr,mode='eval').body)
    ns={'print':lambda *a,**k:None};exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),str(p),'exec'),ns)
    ns['N']=5000
    return ns

summaries=[];all_stages=[];all_ghg=[]
base=pd.read_csv(T/'full_source_no_aboveground_reference.csv')
base['scenario']='low';base.to_csv(T/'underground_low_county_results.csv',index=False,encoding='utf-8-sig')
base_cost=pd.read_csv(T/'underground_reference_cost_stages.csv')
base_ghg=pd.read_csv(T/'underground_reference_operating_GHG.csv')
for _,row in base_cost.iterrows():all_stages.append({'scenario':'low','stage':row.stage,'annualized_cost_usd':row.annualized_cost_usd})
for _,row in base_ghg.iterrows():all_ghg.append({'scenario':'low','stage':row.stage,'annual_MtCO2e':row.annual_MtCO2e})
summaries.append({'scenario':'low','configuration':'Self-collection; natural drying; six-face membrane','retained_MtCO2e':base.retained_tco2.sum()/1e6,'operating_GHG_MtCO2e':(base.retained_tco2-base.net_tco2).sum()/1e6,'net_MtCO2e':base.net_tco2.sum()/1e6,'EAC_billion_USD':base.annualized_cost_usd.sum()/1e9,'USD_per_net_tCO2e':base.annualized_cost_usd.sum()/base.net_tco2.sum()})
for case in ['median','high']:
    ns=original_namespace(case)
    distances=pd.read_excel(I/f'original_{case}_engineering.xlsx',sheet_name='距离信息(道路口径)').set_index('county_id')
    assert not distances.index.duplicated().any() and mass.index.isin(distances.index).all()
    distances=distances.reindex(mass.index)
    checkpoint=T/f'{case}_case_county_process_costs.csv'
    rows=pd.read_csv(checkpoint).to_dict('records') if checkpoint.exists() else []
    done={int(v['county_id']) for v in rows}
    for cid,m in mass.iterrows():
        if int(cid) in done:continue
        d={sp:float(distances.loc[cid,'distance_'+sp]) for sp in species}
        assert all(np.isfinite(list(d.values())))
        np.random.seed(420000+int(cid))
        out=ns['analyze_county'](str(int(cid)),str(county.loc[cid,'county_name']),m[species].to_dict(),d,float(gdp.loc[cid]),gdp_ref)
        values=out['sector_annual_mean_usd']
        np.testing.assert_allclose(sum(values.values()),out['annual_cost_usd'],rtol=1e-12)
        row={'county_id':int(cid),'county_name':county.loc[cid,'county_name'],'annual_cost_usd':out['annual_cost_usd'],'drying_kwh':out.get('drying_kwh',0.)}
        row.update({k+'_annual_usd':v for k,v in values.items()});rows.append(row)
        if len(rows)%200==0:
            pd.DataFrame(rows).to_csv(checkpoint,index=False,encoding='utf-8-sig');print(case,len(rows),'/',len(mass),flush=True)
    costs=pd.DataFrame(rows).sort_values('county_id').set_index('county_id')
    costs.to_csv(checkpoint,encoding='utf-8-sig')
    assert costs.index.equals(mass.index)
    volume=sum(mass[sp]/rho for sp,rho in zip(species,density));area=volume/5
    film_original=2*area+4*np.sqrt(area)*5
    film_module=area*(2+2*5*(30+10)/(30*10))
    pore=sum(mass[sp]/rho*(1-rho/1.5) for sp,rho in zip(species,density))
    devices=np.ceil(area/(50*666.7));moncap=devices*25000/fx
    st={}
    for cn,label in [('材料成本','Feedstock purchase'),('运输成本','Transport'),('干燥成本','Natural drying' if case=='median' else 'Mechanical drying'),('挖掘设备','Excavation'),('注氮设备','Nitrogen injection'),('压实设备','Compaction')]:st[label]=costs[cn+'_annual_usd']
    if case=='median':st['Membrane and installation']=costs['膜内衬_annual_usd']*film_module/film_original
    else:
        st['Cement lining']=costs['水泥内衬_annual_usd']*film_module/film_original
        st['Membrane cover']=costs['覆膜成本_annual_usd']
    st['Monitoring installation']=moncap*(1+r)
    st['Monitoring operation']=(costs['监测成本_annual_usd']-moncap)*F
    st['Land lease']=costs['土地租赁_annual_usd']*F
    assert st['Monitoring operation'].ge(0).all()
    wet=mass.wet_total_t
    haul=sum(mass[sp]/(.75 if sp=='林业生长' else .8)*distances['distance_'+sp] for sp in species)
    ghg={'Collection':wet*(2.8/2.9)*EF,'Transport':haul*.02*EF,'Excavation':volume/165*25*EF,'Nitrogen injection':pore*.225*.6,'Compaction':area*5/9000*22*EF,'Monitoring':devices*.6*8760*.6*P}
    if case=='high':
        ghg['Mechanical drying']=costs.drying_kwh*.6
        ghg['Liner mixing']=film_module*.05/15*10*EF
    annual=sum(st.values());emission=sum(ghg.values())/1000;net=mass.retained_tco2-emission
    assert net.notna().all() and np.isfinite(net).all()
    table=pd.DataFrame({'retained_tco2':mass.retained_tco2,'net_tco2':net,'annualized_cost_usd':annual,'operating_GHG_tCO2e':emission,'occupied_20yr_m2':area*20,'usd_per_net_tco2':annual/net.where(net.gt(0)),'scenario':case})
    table.to_csv(T/f'underground_{case}_county_results.csv',encoding='utf-8-sig')
    summaries.append({'scenario':case,'configuration':'Purchased feedstock; '+('natural drying; six-face membrane' if case=='median' else 'electric drying; cement liner and membrane cover'),'retained_MtCO2e':mass.retained_tco2.sum()/1e6,'operating_GHG_MtCO2e':emission.sum()/1e6,'net_MtCO2e':net.sum()/1e6,'EAC_billion_USD':annual.sum()/1e9,'USD_per_net_tCO2e':annual.sum()/net.sum()})
    for k,v in st.items():all_stages.append({'scenario':case,'stage':k,'annualized_cost_usd':float(v.sum())})
    for k,v in ghg.items():all_ghg.append({'scenario':case,'stage':k,'annual_MtCO2e':float(v.sum()/1e9)})
pd.DataFrame(summaries).to_csv(T/'underground_three_scenario_summary.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(all_stages).to_csv(T/'underground_three_scenario_cost_stages.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(all_ghg).to_csv(T/'underground_three_scenario_operating_GHG.csv',index=False,encoding='utf-8-sig')
audit={'all_checks_pass':True,'scenarios':summaries,'finance':{'years':20,'discount':.08,'shared_machinery_replacement':10,'residual':'original10-20%','continuing_inventory_factor':F,'physical_inventory_factor':P},'sampling':{'draws_per_county':5000,'seed':'420000+county_id','county_count':len(mass)},'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in I.glob('original_*process.py')},'low_scenario_identical_to_hybrid_shared_basis':True,'emission_scope':'Operations including collection, transport, storage, electric drying and liner mixing where used. Material manufacture, fuel supply, land-carbon change and preservation methane are unquantified.'}
(T/'underground_three_scenario_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)
