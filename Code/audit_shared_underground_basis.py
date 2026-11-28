"""Audit shared activity prices against the original underground calculation.

Only reads the delivered manuscript package. Outputs a source-by-source audit
and the common-price policy requested on 2026-10-18.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT
O = ROOT/'Results'
O.mkdir(exist_ok=True)
a = pd.read_csv(P/'Results/full_source_assignments.csv')
s = pd.read_csv(P/'Inputs/township_full_inventory.csv')
c = pd.read_csv(P/'Results/low_case_county_process_costs.csv').set_index('county_id')
register = pd.read_csv(P/'Results/low_case_shared_activity_prices.csv')
g = s.groupby('county_id')[['稻谷','小麦','玉米','其他秸秆','林业生长','dry_total_t','wet_total_t']].sum()
g['volume'] = sum(g[k]/d for k,d in zip(['稻谷','小麦','玉米','其他秸秆','林业生长'],[.2,.2,.2,.2,.26]))
g['active_area'] = g.volume/5
g['pore'] = sum(g[k]/d*(1-d/1.5) for k,d in zip(['稻谷','小麦','玉米','其他秸秆','林业生长'],[.2,.2,.2,.2,.26]))
g['film_original'] = 2*g.active_area+4*np.sqrt(g.active_area)*5
above = a.route.eq('above_ground')
w = a.assigned_retained_tco2.to_numpy()
r, years, fx = .08, 20, 7.1428
factor = sum(t/(1+r)**t for t in range(1,years+1))/sum(1/(1+r)**t for t in range(1,years+1))
mapping = {
 'Farmer compensation':('农户支付','dry_total_t','dry_ratio'),
 'Baling':('打包成本','wet_total_t','wet_ratio'),
 'Natural drying':('干燥成本','wet_total_t','wet_ratio'),
 'Excavation':('挖掘设备','volume','volume_ratio'),
 'Membrane and installation':('膜内衬','film_original','membrane_ratio'),
 'Nitrogen injection':('注氮设备','pore','pore_ratio'),
 'Compaction':('压实设备','active_area','active_area_ratio'),
 'Land lease':('土地租赁','active_area','active_area_ratio'),
}
source = s.set_index('source_id')
reports=[]
for stage,(ch,quantity,ratio) in mapping.items():
    expected_price = c[ch+'_annual_usd']/g[quantity]
    rows = register[register.stage.eq(stage)].set_index('county_id')
    delta = rows.common_price_usd-expected_price.reindex(rows.index)
    assert np.allclose(delta,0,rtol=0,atol=1e-10)
    assert np.allclose(rows.common_price_usd, rows.aboveground_price_usd, rtol=0,atol=0)
    assert np.allclose(rows.common_price_usd, rows.belowground_price_usd, rtol=0,atol=0)
    if stage == 'Land lease':
        activity = a.active_area_ratio*np.where(above,1.5,1)*factor
        price = a.land_rent_usd_m2_year
        rule = 'Same destination-county underground rent basis; cumulative occupied site area'
    else:
        price = a.county_id.map(expected_price)
        if ratio == 'dry_ratio':
            activity = a.source_id.map(source.dry_total_t/source.retained_tco2)
        else:
            activity = a[ratio].copy()
        if stage == 'Excavation':
            activity.loc[above]=0
        rule = 'Same original county unit price; geometry or activity quantity may differ'
    expected = price*activity
    err = a[stage]-expected
    assert np.allclose(err,0,rtol=0,atol=1e-9), (stage,float(err.abs().max()))
    reports.append(dict(stage=stage,county_price_rows=len(rows),assignment_rows=len(a),
                        max_unit_price_error_USD=float(delta.abs().max()),
                        max_assignment_unit_cost_error_USD_per_retained_tCO2=float(err.abs().max()),
                        equivalent_annual_USD=float(np.dot(a[stage],w)),rule=rule,passed=True))

devices=np.ceil(g.active_area/(50*666.7))
cap=devices*25000/fx
op=c['监测成本_annual_usd']-cap
for stage,unit,timing in [('Monitoring installation',cap/g.active_area,1+r),
                          ('Monitoring operation',op/g.active_area,factor)]:
    rows=register[register.stage.eq(stage)].set_index('county_id')
    delta=rows.common_price_usd-unit.reindex(rows.index)
    assert np.allclose(delta,0,rtol=0,atol=1e-10)
    assert np.allclose(rows.aboveground_price_usd,rows.belowground_price_usd,rtol=0,atol=0)
    err=a[stage]-a.county_id.map(unit)*a.active_area_ratio*timing
    assert np.allclose(err,0,rtol=0,atol=1e-9)
    reports.append(dict(stage=stage,county_price_rows=len(rows),assignment_rows=len(a),
                        max_unit_price_error_USD=float(delta.abs().max()),
                        max_assignment_unit_cost_error_USD_per_retained_tCO2=float(err.abs().max()),
                        equivalent_annual_USD=float(np.dot(a[stage],w)),
                        rule='Original monitoring capital and operation split once; same coverage and unit prices',passed=True))
transport_expected=a.wet_ratio*np.maximum(2,a.total_road_equivalent_km)/fx
err=a.Transport-transport_expected
assert np.allclose(err,0,rtol=0,atol=1e-9)
reports.append(dict(stage='Transport',county_price_rows=0,assignment_rows=len(a),max_unit_price_error_USD=0,
                    max_assignment_unit_cost_error_USD_per_retained_tCO2=float(err.abs().max()),
                    equivalent_annual_USD=float(np.dot(a.Transport,w)),
                    rule='Original triangular(0.8,1.0,1.2) CNY/(wet t km) mean=1; one route distance charge',passed=True))
pd.DataFrame(reports).to_csv(O/'shared_underground_basis_audit.csv',index=False,encoding='utf-8-sig')
out=dict(user_policy='Shared materials and processes inherit the original underground basis; seek external sources only for additional above-ground engineering',
         shared_price_groups_checked=len(reports),assignment_rows=len(a),all_shared_price_checks_passed=True,
         belowground_source_code_sha256=hashlib.sha256((P/'Inputs/Original_process/original_low_process.py').read_bytes()).hexdigest(),
         original_material_price_changed=False,original_process_functions_changed=False,
         interpretation='Baseline consistency verified; not independent experimental validation of material performance',
         duplicate_cost_rules=[
             'No second baler purchase or its repair/insurance outside the original baling stage',
             'No second natural-drying yard lease or turning/collection labor',
             'No second nitrogen, compaction, membrane or original monitoring package',
             'No extra generic equipment allowance on top of an all-in handling service price',
             'Structural foundation/floor priced in shed package must not be charged as full biomass burial excavation',
             'Canopy repair/insurance applies only to added building investment, not shared machinery or full system expenditure'],
         extra_items_to_source=[],additional_activities_current_boundary=['Civil/canopy/floor/foundations','Fire budget','Canopy upkeep','Engineering services and reserve'],boundary_excluded_activities=['Dedicated drainage','New electrical connections','Separate handling'])
(O/'shared_underground_basis_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
