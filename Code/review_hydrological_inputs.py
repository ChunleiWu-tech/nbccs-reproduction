"""Separate head/DEM incompatibility from positive shallow-water screening.

The mixed shallow/confined well-head grid cannot establish a local water table.
Head above DEM is indeterminate for depth inference, not a positive shallow
water-table observation. Indeterminate destinations are not admitted; sources
can be transported to a separately screened destination without loss of mass.
"""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
O=Path(__file__).resolve().parents[1];I=O/'Inputs';T=O/'Results'
report={}
for name,file in [('source','township_full_inventory.csv'),('destination','planning_destination_cells.csv')]:
    p=I/file;d=pd.read_csv(p)
    d['regional_head_depth_m']=d.surface_elevation_m-d.maximum_annual_mean_gw_m
    d['head_DEM_incompatible']=d.regional_head_depth_m.lt(0)
    d['groundwater_unknown']=~np.isfinite(d.regional_head_depth_m)|d.head_DEM_incompatible
    d['burial_clearance_m']=d.regional_head_depth_m-5.-5.
    d['groundwater_sensitive']=~d.groundwater_unknown & d.burial_clearance_m.lt(1.)
    d['hydrological_screen_status']=np.select([d.head_DEM_incompatible,d.groundwater_unknown,d.groundwater_sensitive],
      ['head_above_DEM_indeterminate','missing_indeterminate','compatible_head_shallow_indicator'],default='compatible_head_deep_indicator')
    d.to_csv(p,index=False,encoding='utf-8-sig')
    r={'rows':len(d),'head_above_DEM_rows':int(d.head_DEM_incompatible.sum()),'indeterminate_rows':int(d.groundwater_unknown.sum()),'shallow_indicator_rows':int(d.groundwater_sensitive.sum())}
    if 'retained_tco2' in d:
        for k in ['head_DEM_incompatible','groundwater_unknown','groundwater_sensitive']:r[k+'_retained_MtCO2']=float(d.loc[d[k],'retained_tco2'].sum()/1e6)
        d[['source_id','county_id','surface_elevation_m','maximum_annual_mean_gw_m','regional_head_depth_m','hydrological_screen_status','retained_tco2']].to_csv(T/'source_hydrological_interpretation.csv',index=False,encoding='utf-8-sig')
    report[name]=r
report['interpretation']='Conditional regional head/DEM screening only. The source combines shallow and confined wells and does not identify a site water table. Head-above-DEM records are excluded as destinations, not reassigned as safe.'
report['resource_inventory_reduced']=False
(T/'hydrological_interpretation_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
