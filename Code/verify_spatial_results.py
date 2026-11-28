from pathlib import Path
from paths import boundary_path
import sys,json
import numpy as np,pandas as pd
import geopandas as gpd
from shapely import points,buffer,covers,prepare
from pyproj import Transformer
from shapely.ops import transform as geom_transform
sys.stdout.reconfigure(encoding='utf-8')
O=Path(__file__).resolve().parents[1];T=O/'Results';I=O/'Inputs'
s=pd.read_csv(I/'township_full_inventory.csv').set_index('source_id')
a=pd.read_csv(T/'full_source_assignments.csv');d=pd.read_csv(T/'occupied_destination_cells.csv')
got=a.groupby('source_id').assigned_retained_tco2.sum().reindex(s.index)
np.testing.assert_allclose(got,s.retained_tco2,rtol=1e-10,atol=1e-5)
mask=np.load(I/'exclusion_mask.npy')
assert (mask[d.row.astype(int),d.col.astype(int)]==0).all()
assert (d.occupied_20yr_m2<=d.available_m2+1e-3).all()
assert d.groundwater_unknown.eq(False).all()
assert d.inside_mapped_mainland.eq(True).all()
assert not a.loc[a.groundwater_sensitive_source,'aboveground'].eq(False).any()
assert (a.loc[a.aboveground,'groundwater_sensitive_source']|a.loc[a.aboveground,'groundwater_sensitive_destination']).all()
assert a.loc[a.aboveground,'Excavation'].ge(0).all()
prices=pd.read_csv(T/'low_case_shared_activity_prices.csv')
shared=prices
np.testing.assert_array_equal(shared.aboveground_price_usd,shared.belowground_price_usd)
stage=pd.read_csv(T/'hybrid_cost_stages.csv')
np.testing.assert_allclose(stage.annualized_cost_usd.sum(),a.annualized_cost_usd.sum(),rtol=1e-12)
np.testing.assert_allclose(a.Transport*a.assigned_retained_tco2,a.assigned_retained_tco2*a.wet_ratio*a.road_km/7.1428,rtol=1e-12)
cfg=json.loads((Path(__file__).parent/'spatial_config.json').read_text(encoding='utf-8'))
county=gpd.read_file(boundary_path('county_boundary',O,cfg))
if county.crs is None:county=county.set_crs(4326)
crs='+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +x_0=0 +y_0=0 +ellps=krass +units=m +no_defs'
nation=county.to_crs(crs).geometry.make_valid().union_all();prepare(nation)
circles=buffer(points(d.x.to_numpy(),d.y.to_numpy()),np.sqrt(d.occupied_20yr_m2/np.pi),quad_segs=24)
inside=covers(nation,circles)
assert inside.all()
d['full_occupied_circle_inside_mapped_country']=inside
d.loc[~inside].to_csv(T/'country_footprint_failures.csv',index=False,encoding='utf-8-sig')
pd.DataFrame({'destination_id':d.destination_id,'circle_inside_country':inside,'ecology_and_reserve_whole_cell_pass':True,
 'shared_20year_capacity_pass':True}).to_csv(T/'final_occupied_footprint_audit.csv',index=False,encoding='utf-8-sig')
summary={'full_source_mass_conservation':True,'all_land_cells_outside_sensitive_and_reserve_masks':True,
 'shared_20year_land_capacity_pass':True,'groundwater_unknown_destinations_assigned':0,
 'all_aboveground_assignments_have_positive_groundwater_flag':True,
 'common_process_unit_price_equality':True,'transport_cost_same_wet_t_km_activity':True,
 'cost_stage_sum_pass':True,'occupied_cells':len(d),'whole_country_circle_pass_count':int(inside.sum()),
 'whole_country_circle_failure_count':int((~inside).sum()),'construction_factor_status':'Unquantified canopy materials excluded from operating balance; factory factor is supplementary sensitivity-only',
 'parcel_engineering_or_preservation_certified':False}
(T/'verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
