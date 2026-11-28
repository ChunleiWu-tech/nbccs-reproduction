"""Price occupied land by destination county using the common burial rent basis."""
from pathlib import Path
from paths import boundary_path
import sys,json
import pandas as pd,numpy as np,geopandas as gpd
sys.stdout.reconfigure(encoding='utf-8')
O=Path(__file__).resolve().parents[1];I=O/'Inputs';T=O/'Results'
cfg=json.loads((Path(__file__).parent/'spatial_config.json').read_text(encoding='utf-8'))
county=gpd.read_file(boundary_path('county_boundary',O,cfg));county['county_id']=pd.to_numeric(county.ID)
d=pd.read_csv(I/'planning_destination_cells.csv')
pts=gpd.GeoDataFrame(d[['destination_id']].copy(),geometry=gpd.points_from_xy(d.lon,d.lat),crs=4326)
j=gpd.sjoin(pts,county[['county_id','geometry']],how='left',predicate='within')
assert not j.destination_id.duplicated().any()
cross=j[['destination_id','county_id']].copy()
cross.to_csv(T/'destination_county_crosswalk.csv',index=False,encoding='utf-8-sig')
prices=pd.read_csv(T/'low_case_shared_activity_prices.csv')
rent=prices[prices.stage.eq('Land lease')].set_index('county_id').common_price_usd
raw=pd.read_excel(O/'Inputs/Original_process/County_Inputscounty_data.xlsx').set_index('county_id')
gdp=pd.to_numeric(raw['gdp（万元）']);scale=(gdp/gdp.median())**.3
fallback=1.5*scale.clip(.7,1.6)/7.1428
for col in ['destination_county_id','land_rent_usd_m2_year']:
    if col in d:d=d.drop(columns=col)
d=d.merge(cross.rename(columns={'county_id':'destination_county_id'}),on='destination_id',validate='one_to_one')
d['land_rent_usd_m2_year']=d.destination_county_id.map(rent)
missing=d.land_rent_usd_m2_year.isna()
d.loc[missing,'land_rent_usd_m2_year']=d.loc[missing,'destination_county_id'].map(fallback)
d['rental_basis']=np.where(missing,'original GDP-scaled rental mean; inactive source county','rerun low-case county effective burial rent')
assert d.loc[d.inside_mapped_mainland,'land_rent_usd_m2_year'].notna().all()
d.to_csv(I/'planning_destination_cells.csv',index=False,encoding='utf-8-sig')
print('Destination rent aligned; county crosswalk uses original unsimplified polygons')
