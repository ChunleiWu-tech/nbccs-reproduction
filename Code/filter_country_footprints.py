"""Reserve full candidate cells within mapped mainland territory."""
from pathlib import Path
from paths import boundary_path
import sys,json
import pandas as pd,numpy as np,geopandas as gpd
from shapely import box,covers,prepare
sys.stdout.reconfigure(encoding='utf-8')
O=Path(__file__).resolve().parents[1]
cfg=json.loads((Path(__file__).parent/'spatial_config.json').read_text(encoding='utf-8'))
g=gpd.read_file(boundary_path('county_boundary',O,cfg))
crs='+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +x_0=0 +y_0=0 +ellps=krass +units=m +no_defs'
u=g.to_crs(crs).geometry.make_valid().union_all();prepare(u)
p=O/'Inputs/planning_destination_cells.csv';d=pd.read_csv(p)
inside=covers(u,box(d.x.to_numpy()-500,d.y.to_numpy()-500,d.x.to_numpy()+500,d.y.to_numpy()+500))
d['inside_mapped_mainland']=inside;d['whole_cell_inside_mapped_mainland']=inside
d.to_csv(p,index=False,encoding='utf-8-sig')
print(json.dumps({'total_candidate_cells':len(d),'whole_cell_inside_mapped_country':int(inside.sum()),'whole_cell_outside_or_crossing_border':int((~inside).sum())},indent=2))
