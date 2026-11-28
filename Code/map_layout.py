from pathlib import Path
from paths import boundary_path
import sys,json,importlib.util,shutil
import numpy as np,pandas as pd,geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm,Normalize,LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
sys.stdout.reconfigure(encoding='utf-8')
O=Path(__file__).resolve().parents[1];T=O/'Results';F=O/'Figures'
F.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('map_sources',Path(__file__).parent/'Dependencies/map_sources.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'savefig.dpi':400,'axes.spines.top':False,'axes.spines.right':False})
county,national,nine,taiwan=m.load_map_sources();county['county_id']=pd.to_numeric(county.ID)
hybrid=pd.read_csv(T/'full_source_county_results.csv');baseline=pd.read_csv(T/'full_source_no_aboveground_reference.csv')
summary=json.loads((T/'spatial_optimization_summary.json').read_text(encoding='utf-8'))
dest=pd.read_csv(I:=O/'Inputs/planning_destination_cells.csv')
cross=T/'destination_county_crosswalk.csv'
if cross.exists():joined=pd.read_csv(cross)
else:
    points=gpd.GeoDataFrame(dest[['destination_id']].copy(),geometry=gpd.points_from_xy(dest.lon,dest.lat),crs=4326)
    cfg=json.loads((Path(__file__).parent/'spatial_config.json').read_text(encoding='utf-8'))
    raw=gpd.read_file(boundary_path('county_boundary',O,cfg));raw['county_id']=pd.to_numeric(raw.ID)
    j=gpd.sjoin(points,raw[['county_id','geometry']],how='left',predicate='within')
    assert not j.destination_id.duplicated().any()
    joined=j[['destination_id','county_id']];joined.to_csv(cross,index=False,encoding='utf-8-sig')
used=pd.read_csv(T/'occupied_destination_cells.csv')[['destination_id','occupied_20yr_m2']]
land=dest.merge(joined,on='destination_id',validate='one_to_one').merge(used,on='destination_id',how='left',validate='one_to_one')
land['occupied_20yr_m2']=land.occupied_20yr_m2.fillna(0)
pool=land[~land.groundwater_unknown & land.inside_mapped_mainland].groupby('county_id')[['available_m2','occupied_20yr_m2']].sum()
pool['capacity_used_percent']=100*pool.occupied_20yr_m2/pool.available_m2
assert pool.capacity_used_percent.max()<=100+1e-5
pool.to_csv(T/'destination_county_land_capacity.csv',encoding='utf-8-sig')

def frame(ax):
    m.map_frame(ax,county,national,nine,taiwan)
    ax.set_ylim(3,54.5)
def panel(fig,pos,table,column,cmap,label,norm,letter,scale=1.):
    ax=fig.add_axes(pos);data=county.merge(table,on='county_id',how='left',validate='one_to_one')
    nonpositive=data.net_tco2.le(0) if 'net_tco2' in data else pd.Series(False,index=data.index)
    if column in ('net_tco2','usd_per_net_tco2'):data.loc[nonpositive,column]=np.nan
    data[column]=data[column].where(data[column]>0) if isinstance(norm,LogNorm) else data[column]
    if scale!=1:data[column]/=scale
    data.plot(ax=ax,column=column,cmap=cmap,norm=norm,linewidth=0,missing_kwds={'color':'#E8E8E8'},zorder=1)
    if column in ('net_tco2','usd_per_net_tco2') and nonpositive.any():data.loc[nonpositive].plot(ax=ax,facecolor='#C4C4C4',edgecolor='#555555',hatch='////',linewidth=.15,zorder=2)
    frame(ax);ax.text(0,1.035,letter,transform=ax.transAxes,fontweight='bold',fontsize=11)
    pp=ax.get_position();cax=fig.add_axes([pp.x1+.006,pp.y0+.03*pp.height,.008,pp.height*.94])
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax)
    cb.set_label(label,fontsize=6.8,labelpad=4);cb.ax.tick_params(labelsize=6,length=2,pad=1)
    return ax
def save(fig,name):
    fig.savefig(F/(name+'.png'),facecolor='white')
    fig.savefig(F/(name+'.pdf'),facecolor='white');plt.close(fig);print('Saved',name,flush=True)
