"""Refine infeasible township centroids using original positive resource grids.

Preserves each township/feedstock's mass. Empty spatial support remains an
explicit unresolved data issue; no mass is deleted or moved to invented points.
"""
from pathlib import Path
from paths import raw_root, source_path
import sys,json
import pandas as pd,numpy as np,geopandas as gpd
sys.stdout.reconfigure(encoding='utf-8')
R=raw_root();O=Path(__file__).resolve().parents[1]
t=pd.read_csv(O/'Inputs/township_full_inventory.csv');bad=pd.read_csv(O/'Results/no_distance_eligible_sources.csv')
path=R/'工程文件 gis/绘图/全部/统计表3/init_data/矢量数据/2/2019全国乡镇街道边界/2019全国乡镇街道边界.shp'
zones=gpd.read_file(path,fids=(bad.town_id-1).astype(int).tolist(),fid_as_index=True)
zones['town_id']=zones.index+1;zones=zones[['town_id','geometry']].reset_index(drop=True)
sp=['稻谷','小麦','玉米','其他秸秆','林业生长']
files=['RICE资源点.shp','WHEA资源点.shp','MAIZ资源点.shp','OTHERS资源点.shp','林业资源点.shp']
by_stock={};records=[];issues=[]
for s,name in zip(sp,files):
    g=gpd.read_file(R/'工程文件 gis/绘图/全部/统计表3/init_data/output/资源栅格转点'/name)
    g=g[g.grid_code.gt(0)].copy();g['point_lon']=g.geometry.x;g['point_lat']=g.geometry.y
    joined=gpd.sjoin(g,zones,how='inner',predicate='intersects')
    assert not joined.duplicated(['pointid','town_id']).any()
    by_stock[s]=joined
for source in bad.itertuples():
    parts=[]
    for s in sp:
        amount=float(getattr(source,s))
        if amount<=0:continue
        support=by_stock[s];support=support[support.town_id.eq(source.town_id)]
        if support.empty:
            issues.append({'source_id':source.source_id,'town_id':source.town_id,'stock':s,'dry_t':amount,
              'issue':'positive township inventory has no positive original resource-grid point inside its polygon'})
            parts.append({'lon':source.lon,'lat':source.lat,s:amount,'support':'unresolved_original_centroid'})
        else:
            weights=support.grid_code/support.grid_code.sum()
            parts.extend({'lon':r.point_lon,'lat':r.point_lat,s:amount*w,'support':'original_positive_resource_grid'} for r,w in zip(support.itertuples(),weights))
    split=pd.DataFrame(parts).reindex(columns=['lon','lat','support']+sp).fillna({s:0. for s in sp})
    split=split.groupby(['lon','lat','support'],as_index=False)[sp].sum()
    for i,row in split.iterrows():
        mass=float(row[sp].sum());rec={'county_id':source.county_id,'town_id':source.town_id,
          'source_id':source.source_id+':grid:'+str(i),'parent_source_id':source.source_id,
          'lon':row.lon,'lat':row.lat,**row[sp].to_dict(),'dry_total_t':mass,
          'wet_total_t':sum(float(row[s])/(.75 if s=='林业生长' else .8) for s in sp),
          'retained_tco2':source.retained_tco2*mass/source.dry_total_t,
          'source_spatial_basis':row.support}
        records.append(rec)
ordinary=t[~t.source_id.isin(bad.source_id)].copy()
ordinary['parent_source_id']=ordinary.source_id;ordinary['source_spatial_basis']='township_resource_centroid'
refined=pd.concat([ordinary,pd.DataFrame(records)],ignore_index=True)
for s in sp:np.testing.assert_allclose(refined[s].sum(),t[s].sum(),atol=1e-5)
np.testing.assert_allclose(refined.groupby('county_id').retained_tco2.sum(),t.groupby('county_id').retained_tco2.sum(),atol=1e-5)
refined.to_csv(O/'Inputs/refined_source_inventory.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(issues,columns=['source_id','town_id','stock','dry_t','issue']).to_csv(O/'Results/resource_grid_support_gaps.csv',index=False,encoding='utf-8-sig')
summary={'refined_townships':len(bad),'refined_source_nodes':len(records),'total_source_nodes':len(refined),
         'dry_mass_conservation_pass':True,'county_retained_mass_conservation_pass':True,
         'unsupported_township_feedstock_pairs':len(issues),
         'unsupported_dry_mass_t':float(sum(i['dry_t'] for i in issues))}
(O/'Results/source_refinement_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
