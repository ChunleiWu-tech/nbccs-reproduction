"""Single low-cost natural-drying spatial strategy from original township stocks.

Land fractions reproduce the original planning-capacity assumptions. They are
not observations of developable parcels. Groundwater is a regional screening
indicator; above-ground containment and permanence remain engineering scenarios.
"""
from pathlib import Path
from paths import raw_root, source_path
import sys,json
import numpy as np,pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform
from scipy.spatial import cKDTree
from shapely.ops import transform as geometry_transform
from shapely.prepared import prep
from pyproj import Transformer
sys.stdout.reconfigure(encoding='utf-8')
R=raw_root();O=Path(__file__).resolve().parents[1];I=O/'Inputs'
S=O/'Inputs/Upstream_reference'
sys.path.insert(0,str(O/'Code/Dependencies'))
from nbccs_reanalysis.central_siting import _safe_union
from nbccs_reanalysis.groundwater import _open_dem
cfg=json.loads((Path(__file__).parent/'spatial_config.json').read_text(encoding='utf-8'))
sp=['稻谷','小麦','玉米','其他秸秆','林业生长']
fac=[sum([.91,1,1.056])/3,sum([.79,1,1.13])/3,sum([.71,1,1.41])/3,1.,sum([1,1.11,2.92])/3]
refined_path=I/'refined_source_inventory.csv'
if refined_path.exists():
    town=pd.read_csv(refined_path)
else:
    town=pd.read_excel(R/'经济性分析/最贵/空间分配/Town_Inputstown_points.xlsx')
    county_key=pd.read_excel(R/'工程文件 gis/绘图/全部/统计表3/init_data/npp数据/乡镇分类.xlsx')
    assert county_key.OBJECTID.is_unique
    key=county_key.set_index('OBJECTID')
    np.testing.assert_allclose(town.lon,town.town_id.map(key.x),atol=1e-6)
    np.testing.assert_allclose(town.lat,town.town_id.map(key.y),atol=1e-6)
    town['input_county_id']=town.county_id
    town['county_id']=town.town_id.map(key['所属县ID'])
    missing=town.county_id.isna()
    assert town.loc[missing,sp].fillna(0).sum().sum()==0
    town=town.loc[~missing].copy()
    town.loc[town.county_id.ne(town.input_county_id),['town_id','input_county_id','county_id']].to_csv(
        O/'Results/duplicate_county_name_ID_correction.csv',index=False,encoding='utf-8-sig')
    assert not town[['county_id','lon','lat']].isna().any().any()
    for s,f in zip(sp,fac):town[s]=pd.to_numeric(town[s],errors='raise').fillna(0.)*f
    assert town[sp].ge(0).all().all()
    town=town.groupby(['county_id','town_id'],as_index=False).agg({**{s:'sum' for s in sp},'lon':'mean','lat':'mean'})
    town['dry_total_t']=town[sp].sum(axis=1);town=town[town.dry_total_t.gt(0)].reset_index(drop=True)
old=pd.read_csv(S/'Current_results/tables/pit_location_feasibility.csv')
old_mass=old.groupby('county_id')[[f'dry_{s}_t' for s in sp]].sum()
tm=town.groupby('county_id')[sp].sum()
for s in sp:np.testing.assert_allclose(tm[s].reindex(old_mass.index).fillna(0),old_mass['dry_'+s+'_t'],rtol=1e-9,atol=1e-3)
retained=old.groupby('county_id').source_retained_tco2.sum()
town['retained_tco2']=town.dry_total_t/town.county_id.map(tm.sum(axis=1))*town.county_id.map(retained)
np.testing.assert_allclose(town.groupby('county_id').retained_tco2.sum().reindex(retained.index).fillna(0),retained,atol=1e-5)
town['wet_total_t']=sum(town[s]/(.75 if s=='林业生长' else .8) for s in sp)
if 'source_id' not in town:town['source_id']=town.county_id.astype(int).astype(str)+':'+town.town_id.astype(int).astype(str)
assert not town.source_id.duplicated().any()
print('Full inventory reconciled:',len(town),'townships;',town.retained_tco2.sum()/1e6,'Mt',flush=True)

with rasterio.open(source_path(cfg['spatial_screening']['landuse_raster'],O,R)) as land:
    transform_land=land.transform;crs=land.crs;shape=land.shape;lu=land.read(1)
    resolution=abs(land.res[0]);area=abs(land.res[0]*land.res[1])
    eco=_safe_union(source_path(cfg['spatial_screening']['ecological_sensitive_layer'],O,R),True)
    reserve=_safe_union(source_path(cfg['spatial_screening']['protected_area_layer'],O,R),False)
    convert=Transformer.from_crs('EPSG:4326',crs,always_xy=True).transform
    eco_xy=geometry_transform(convert,eco);reserve_xy=geometry_transform(convert,reserve)
    mask_path=I/'exclusion_mask.npy'
    if mask_path.exists():mask=np.load(mask_path)
    else:
        mask=rasterize([(eco_xy,1),(reserve_xy,2)],out_shape=shape,transform=transform_land,fill=0,dtype='uint8',all_touched=True)
        np.save(mask_path,mask)
    from shapely import intersects_xy
    town['ecological_function_proxy']=intersects_xy(eco,town.lon.to_numpy(),town.lat.to_numpy())
    town['nature_reserve_intersection']=intersects_xy(reserve,town.lon.to_numpy(),town.lat.to_numpy())
    town['ecology_avoidance_required']=town.ecological_function_proxy|town.nature_reserve_intersection
    fraction=np.zeros(shape,dtype=np.float32)
    fraction[(lu//10)==1]=.2;fraction[(lu//10)==2]=.4;fraction[(lu//10)==3]=1.
    fraction[np.isin(lu,[61,62,63,65])]=1.
    eligible=(fraction>0)&(mask==0)
    rows,cols=np.where(eligible)
    xx,yy=rasterio.transform.xy(transform_land,rows,cols)
    xy=np.column_stack([xx,yy]);tree=cKDTree(xy)
    tx,ty=transform('EPSG:4326',crs,town.lon.tolist(),town.lat.tolist());source_xy=np.column_stack([tx,ty])
    # Multiple candidates permit shared-cell capacity competition. Candidate
    # nearest-neighbour truncation is explicit; optimality is graph-specific.
    distance,index=tree.query(source_xy,k=16)
    chosen=np.unique(index)
    dest=pd.DataFrame({'destination_id':rows[chosen]*shape[1]+cols[chosen],
       'row':rows[chosen],'col':cols[chosen],'x':xy[chosen,0],'y':xy[chosen,1],
       'landuse_code':lu[rows[chosen],cols[chosen]],
       'planning_land_fraction':fraction[rows[chosen],cols[chosen]]})
    # Inscribed circular envelopes are strictly inside each non-excluded cell;
    # fractional available area is a capacity assumption, not parcel mapping.
    dest['available_m2']=area*np.pi/4*dest.planning_land_fraction
    lons,lats=transform(crs,'EPSG:4326',dest.x.tolist(),dest.y.tolist())
    dest['lon']=lons;dest['lat']=lats
    candidate_ids=np.asarray(rows*shape[1]+cols)[index]
    edge=pd.DataFrame({'source_id':np.repeat(town.source_id.to_numpy(),index.shape[1]),
      'destination_id':candidate_ids.reshape(-1)})
    edge=edge.merge(town[['source_id','lon','lat','ecology_avoidance_required']],on='source_id',validate='many_to_one').merge(
      dest[['destination_id','lon','lat']],on='destination_id',suffixes=('_source','_destination'),validate='many_to_one')
    lat1=np.radians(edge.lat_source);lat2=np.radians(edge.lat_destination)
    dl=np.radians(edge.lon_destination-edge.lon_source);dp=lat2-lat1
    geo=2*6371.0088*np.arcsin(np.minimum(1,np.sqrt(np.sin(dp/2)**2+np.cos(lat1)*np.cos(lat2)*np.sin(dl/2)**2)))
    edge['total_road_equivalent_km']=geo*1.25
    edge['near_source_preferred']=edge.total_road_equivalent_km.le(5.+1e-8)
    edge['distance_eligible']=True
    print('Candidate capacity graph:',len(dest),'cells;',len(edge),'edges;',len(xy),'eligible national planning cells',flush=True)

    # One combined sample read per raster, then vectorized row/column lookup.
    loc=pd.concat([town[['lon','lat']],dest[['lon','lat']]],ignore_index=True)
    import hashlib
    coordinate_hash=hashlib.sha256(loc[['lon','lat']].to_numpy().tobytes()).hexdigest()[:12]
    gwpath=I/('point_groundwater_'+coordinate_hash+'.npz')
    if gwpath.exists():
        data=np.load(gwpath);assert len(data['surface'])==len(loc)
        surface=data['surface'];gw=data['gw'];valid_count=data['valid_count']
    else:
        def sample_all(src):
            xs,ys=transform('EPSG:4326',src.crs,loc.lon.tolist(),loc.lat.tolist())
            rr,cc=rasterio.transform.rowcol(src.transform,xs,ys)
            rr=np.asarray(rr);cc=np.asarray(cc);inside=(rr>=0)&(rr<src.height)&(cc>=0)&(cc<src.width)
            values=np.full(len(loc),np.nan);a=src.read(1)
            values[inside]=a[rr[inside],cc[inside]]
            if src.nodata is not None:values[values==src.nodata]=np.nan
            return values
        with _open_dem(R,R/'dem_1km_clip.zip',cfg['groundwater_integration']['dem_archive_member']) as src:surface=sample_all(src)
        gw=np.full(len(loc),-np.inf);valid_count=np.zeros(len(loc),dtype=np.int16)
        for path in sorted((R/'地下水年度').glob('GWs*.tif')):
            with rasterio.open(path) as src:v=sample_all(src)
            finite=np.isfinite(v);gw[finite]=np.maximum(gw[finite],v[finite]);valid_count+=finite
            print('Sampled groundwater:',path.name,flush=True)
        gw[~np.isfinite(gw)]=np.nan
        np.savez_compressed(gwpath,surface=surface,gw=gw,valid_count=valid_count)
    for frame,sl in [(town,slice(0,len(town))),(dest,slice(len(town),None))]:
        frame['surface_elevation_m']=surface[sl];frame['maximum_annual_mean_gw_m']=gw[sl]
        frame['groundwater_year_count']=valid_count[sl]
        frame['groundwater_unknown']=~np.isfinite(surface[sl])|~np.isfinite(gw[sl])
        frame['burial_clearance_m']=surface[sl]-5.-gw[sl]-5.
        frame['groundwater_sensitive']=(~frame.groundwater_unknown)&frame.burial_clearance_m.lt(1.)
    town.to_csv(I/'township_full_inventory.csv',index=False,encoding='utf-8-sig')
    dest.to_csv(I/'planning_destination_cells.csv',index=False,encoding='utf-8-sig')
    edge.to_csv(I/'candidate_transport_edges.csv',index=False,encoding='utf-8-sig')
    noedge=town[~town.source_id.isin(edge.loc[edge.near_source_preferred,'source_id'])]
    summary={'township_count':len(town),'retained_tco2':float(town.retained_tco2.sum()),
      'candidate_cells':len(dest),'candidate_edges':len(edge),'nearest_candidates_per_source':16,
      'no_distance_eligible_sources':len(noedge),'no_distance_eligible_retained_tco2':float(noedge.retained_tco2.sum()),
      'source_groundwater_sensitive_retained_tco2':float(town.loc[town.groundwater_sensitive,'retained_tco2'].sum()),
      'ecology_avoidance_retained_tco2':float(town.loc[town.ecology_avoidance_required,'retained_tco2'].sum()),
      'maximum_nearest_destination_road_equivalent_km':float(edge.groupby('source_id').total_road_equivalent_km.min().max()),
      'land_capacity_scope':'original county land-use fractions spatially disaggregated; ecological-function and reserve cells excluded all-touched; hypothetical developable capacity',
      'groundwater_scope':'regional indicator, annual-mean maximum; not local shallow-water or flood engineering clearance',
      'route_geometry':'original low-cost compacted bulk density .20 agricultural/.26 forestry t per m3 for both routes'}
    (O/'Results/spatial_input_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    noedge.to_csv(O/'Results/no_distance_eligible_sources.csv',index=False,encoding='utf-8-sig')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
