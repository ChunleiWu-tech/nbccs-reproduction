"""Broaden transport search without relaxing protected land or data masks."""
from pathlib import Path
import sys,json
import pandas as pd,numpy as np
from scipy.spatial import cKDTree
sys.stdout.reconfigure(encoding='utf-8')
O=Path(__file__).resolve().parents[1];I=O/'Inputs'
s=pd.read_csv(I/'township_full_inventory.csv');d=pd.read_csv(I/'planning_destination_cells.csv')
d=d[~d.groundwater_unknown].reset_index(drop=True)
if 'inside_mapped_mainland' in d:d=d[d.inside_mapped_mainland].reset_index(drop=True)
def xyz(lon,lat):
    lon=np.radians(lon);lat=np.radians(lat)
    return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
tree=cKDTree(xyz(d.lon,d.lat));chord,idx=tree.query(xyz(s.lon,s.lat),k=min(64,len(d)))
edges=pd.DataFrame({'source_id':np.repeat(s.source_id.to_numpy(),idx.shape[1]),
 'destination_id':d.destination_id.to_numpy()[idx].ravel(),
 'total_road_equivalent_km':(2*6371.0088*np.arcsin(np.minimum(1,chord/2))*1.25).ravel()})
# Include route-specific alternatives so a nearby above-ground candidate does
# not hide a slightly farther, less costly eligible underground destination.
extra=[]
for risk in [False,True]:
    subset=d[d.groundwater_sensitive.eq(risk)].reset_index(drop=True)
    tt=cKDTree(xyz(subset.lon,subset.lat))
    dd,ii=tt.query(xyz(s.lon,s.lat),k=min(32,len(subset)))
    extra.append(pd.DataFrame({'source_id':np.repeat(s.source_id.to_numpy(),ii.shape[1]),
      'destination_id':subset.destination_id.to_numpy()[ii].ravel(),
      'total_road_equivalent_km':(2*6371.0088*np.arcsin(np.minimum(1,dd/2))*1.25).ravel()}))
queue=O/'Results/candidate_expansion_requests.csv'
if queue.exists():
    requests=pd.read_csv(queue)
    source_tree=cKDTree(xyz(s.lon,s.lat))
    neighborhoods=source_tree.query_ball_point(xyz(requests.lon,requests.lat),2*np.sin(50/(2*6371.0088)))
    selected=np.unique(np.concatenate(neighborhoods)).astype(int)
    ss=s.iloc[selected]
    dd,ii=tree.query(xyz(ss.lon,ss.lat),k=min(4096,len(d)))
    extra.append(pd.DataFrame({'source_id':np.repeat(ss.source_id.to_numpy(),ii.shape[1]),
      'destination_id':d.destination_id.to_numpy()[ii].ravel(),
      'total_road_equivalent_km':(2*6371.0088*np.arcsin(np.minimum(1,dd/2))*1.25).ravel()}))
existing=I/'candidate_transport_edges.csv'
if existing.exists():
    prior=pd.read_csv(existing,usecols=['source_id','destination_id','total_road_equivalent_km'])
    prior=prior[prior.destination_id.isin(d.destination_id)]
    extra.append(prior)
edges=pd.concat([edges]+extra,ignore_index=True).drop_duplicates(['source_id','destination_id'])
edges['near_source_preferred']=edges.total_road_equivalent_km.le(5.)
edges['distance_eligible']=True
edges.to_csv(I/'candidate_transport_edges.csv',index=False,encoding='utf-8-sig')
summary={'preferred_one_way_road_equivalent_km':5.,'distance_upper_cap_km':None,
 'policy':'Search beyond preferred range when needed; same per-wet-tonne-km price; do not delete source mass',
 'sources':len(s),'known_groundwater_candidate_cells':len(d),'candidates_per_source':idx.shape[1],
 'candidate_edges':len(edges),'pool_scope':'previously generated nonexcluded planning cells; nearest known-groundwater cells from that pool',
 'maximum_nearest_candidate_road_equivalent_km':float(edges.groupby('source_id').total_road_equivalent_km.min().max()),
 'ecology_or_reserve_mask_relaxed':False,'unknown_groundwater_auto_pass':False}
(O/'Results/expanded_search_policy.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
