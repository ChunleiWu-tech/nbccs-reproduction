"""Four nonredundant main panels; net-removal comparisons remain in SI."""
from pathlib import Path
import sys
O=Path(__file__).resolve().parents[1]
# Reuse the already verified county, Taiwan and nine-dash map renderer only.
bootstrap=(O/'Code/map_layout.py').read_text(encoding='utf-8')
bootstrap=bootstrap.replace('fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax)',"fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,extend='max' if column=='usd_per_net_tco2' else 'neither')")
exec(compile(bootstrap,str(O/'Code/map_layout.py'),'exec'))
from matplotlib.colors import BoundaryNorm
assign=pd.read_csv(T/'full_source_assignments.csv')
x=assign.merge(joined.rename(columns={'county_id':'destination_county_id'}),on='destination_id',validate='many_to_one')
assert x.destination_county_id.notna().all()
x['wet_payload']=x.assigned_retained_tco2*x.wet_ratio
x['wet_payload_km']=x.wet_payload*x.road_km
x['above_retained']=x.assigned_retained_tco2*x.aboveground
destination=x.groupby('destination_county_id').agg(retained_tco2=('assigned_retained_tco2','sum'),net_tco2=('annualized_modeled_net_tco2','sum'),
 cost_usd=('annualized_cost_usd','sum'),above_retained=('above_retained','sum'),wet_payload=('wet_payload','sum'),wet_payload_km=('wet_payload_km','sum')).rename_axis('county_id').reset_index()
destination['usd_per_net_tco2']=destination.cost_usd/destination.net_tco2.where(destination.net_tco2.gt(0))
destination['aboveground_percent']=100*destination.above_retained/destination.retained_tco2
destination['wet_weighted_road_km']=destination.wet_payload_km/destination.wet_payload
destination.to_csv(T/'destination_county_deployment_results.csv',index=False,encoding='utf-8-sig')
np.testing.assert_allclose(destination.cost_usd.sum(),assign.annualized_cost_usd.sum(),rtol=1e-12)
plt.rcParams['font.size']=7
net_all=pd.concat([hybrid.net_tco2,baseline.net_tco2])/1000
netnorm=LogNorm(max(.001,net_all[net_all.gt(0)].min()),net_all.max())
allcost=pd.concat([hybrid.usd_per_net_tco2,baseline.usd_per_net_tco2,destination.usd_per_net_tco2])
costnorm=BoundaryNorm([0,10,20,30,50,75,100],256,extend='max')
pos=[[.025,.555,.30,.39],[.395,.555,.30,.39],[.025,.075,.30,.39],[.395,.075,.30,.39]]
fig=plt.figure(figsize=(10.5,6.6))
ax=panel(fig,pos[0],destination,'usd_per_net_tco2','YlOrBr','Cost (USD per net t CO₂e)',costnorm,'a')
ax.text(0,-.075,f'National mean cost: USD {summary["levelized_USD_per_modeled_net_tCO2"]:.2f}',transform=ax.transAxes,fontsize=7)
cmap=LinearSegmentedColormap.from_list('storage_mode',['#0072B2','#CBE1ED','#F5E1D1','#D55E00'])
ax=panel(fig,pos[1],destination,'aboveground_percent',cmap,'Above-ground share of destination input (%)',Normalize(0,100),'b')
ax.legend(handles=[Patch(facecolor='#0072B2',label='Below ground'),Patch(facecolor='#D55E00',label='Above ground')],loc='lower left',bbox_to_anchor=(0,-.14),frameon=False,ncol=2,fontsize=6.8)
roadnorm=LogNorm(2,max(10,destination.wet_weighted_road_km.max()))
ax=panel(fig,pos[2],destination,'wet_weighted_road_km','YlGnBu','Wet-mass-weighted road-equivalent distance (km)',roadnorm,'c')
ax.text(0,-.075,f'National wet-mass mean: {summary["transport_wet_mass_weighted_mean_km"]:.2f} km',transform=ax.transAxes,fontsize=7)
ax=panel(fig,pos[3],pool.reset_index(),'capacity_used_percent','Purples','Candidate land capacity used at year 20 (%)',Normalize(0,100),'d')
ax.text(0,-.075,f'{summary["occupied_20yr_km2"]:,.2f} km² occupied at year 20',transform=ax.transAxes,fontsize=7)
stages=pd.read_csv(T/'hybrid_cost_stages.csv')
short=['Farmer payment','Baling','Drying','Transport','Earthworks','Sealing membrane','N₂ injection','Compaction','Monitoring install.','Monitoring OPEX','Land lease','Canopy/civil + fire','Canopy repair/ins.','Engineering services/reserve']
assert len(stages)==len(short)==14
cost_ax=fig.add_axes([.845,.555,.132,.385]);values=stages.usd_per_annualized_modeled_net_tco2
cost_ax.barh(np.arange(len(stages)),values,color=['#8B949E']*4+['#0072B2']+['#8B949E']*6+['#D55E00']*3,height=.68)
cost_ax.set_yticks(np.arange(len(stages)),short,fontsize=6.1);cost_ax.invert_yaxis();cost_ax.set_xlim(0,values.max()*1.23)
cost_ax.set_xlabel('USD per net t CO₂e',fontsize=6);cost_ax.tick_params(axis='both',labelsize=6,length=2,pad=2)
for i,v in enumerate(values):cost_ax.text(v+values.max()*.025,i,f'{v:.2f}',ha='left',va='center',fontsize=5.8)
area=assign.groupby('route').occupied_20yr_m2.sum()/1e6
land_ax=fig.add_axes([.845,.28,.132,.16]);land_ax.bar(['Below\nground','Above\nground'],[area['below_ground'],area['above_ground']],color=['#0072B2','#D55E00'],width=.55)
land_ax.set_ylabel('Occupied land at year 20 (km²)',fontsize=6.7);land_ax.tick_params(labelsize=6.5,length=2)
for i,v in enumerate([area['below_ground'],area['above_ground']]):land_ax.text(i,v*1.03,f'{v:,.2f}',ha='center',fontsize=6.5)
land_ax.set_ylim(0,area.max()*1.22)
route_ax=fig.add_axes([.845,.095,.132,.10]);shares=[summary['belowground_retained_MtCO2'],summary['aboveground_retained_MtCO2']];shares=np.array(shares)/sum(shares)*100
route_ax.barh([1,0],shares,color=['#0072B2','#D55E00']);route_ax.set_yticks([1,0],['Below ground','Above ground'],fontsize=6.2)
route_ax.set_xlabel('Share of assigned input (%)',fontsize=6.3);route_ax.tick_params(labelsize=6,length=2);route_ax.set_xlim(0,112)
for y,v in zip([1,0],shares):route_ax.text(v+2,y,f'{v:.2f}%',va='center',fontsize=6.2)
fig.text(.025,.018,'Grey: no modeled data, including Taiwan. Low-cost shared process; 5 m effective stack; 20-year evaluation at 8%.',fontsize=6.5)
save(fig,'Figure6')

fig=plt.figure(figsize=(10.5,6.6));positions=[[.035,.55,.35,.39],[.535,.55,.35,.39],[.035,.075,.35,.39],[.535,.075,.35,.39]]
for pos,table,col,cm,label,norm,ltr,scale in [
 (positions[0],baseline,'net_tco2','GnBu','Burial reference operational net (kt CO₂e yr⁻¹)',netnorm,'a',1000),
 (positions[1],hybrid,'net_tco2','GnBu','Mixed operational net (kt CO₂e yr⁻¹)',netnorm,'b',1000),
 (positions[2],baseline,'usd_per_net_tco2','YlOrBr','Burial cost (USD per net t CO₂e)',costnorm,'c',1),
 (positions[3],hybrid,'usd_per_net_tco2','YlOrBr','Mixed cost (USD per net t CO₂e)',costnorm,'d',1)]:panel(fig,pos,table,col,cm,label,norm,ltr,scale)
fig.text(.035,.025,'Low-cost underground and mixed strategy; 20-year evaluation at 8%. Hatching: non-positive net; unit cost undefined.',fontsize=6.7)
save(fig,'FigureS16')

fig,axes=plt.subplots(2,2,figsize=(10.5,6.5));fig.subplots_adjust(left=.105,right=.96,bottom=.12,top=.95,wspace=.42,hspace=.5)
for ax,l in zip(axes.flat,'abcd'):ax.text(-.12,1.05,l,transform=ax.transAxes,fontweight='bold',fontsize=11)
ledger=pd.read_csv(T/'independent_annual_inventory_cashflow.csv')
axes[0,0].plot(ledger.year,ledger.equivalent_expenditure_USD/1e9,color='#0072B2',label='Equivalent expenditure schedule')
axes[0,0].axhline(summary['annualized_modeled_cost_billion_USD'],color='#D55E00',linestyle='--',label='Equivalent annual expenditure')
axes[0,0].set(xlabel='Planning year',ylabel='Quantified expenditure (billion USD yr⁻¹)',xticks=[0,5,10,15,20]);axes[0,0].legend(frameon=False,fontsize=6.5)
sens=pd.read_csv(T/'construction_factor_sensitivity.csv')
axes[0,1].plot(sens.construction_factor_kgCO2e_per_m2,sens.modeled_annualized_net_MtCO2,color='#D55E00')
factory=summary['annualized_modeled_net_MtCO2']-summary['aboveground_new_covered_area_m2_per_year']*267.1/1e9
axes[0,1].scatter([267.1],[factory],color='#D55E00',s=20,label='Industrial-building reference')
axes[0,1].set(xlabel='Additional material-emission intensity (kg CO₂e m⁻²)',ylabel='Net removal after additional material emissions\n(Mt CO₂e yr⁻¹)');axes[0,1].legend(frameon=False,fontsize=6.5)
years=np.arange(1,21)
axes[1,0].plot(years,area['below_ground']/20*years,label='Below ground',color='#0072B2');axes[1,0].plot(years,area['above_ground']/20*years,label='Above ground',color='#D55E00')
axes[1,0].set(xlabel='Year',ylabel='Cumulative occupied land (km²)',xticks=[1,5,10,15,20]);axes[1,0].legend(frameon=False,fontsize=7)
cols=[c for c in assign if c.endswith('_ghg_kg_per_retained_tco2') and not c.startswith('Building structural')]
vals=[float((assign[c]*assign.assigned_retained_tco2).sum()/1e9) for c in cols]
labels=[c.replace('_ghg_kg_per_retained_tco2','') for c in cols]
axes[1,1].barh(labels,vals,color='#8B949E');axes[1,1].invert_yaxis();axes[1,1].set_xlabel('Quantified operating GHG (Mt CO₂e yr⁻¹)');axes[1,1].tick_params(axis='y',labelsize=6.7)
save(fig,'FigureS17')
import subprocess
subprocess.run([sys.executable,str(O/'Code/make_three_scenario_figure.py')],check=True)
print('Figure 6 mixed strategy; S15 underground configurations; S16 spatial comparison; S17 accounting')
