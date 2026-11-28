"""Six county maps of underground net removal and costs for the original scenarios."""
from pathlib import Path
import sys
O=Path(__file__).resolve().parents[1]
bootstrap=(O/'Code/map_layout.py').read_text(encoding='utf-8')
bootstrap=bootstrap.replace('fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax)',"fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,extend='max' if column=='usd_per_net_tco2' else 'neither')")
exec(compile(bootstrap,str(O/'Code/map_layout.py'),'exec'))
from matplotlib.colors import BoundaryNorm
cases=['low','median','high'];tables={case:pd.read_csv(T/f'underground_{case}_county_results.csv') for case in cases}
summary=pd.read_csv(T/'underground_three_scenario_summary.csv').set_index('scenario')
netnorm=LogNorm(.001,max(t.net_tco2.max() for t in tables.values())/1000)
costnorm=BoundaryNorm([0,10,20,30,50,75,100],256,extend='max')
fig=plt.figure(figsize=(10.5,6.6))
for j,case in enumerate(cases):
    x=.025+j*.33
    ax=panel(fig,[x,.56,.265,.35],tables[case],'net_tco2','GnBu','Operational net (kt CO₂e yr⁻¹)',netnorm,chr(97+j),1000)
    label={'low':'Low','median':'Median','high':'High'}[case]
    ax.text(0,-.12,f'{label}: {summary.loc[case,"net_MtCO2e"]:.2f} Mt CO₂e yr⁻¹',transform=ax.transAxes,fontsize=7)
    ax=panel(fig,[x,.12,.265,.35],tables[case],'usd_per_net_tco2','YlOrBr','Cost (USD per net t CO₂e)',costnorm,chr(100+j))
    ax.text(0,-.12,f'{label}: USD {summary.loc[case,"USD_per_net_tCO2e"]:.2f} per net t CO₂e',transform=ax.transAxes,fontsize=7)
fig.text(.025,.025,'Underground configurations; same residue inventory; 20 annual storage cohorts; costs discounted at 8%. Grey: no modeled data, including Taiwan. Hatching: non-positive net; unit cost undefined.',fontsize=6.7)
save(fig,'FigureS15')
