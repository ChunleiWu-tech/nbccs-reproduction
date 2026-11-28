from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,FormatStrFormatter

O=Path(__file__).resolve().parents[1];D=O/'Results';F=O/'Figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Arial','font.size':11.5,'axes.spines.top':False,
 'axes.spines.right':False,'axes.labelsize':11.5,'xtick.labelsize':10,'ytick.labelsize':10,
 'svg.fonttype':'none','axes.linewidth':.8,'savefig.facecolor':'white'})
fig,axs=plt.subplots(2,2,figsize=(12,7.5),gridspec_kw={'wspace':.36,'hspace':.4})
ax=axs[0,0]
fod=pd.read_csv(D/'IPCC_finite_time_retention_analogue.csv')
base=fod[fod.parameter_case.eq('default')]
band=fod.groupby('age_years').eta_carbon_analogue.agg(['min','max'])
ax.fill_between(band.index,100*band['min'],100*band['max'],color='#DCE4E9',label='Parameter endpoint envelope')
styles=['-','--','-.',':']
labels={'temperate_dry':'Temperate dry','temperate_wet':'Temperate wet',
        'tropical_dry':'Tropical dry','tropical_wet':'Tropical wet'}
for i,(climate,g) in enumerate(base.groupby('climate_case')):
    ax.plot(g.age_years,100*g.eta_carbon_analogue,color='#286B8A',ls=styles[i],lw=1.5,label=labels[climate])
ax.axhline(95,color='#383838',lw=1,ls=(0,(3,3)))
ax.text(98,95.35,'95% reference',ha='right',va='bottom',fontsize=9.5)
ax.set(xlim=(0,100),ylim=(80,100.5),xlabel='Age of stored cohort (years)',ylabel='Carbon retained (%)\nUnderground burial analogue')
ax.set_xticks([0,20,40,60,80,100]);ax.legend(loc='lower left',fontsize=8.8,frameon=False,ncol=2,
                columnspacing=.8,handlelength=2.5)
ax.grid(axis='y',color='#E7E7E7',lw=.5)

grid=pd.read_csv(D/'joint_retention_response.csv')
reference=grid[grid.system.eq('mixed') & np.isclose(grid.eta_agriculture_at_common_H,.95)
               & np.isclose(grid.eta_forestry_at_common_H,.95)].iloc[0]
g=grid[grid.system.eq('mixed') & grid.eta_agriculture_at_common_H.ge(.3) & grid.eta_forestry_at_common_H.ge(.7)]
for ax,metric,cmap,barlabel in [
  (axs[0,1],'conditional_net_MtCO2e','Blues','Conditional net quantity\n(Mt CO$_2$e per annual cohort)'),
  (axs[1,0],'USD_per_conditional_net_tCO2e','YlOrBr','Cost (USD per conditional net t CO$_2$e)')]:
    pivot=g.pivot(index='eta_forestry_at_common_H',columns='eta_agriculture_at_common_H',values=metric)
    x=pivot.columns.to_numpy()*100;y=pivot.index.to_numpy()*100;z=pivot.to_numpy()
    im=ax.pcolormesh(x,y,z,cmap=cmap,shading='nearest',rasterized=True)
    levels=[400,500,600] if metric.startswith('conditional') else [23,25,30,35,40]
    contours=ax.contour(x,y,z,levels=[v for v in levels if np.nanmin(z)<v<np.nanmax(z)],
                        colors='#5F6365',linewidths=.65,alpha=.9)
    row = int(np.argmin(abs(y-88)))
    vals = z[row]
    positions = [(float(np.interp(v, vals if vals[0]<vals[-1] else vals[::-1], x if vals[0]<vals[-1] else x[::-1])),float(y[row])) for v in contours.levels]
    ax.clabel(contours,fmt='%.0f',inline=True,fontsize=8.5,manual=positions)
    ax.scatter([95],[95],s=38,c='white',edgecolors='#161616',linewidths=1.1,zorder=5)
    value=float(reference[metric])
    ax.annotate(f'{value:.2f}',xy=(95,95),xytext=(81,91),textcoords='data',fontsize=9,
                arrowprops={'arrowstyle':'-','lw':.75,'color':'#333333'},
                bbox={'boxstyle':'round,pad=.15','facecolor':'white','edgecolor':'none','alpha':.9})
    ax.set(xlim=(30,100),ylim=(70,100),xlabel='Agricultural carbon retention at H (%)',
           ylabel='Forestry carbon retention at H (%)')
    ax.set_xticks([30,50,70,90,100]);ax.set_yticks([70,80,90,100])
    cb=fig.colorbar(im,ax=ax,pad=.025,fraction=.045);cb.set_label(barlabel,fontsize=10)
    cb.ax.tick_params(labelsize=9)

ax=axs[1,1]
gas=pd.read_csv(D/'storage_methane_diagnostic.csv')
gas=gas[gas.system.eq('mixed') & gas.eta_agriculture_at_common_H.ge(.5)]
for q,label,color,style in [(0,'q = 0.00','#286B8A','-'),
                           (.45,'q = 0.45','#BA7A2D','--'),
                           (.5,'q = 0.50','#A35F83',':')]:
    line=gas[np.isclose(gas.lost_C_fraction_escaping_as_CH4_C,q)]
    ax.plot(line.eta_agriculture_at_common_H*100,line.conditional_net_MtCO2e,
             label=label,color=color,ls=style,lw=1.8)
ax.axhline(0,color='#383838',lw=.8)
ax.set(xlim=(50,100),xlabel='Agricultural carbon retention at H (%)',
       ylabel='Conditional net quantity\n(Mt CO$_2$e per annual cohort)')
ax.set_xticks([50,60,70,80,90,100]);ax.grid(axis='y',color='#E7E7E7',lw=.5)
ax.legend(loc='upper left',frameon=True,facecolor='white',edgecolor='none',framealpha=.95,
          fontsize=9.5,title='Lost C emitted as CH$_4$-C',title_fontsize=9.5)
ax.text(.98,.03,'Forestry retention fixed at 95%',ha='right',va='bottom',transform=ax.transAxes,fontsize=9.5)

for letter,ax in zip('abcd',axs.flat):
    ax.text(-.13,1.035,letter,transform=ax.transAxes,fontweight='bold',fontsize=13)
fig.subplots_adjust(left=.08,right=.95,top=.96,bottom=.18)
fig.text(.08,.045,'b-c: fixed deployment, 20-year financial costs and operating GHG deductions. '
         'H is a common conditional retention horizon.\n'
         'a: underground wood-class analogue; straw mapping follows IPCC p. 3.10. '
         'd: q is the lost-carbon share emitted as CH$_4$-C.',fontsize=9.5,ha='left',va='center',linespacing=1.5)
fig.savefig(F/'Retention_sensitivity.png',dpi=260)
fig.savefig(F/'Retention_sensitivity.svg')
plt.close(fig)
print(str(F/'Retention_sensitivity.png'))
