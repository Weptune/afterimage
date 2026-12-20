"""Plot paired contrasts from the factorial screen."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

doc=Path(__file__).resolve().parents[2]/'docs/evidence/afterimage-gen2-factorial'
data=json.loads((doc/'summary.json').read_bytes())
names=['24 laws vs 6','24,000 vs 4,800 clips','5.24M vs 684K','20.19M vs 684K','107.62M vs 684K','Average vs analytic']
keys=['laws','clips','w384-128','w768-128','w1792-128','vsAnalytic']
ink='#122e45'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'xtick.color':ink,
                     'ytick.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink})
fig,panels=plt.subplots(1,2,figsize=(12.4,6.15),dpi=160)
fig.subplots_adjust(left=.215,right=.97,wspace=.14,bottom=.21,top=.74)
fig.text(.035,.913,'Afterimage   /   Transfer to six held-out physical laws',size=18,weight='bold')
fig.text(.035,.854,'V2 with replay selection    •    RTX 3050 Laptop    •    40 runs    •    one initialization per size',size=11)
for j,(ax,k,title,factor) in enumerate(zip(panels,['both','fde'],
        ['Paired planning gain (percentage points)','Reduction in endpoint error (cm)'],[100,-100])):
    ax.set_title(title,loc='left',weight='bold',fontsize=11.5,pad=10)
    ax.set_ylim(-.5,5.5)
    ax.set_yticks(range(5,-1,-1),names if not j else ['']*6)
    ax.tick_params(axis='both',length=0,pad=9)
    ax.spines[:].set_visible(False)
    ax.axvline(0,color=ink,lw=1,alpha=.7)
    ax.axhline(.5,color='#cad7df',lw=.8)
    ax.grid(axis='x',alpha=.2)
    for panel,label,dy,c in [('both','New families only',.125,'#1365ac'),('all','All families',-.125,'#b55219')]:
        vals=data[panel]['hybrid']['differences']
        for i,key in enumerate(keys):
            x,low,high=[v*factor for v in vals[key][k]]
            lo,hi=sorted([low,high])
            ax.plot([lo,hi],[5-i+dy]*2,color=c,lw=1.8,alpha=.78,solid_capstyle='round')
            ax.plot(x,5-i+dy,'o',ms=6,color=c,markeredgewidth=.75,markeredgecolor='white',
                    label=label if not i else None)
    ax.margins(x=.09)
fig.legend(*panels[0].get_legend_handles_labels(),frameon=False,ncol=2,loc='lower left',
           bbox_to_anchor=(.024,.077),handletextpad=.1,columnspacing=1.2)
fig.text(.47,.113,'Positive values favor the first condition.',size=10,weight='bold')
fig.text(.035,.041,'Dots show balanced averages. Lines show 95% paired bootstrap intervals over 5 or 10 layouts. Seed uncertainty is excluded.',size=9.5)
fig.savefig(doc/'effects.png',facecolor='white')

