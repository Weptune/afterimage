"""Plot individual training seeds and paired layout uncertainty."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

DOC=Path(__file__).resolve().parents[2]/'docs/evidence/afterimage-gen2-residual'
data=json.loads((DOC/'results.json').read_bytes())
plan=json.loads((DOC/'plan.json').read_bytes())
seeds=plan['seeds']
colors=['#293949','#087e77','#c55624']
labels=['Analytic','Residual','Residual + counterfactual']
fig,(left,right)=plt.subplots(1,2,figsize=(12,5.4),gridspec_kw={'width_ratios':[1.35,1]})
fig.subplots_adjust(left=.158,right=.965,bottom=.27,top=.72,wspace=.42)
fig.text(.044,.917,'Afterimage V2   /   Planning across held-out scenes',fontsize=19,weight='bold',color=colors[0])
fig.text(.045,.849,'A goal counts only if the chosen action works under each of two hidden physical settings.',fontsize=11,color='#475868')
for ax in (left,right):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e0e7eb')
    ax.tick_params(length=0,pad=7,labelcolor=colors[0],labelsize=9)
cells=['both','new-world','new-law','familiar']
names=['World + law','World only','Law only','Layout only']
for i,cell in enumerate(cells):
    row=data['cells'][cell]
    for j,(arm,col) in enumerate(zip(plan['arms'],colors)):
        y=3-i+.22*(1-j)
        m=row['arms'][arm]['both']*100
        if j:
            xs=[row['runs'][arm+str(seed)]['both']*100 for seed in seeds]
            left.plot([min(xs),max(xs)],[y]*2,c=col,lw=1.6,alpha=.65)
            left.scatter(xs,[y]*3,s=35,color='white',edgecolors=col,linewidths=1.4,zorder=3)
        left.scatter(m,y,s=42,color=col,marker='D',zorder=4,label=labels[j] if i==0 else None)
left.set_yticks([3,2,1,0],[f"{n}\n{data['cells'][c]['goals']} goals" for c,n in zip(cells,names)])
left.set_xlim(-3,103)
left.set_xticks(np.arange(0,101,20))
left.set_ylim(-.54,3.54)
left.set_title('Paired success (%)',color=colors[0],loc='left',weight='bold',fontsize=12,pad=13)
left.legend(loc='upper left',bbox_to_anchor=(-.37,-.18),ncol=3,frameon=False,fontsize=9.5,handletextpad=.25,columnspacing=1.1)
right.set_title('Both unseen   /   change in points',color=colors[0],loc='left',weight='bold',fontsize=12,pad=13)
right.axvline(0,lw=1.25,c='#748491')
right.set_ylim(-.56,2.6)
right.set_yticks([2,1,0],['Residual\nvs analytic','CF vs\nanalytic','CF vs\nresidual'])
bounds=[]
for y,k in enumerate(['cfVsResidual','cfVsAnalytic','residualVsAnalytic']):
    val=data['cells']['both'][k]
    lo,hi=np.array(val['both95'])*100
    bounds.extend([lo,hi])
    m=val['both']*100
    col=colors[1 if y==2 else 2]
    right.plot([lo,hi],[y,y],c=col,lw=2.5,solid_capstyle='round')
    right.scatter(m,y,c=col,marker='D',s=50,zorder=4)
    right.text(m,y+.18,f'{m:+.1f}',color=col,ha='center',weight='bold',fontsize=10)
right.set_xlim(min(-3,min(bounds)-4),max(3,max(bounds)+4))
right.locator_params(axis='x',nbins=5)
fig.text(.045,.089,'Diamonds show averages. Open circles show the three seeds, which can overlap. CF denotes the counterfactual arm.',color='#475868',fontsize=9)
fig.text(.045,.043,'Intervals resample entire layouts 5,000 times (95%). They describe layout variation with the three trained seeds held fixed.',color='#475868',fontsize=9)
fig.savefig(DOC/'planning.png',dpi=160,facecolor='white')

