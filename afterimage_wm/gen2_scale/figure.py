"""Paired seed visualization. The largest checkpoint is explicitly separated."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

doc=Path(__file__).resolve().parents[2]/'docs/evidence/afterimage-gen2-scale'
data=json.loads((doc/'results.json').read_bytes())
seeds=data['plan']['seeds']
colors=['#4c6173','#167869','#bf5b2a','#7357a0']
widths=[128,384,768,1792]
labels=['684K','5.24M','20.19M','107.62M']
fig,axes=plt.subplots(1,3,figsize=(13,5.25),gridspec_kw={'width_ratios':[1.1,1,1]})
fig.subplots_adjust(top=.735,left=.072,right=.967,bottom=.235,wspace=.28)
dark='#203144'
fig.text(.032,.91,'Afterimage V2   /   Does width improve planning?',fontsize=19,weight='bold',color=dark)
fig.text(.033,.84,'Each size uses the same tracked demonstrations, 2,400 optimizer steps and eight candidate actions.',fontsize=11,color='#536779')
for ax in axes:
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dce4e8')
    ax.spines[:].set_visible(False)
    ax.tick_params(labelsize=9,length=0,pad=6,color=dark,labelcolor=dark)
a=axes[0]
a.set_title('Validation loss',loc='left',fontsize=12,weight='bold',pad=12,color=dark)
for w,c,label in zip(widths,colors,labels):
    curves=[data['training'][f'w{w}s{seed}']['valid'] for seed in (seeds[:1] if w==1792 else seeds)]
    y=np.mean(curves,axis=0)
    a.plot(range(1,13),y,color=c,lw=2,ls='--' if w==1792 else '-',label=label)
    a.scatter(12,y[-1],color=c,s=22)
if 'reducedRate' in data['training']:
    y=data['training']['reducedRate']['valid']
    a.plot(range(1,13),y,color=colors[-1],lw=1.8,ls=':',label='Lower LR')
    a.scatter(12,y[-1],color=colors[-1],marker='^',s=30)
a.set_xticks([1,3,6,9,12])
a.set_xlabel('Epoch',fontsize=9,color=dark)
a.set_yscale('log')
a.legend(fontsize=8,frameon=False,ncol=2,loc='best',columnspacing=.9)
for ax,area,title in zip(axes[1:],[data['cells']['both'],data['all']],['New worlds and laws','All test cases']):
    goals=area['goals']
    ax.set_title(f'{title}   /   {goals} goals',fontsize=11.5,loc='left',weight='bold',pad=12,color=dark)
    base=area['runs']['analytic']['raw']/goals
    ax.axhline(base,color='#536779',ls='--',lw=1.5)
    for i,(w,c) in enumerate(zip(widths,colors)):
        s=seeds[:1] if w==1792 else seeds
        vals=[area['runs'][f'w{w}s{j}']['routed']/goals for j in s]
        if len(vals)>1:
            ax.plot([i,i],[min(vals),max(vals)],color=c,lw=1.7)
            ax.scatter([i]*3,vals,ec=c,fc='white',lw=1.6,s=45,zorder=3)
        ax.scatter(i,np.mean(vals),color=c,s=55,marker='D' if w!=1792 else 's',zorder=4)
    if 'reducedRate' in area['runs']:
        ax.scatter(3.12,area['runs']['reducedRate']['routed']/goals,color=colors[-1],s=62,marker='^',zorder=4)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=1))
    ax.set_xlim(-.45,3.5)
    ax.set_xticks(range(4),labels)
    ax.margins(y=.2)
    ax.set_xlabel('Parameters',fontsize=9,color=dark)
fig.text(.032,.089,'Planning uses the lower demonstration error between one checkpoint and the analytic estimator. The dashed horizontal line marks analytic alone.',fontsize=9.5,color=dark)
fig.text(.032,.042,'Circles show seeds and diamonds their mean. At 107.62M, one seed used the original rate (square) and a lower rate (triangle). Loss is on a log scale.',fontsize=9.5,color=dark)
fig.savefig(doc/'widths.png',dpi=150,facecolor='white')
