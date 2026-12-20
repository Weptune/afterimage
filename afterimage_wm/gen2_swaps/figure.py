"""Display all single-law comparisons and the separate repeat estimates."""
from .analyze import DOC,PLAN,read
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

first,second=[read(DOC/f'results{seed}.json')['fresh'] for seed in (PLAN['seed'],PLAN['replicate'])]
labels=['Tether','Soft wall','Guide rail','Centrifugal','Cross spring','Updraft','Magnus','Quadratic drag',
        'Drive torque','Belt','Spin brake','Shear','Fin','Dry brake','Alignment','Floor jet','Lateral drag','Fall brake']
names=dict(zip(PLAN['candidates'],labels,strict=True))
ordered=sorted(names,key=lambda l:first['bungee']['hybrid']['scores'][l]['fde'])
ink,blue,orange='#122e45','#105da7','#b74510'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'xtick.color':ink,
                     'ytick.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink})
fig,axes=plt.subplots(1,2,figsize=(11,8.7),dpi=145)
fig.subplots_adjust(left=.18,right=.965,wspace=.19,bottom=.175,top=.825)
fig.text(.035,.94,'Afterimage    /    Which training laws transfer?',fontsize=18,weight='bold')
fig.text(.035,.9,'One law replaces friction. Five stay fixed. Results average the 5M and 20M models across 30 fresh layouts.',fontsize=10.5)
for j,(ax,t,m,scale,title) in enumerate(zip(axes,['bungee','magnet'],['fde','both'],[-100,100],
                ['Bungee   /   Endpoint error reduction (cm)','Magnetism   /   Planning gain (pp)'])):
    ax.set_title(title,loc='left',fontsize=11,weight='bold',pad=10)
    ax.axvline(0,color=ink,lw=1.2,alpha=.8)
    ax.set_yticks(range(len(ordered)),[names[k] for k in ordered] if j==0 else ['']*len(ordered))
    ax.set_ylim(len(ordered)-.38,-.66)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',alpha=.2)
    ax.tick_params(axis='both',length=0,pad=8)
    for i,k in enumerate(ordered):
        if i%2==0:
            ax.axhspan(i-.5,i+.5,color='#f0f5f8',zorder=-5)
        for z,source in enumerate([first,second]):
            estimates=source[t]['hybrid']['changes']
            if k not in estimates:
                continue
            x,low,high=[v*scale for v in estimates[k][m]]
            y=i+(.135 if z else -.095)
            c=orange if z else blue
            ax.plot([low,high],[y,y],lw=1.4,alpha=.68,color=c,solid_capstyle='round')
            ax.plot(x,y,'D' if z else 'o',ms=5,color=c,markeredgewidth=.5,markeredgecolor='white')
fig.legend(handles=[Line2D([0],[0],marker=marker,ls='',color=color,label=label)
                    for marker,color,label in [('o',blue,'First seed'),('D',orange,'Second seed (selected swaps)')]],
           frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(.023,.074),columnspacing=1,handletextpad=.2)
fig.text(.51,.1,'Positive values favor the replacement.',fontsize=10,weight='bold')
fig.text(.035,.045,'Lines show pointwise 95% paired layout intervals. Magnetism has 27 strict targets. Bungee has none.',fontsize=9.5)
fig.savefig(DOC/'swaps.png',facecolor='white')
