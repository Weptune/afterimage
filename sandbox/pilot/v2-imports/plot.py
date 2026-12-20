"""Visualise primary comparisons from the paired per-world bootstrap."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DOC = Path(__file__).resolve().parents[3]/'docs/evidence/afterimage-v2-imports'
with (DOC/'summary.csv').open() as f:
    data = list(csv.DictReader(f))[:13]
labels = ['Known scene','Crosswind','Drag','Mass','Gravity','Friction','Bounce',
          'Vortex','Buoyancy','Magnet','Speed limiter','Bungee','Speed lift']
fig, axes = plt.subplots(1,2,figsize=(12.5,7.2),sharey=True)
fig.subplots_adjust(left=.15,right=.97,top=.79,bottom=.16,wspace=.10)
fig.text(.035,.931,'When does a demonstration improve the forecast?',fontsize=20,weight='bold',color='#182535')
fig.text(.035,.882,'Change in mean position error versus unmodified physics   /   25 imported worlds   /   300 new actions per row',fontsize=11,color='#405670')
for ax, key, title in zip(axes,['physics_minus_v2','physics_minus_select'],['Frozen V2 with a demonstration','Choose by demonstration replay error']):
    ax.set_title(title,fontsize=13,pad=12,weight='bold',color='#203750')
    ax.axvline(0,lw=1,color='#758394')
    for y,d in enumerate(data):
        x,lo,hi = [float(d[key+k])*100 for k in ['','_lo','_hi']]
        color='#00806d' if lo>0 else '#c43d24' if hi<0 else '#758394'
        ax.plot([lo,hi],[y,y],lw=2,color=color)
        ax.plot(x,y,'o',ms=7,color=color)
    ax.set_ylim(12.6,-.65)
    ax.set_xlim(-85,85)
    ax.set_xticks([-75,-50,-25,0,25,50,75])
    ax.set_yticks(np.arange(13),labels)
    ax.grid(axis='x',lw=.5,color='#d7dce1')
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0,pad=6,colors='#304258')
    ax.spines[:].set_visible(False)
    for y in [.5,6.5]:
        ax.axhline(y,color='#d4dae1',lw=1)
    ax.set_xlabel('← Worse                 Error saved (cm)                 Better →',labelpad=9)
fig.text(.035,.036,'Bars show 95% paired bootstrap intervals across worlds. Grey intervals include zero. The six bottom rows use laws absent from training.',fontsize=9.5,color='#405670')
fig.savefig(DOC/'effects.png',dpi=160)
