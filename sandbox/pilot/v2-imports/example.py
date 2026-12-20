"""Recheck a counterexample to unique inference from a demonstration."""
from analyze import CACHE, DOC, version, positions, errors
import gzip
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

data=json.loads(gzip.decompress((CACHE/('apartment-'+version[:12]+'.json.gz')).read_bytes()))
s=data['rows'][0]
start=np.array(data['entry']['starts'][0][0]['pos'])+np.array([0,.48,0])
a,b=[s['results'][k] for k in ('normal','bungee')]
assert s['variant']=='solo' and s['body']==0 and a['program']==b['program']
for key in ('truth','fine'):
    x,y=positions(a,key),positions(b,key)
    assert np.array_equal(x[0],y[0])
    print(key,errors(x,y)[1,-1,0])
for d in [a,b]:
    assert errors(positions(d,'truth'),positions(d,'fine'))[1,-1,0]<.04
fig,axes=plt.subplots(1,2,figsize=(10.4,4),sharey=True)
fig.subplots_adjust(left=.09,right=.96,top=.73,bottom=.19,wspace=.13)
fig.text(.035,.899,'Same demonstration, different futures',fontsize=18,weight='bold',color='#192940')
fig.text(.035,.815,'Imported apartment  /  One moving body  /  Horizontal distance of the pushed ball from its start',fontsize=10.5,color='#435871')
for ax,i,title in zip(axes,[0,1],['Observed push','Different push from reset']):
    ax.axhline(1.35,color='#7c8592',lw=1,ls=':')
    for d,color,label,style in [(a,'#2259a7','Free ball','-'),(b,'#d75a16','Hidden tether','--')]:
        p=positions(d,'truth')[i,:,0]-start
        ax.plot(np.arange(19)/12,np.r_[0,np.linalg.norm(p[:,[0,2]],axis=1)],style,color=color,lw=2.8,label=label)
    ax.set_xlim(0,1.54)
    ax.set_ylim(0,3)
    ax.set_xticks([0,.5,1,1.5])
    ax.set_xlabel('Seconds')
    ax.set_title(title,loc='left',fontsize=11,weight='bold',color='#192940')
    ax.grid(axis='x',color='#e5ebef')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=4,colors='#40536a')
axes[0].text(.035,1.47,'Tether engages at 1.35 m',color='#576575',fontsize=9)
axes[0].set_ylabel('Metres')
axes[0].legend(frameon=False,loc='upper left',fontsize=9)
axes[1].text(.015,2.49,'91 cm apart at 1.5 s',fontsize=11,weight='bold',color='#192940')
fig.savefig(DOC/'same-demo.png',dpi=140)

