"""Post-hoc leave-one-law-out sensitivity. No additional training or selection."""
import json
import numpy as np
from .summarize import DOC,RUN,W,reduce_cases,means,contrast


def main():
    data=json.loads((RUN/'scores.json').read_bytes())
    out={}
    for panel in ['both','all']:
        rows=data['analytic']
        cases=np.array([i for i,r in enumerate(rows) if panel=='all' or r['cell']==panel])
        laws=np.array([rows[i]['law'] for i in cases])
        labels=np.array([rows[i]['source'] for i in cases])
        for system in ['hybrid','residual']:
            results=out.setdefault(panel,{})[system]={}
            by_bank={b:np.mean([reduce_cases(r[system])[cases] for r in data['results']
                                if (r['d'],r['p'])==b],axis=0)
                     for b in [(6,p) for p in range(4)]+[(24,0)]}
            full=by_bank[24,0]
            six=np.mean([by_bank[6,p] for p in range(4)],axis=0)
            analytic=reduce_cases(rows)[cases]
            results['banks']={f'd{d}p{p}':{'all':means(x),'bungee':means(x[laws=='bungee'])}
                              for (d,p),x in by_bank.items()}
            for law in sorted(set(laws)):
                keep=laws!=law
                units=np.stack([np.flatnonzero((labels==l)&keep) for l in np.unique(labels)])
                idx=np.random.default_rng(39187).integers(len(units),size=(5000,len(units)))
                draws=units[idx].reshape(len(idx),-1)
                def interval(x):
                    diff=x.copy()
                    diff[~keep]=np.nan
                    return contrast(diff,draws)
                results['without_'+law]=dict(laws=interval(full-six),vsAnalytic=interval(.5*(six+full)-analytic))
            results['bungeeShare']=float(np.nansum((six-full)[laws=='bungee',1])/np.nansum((six-full)[:,1]))
            results['widthsWithoutBungee']={}
            for width in W:
                avg=np.mean([np.mean([reduce_cases(r[system])[cases] for r in data['results']
                                      if r['width']==width and r['d']==d],axis=0) for d in (6,24)],axis=0)
                results['widthsWithoutBungee'][width]=means(avg[laws!='bungee'])
            print(panel,system,'bungee share',round(results['bungeeShare'],4))
            for k,v in results['banks'].items():
                print(k,*[round(v[s]['fde'],4) for s in ['all','bungee']])
            for k in ['without_bungee','without_magnet']:
                q=results[k]['laws']
                print(k,*(m+str(np.round(q[m],4)) for m in ['both','fde','stableFde','direction','deltaError']))
            print('hybrid or residual vs analytic without bungee',results['without_bungee']['vsAnalytic']['fde'])
    (DOC/'sensitivity.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
