"""Equal-weight factorial contrasts, preserving setting pairs and entire layouts."""
import json
import csv
from pathlib import Path
from itertools import product
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/evidence/afterimage-gen2-factorial'
RUN=ROOT/'runs/gen2-factorial-v1'
PLAN=json.loads((DOC/'plan.json').read_bytes())
W=PLAN['widths']
D=[6,24]
P=PLAN['passes']
METRICS=['both','fde','stableFde','deltaError','direction','nearest','ade','top1','adeDemo']


def reduce_cases(v):
    return np.array([[np.nan if row[k] is None else row[k] for k in METRICS] for row in v])


def means(x):
    valid=np.isfinite(x).sum(axis=0)
    return {k:float(np.nansum(col)/n) if n else None for k,col,n in zip(METRICS,x.T,valid)}


def summary(x):
    return dict(solves=float(np.nansum(x[:,0])),goals=int(np.isfinite(x[:,0]).sum()),**means(x))


def contrast(diff,draws):
    out={}
    for k,col in zip(METRICS,diff.T):
        valid=np.isfinite(col)
        if not valid.any():
            continue
        counts=valid[draws].sum(axis=1)
        vals=np.nansum(col[draws],axis=1)[counts>0]/counts[counts>0]
        lo,hi=np.quantile(vals,[.025,.975])
        out[k]=[float(col[valid].mean()),float(lo),float(hi)]
    return out


def analyze(rows,analytic,idx):
    labels=np.array([analytic[i]['source'] for i in idx])
    unique=np.unique(labels)
    units=np.stack([np.flatnonzero(labels==x) for x in unique])
    rng=np.random.default_rng(39187)
    draws=units[rng.integers(len(units),size=(5000,len(units)))].reshape(5000,-1)
    base=reduce_cases(analytic)[idx]
    out=dict(analytic=summary(base),layouts=len(unique),pairs=len(idx))
    for kind in ['hybrid','residual']:
        cells={}
        for w,d,r in product(W,D,P):
            subset=[x for x in rows if (x['width'],x['d'],x['passes'])==(w,d,r)]
            assert sorted(x['p'] for x in subset)==([0,1,2,3] if d==6 else [0])
            scores=np.stack([reduce_cases(x[kind])[idx] for x in subset])
            assert (np.isnan(scores)==np.isnan(base)).all()
            cells[w,d,r]=scores.mean(axis=0)
        def marginal(width=None,d=None,passes=None):
            return np.mean([x for (a,b,c),x in cells.items() if (width is None or a==width)
                            and (d is None or b==d) and (passes is None or c==passes)],axis=0)
        effects={'clips':marginal(passes=5)-marginal(passes=1),
                 'laws':marginal(d=24)-marginal(d=6),
                 'vsAnalytic':marginal()-base}
        for w in W:
            if w!=128:
                effects[f'w{w}-128']=marginal(width=w)-marginal(width=128)
        for d in D:
            effects[f'clips_d{d}']=marginal(d=d,passes=5)-marginal(d=d,passes=1)
        for r in P:
            effects[f'laws_r{r}']=marginal(d=24,passes=r)-marginal(d=6,passes=r)
        laws=np.array([analytic[i]['law'] for i in idx])
        out[kind]=dict(average=summary(marginal()),
            cells={f'w{w}d{d}r{r}':summary(x) for (w,d,r),x in cells.items()},
            widths={w:summary(marginal(width=w)) for w in W},
            clips={r*4800:summary(marginal(passes=r)) for r in P},
            diversity={d:summary(marginal(d=d)) for d in D},
            byLaw={law:{'analytic':summary(base[laws==law]),
                        'six':summary(marginal(d=6)[laws==law]),
                        'full':summary(marginal(d=24)[laws==law])} for law in np.unique(laws)},
            differences={k:contrast(v,draws) for k,v in effects.items()})
    return out


def main():
    data=json.loads((RUN/'scores.json').read_bytes())
    rows,analytic=data['results'],data['analytic']
    assert len(rows)==40 and len(analytic)==60
    out={}
    for panel in ['both','new-law','all']:
        idx=[i for i,x in enumerate(analytic) if panel=='all' or x['cell']==panel]
        out[panel]=a=analyze(rows,analytic,idx)
        print(panel,a['analytic']['solves'],a['analytic']['goals'])
        for kind in ['hybrid','residual']:
            print(kind)
            for k in ['clips','laws','w384-128','w768-128','w1792-128','vsAnalytic']:
                m=a[kind]['differences'][k]
                print(k,*[np.round(np.array(m[j])*s,2).tolist() for j,s in [('both',100),('fde',100)]])
    out['resources']={w:{'peakMiB':max(r['peakMiB'] for r in rows if r['width']==w),
                         'meanSeconds':np.mean([r['seconds'] for r in rows if r['width']==w]),
                         'parameters':next(r['parameters'] for r in rows if r['width']==w)} for w in W}
    (DOC/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    table=[]
    for r in rows:
        result={k:r[k] for k in ['name','width','parameters','passes','d','p','selected','seconds','peakMiB']}
        result.update(clips=r['passes']*4800,initial=sum(r['initial']),valid=sum(r['valid']))
        for panel in ('both','new-law','all'):
            for kind in ('residual','hybrid'):
                x=reduce_cases([a for a in r[kind] if panel=='all' or a['cell']==panel])
                result.update({f'{panel}_{kind}_{k}':v for k,v in summary(x).items()})
        table.append(result)
    with (DOC/'runs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__=='__main__':
    main()
