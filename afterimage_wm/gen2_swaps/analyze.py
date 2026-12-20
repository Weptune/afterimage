"""Paired screen and prespecified repeat rule for the training-law substitutions."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/evidence/afterimage-gen2-swaps'
RUN=ROOT/'runs/gen2-swaps-v1'
PLAN=json.loads((DOC/'plan.json').read_bytes())
CONTROL=PLAN['control']
TARGETS=['bungee','magnet']
FIELDS=['fde','stableFde','deltaError','direction','both','nearest','chosen','replay','ade']
WIDTHS=PLAN['widths']


def save(file,data):
    (DOC/file).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def read(file):
    return json.loads(file.read_bytes())


def table(items):
    return np.array([[r[k] if r[k] is not None else np.nan for k in FIELDS] for r in items])


def stats(v):
    return {k:float(col[np.isfinite(col)].mean()) if np.isfinite(col).any() else None
            for k,col in zip(FIELDS,v.T)}


def paired(diff,draws):
    result={}
    for k,col in zip(FIELDS,diff.T):
        valid=np.isfinite(col)
        if not valid.any():
            continue
        boot=col[draws]
        n=np.isfinite(boot).sum(1)
        vals=np.nansum(boot,axis=1)[n>0]/n[n>0]
        result[k]=[float(col[valid].mean()),*np.quantile(vals,[.025,.975]).tolist()]
    return result


def panel(rows,ref,indices,laws,kind,intervals):
    control=table(ref)[indices]
    draws=np.random.default_rng(4471).integers(len(indices),size=(5000,len(indices)))
    z={}
    for law in laws:
        runs=[r for r in rows if r['law']==law]
        assert sorted(r['width'] for r in runs)==WIDTHS
        x=np.stack([table(r[kind])[indices] for r in runs])
        assert (np.isnan(x)==np.isnan(control)).all()
        z[law]=x.mean(0)
    out={'analytic':stats(control),'layouts':len(indices),
         'goals':int(np.isfinite(control[:,4]).sum()),'ranking':int(np.isfinite(control[:,5]).sum()),
         'scores':{law:stats(v) for law,v in z.items()}}
    if intervals:
        out['changes']={law:paired(v-z[CONTROL],draws) for law,v in z.items()}
        # Common bootstrap draw for every comparison, max absolute deviation
        # across all substitutions, separately for each target and outcome.
        out['simultaneousHalfWidth']={}
        for j in [0,4,5]:
            valid=np.isfinite(control[:,j])
            if not valid.any():
                continue
            count=valid[draws].sum(axis=1)
            maximum=np.zeros((count>0).sum())
            for v in z.values():
                diff=v[:,j]-z[CONTROL][:,j]
                estimate=np.nansum(diff[draws],axis=1)[count>0]/count[count>0]
                maximum=np.maximum(maximum,np.abs(estimate-diff[valid].mean()))
            out['simultaneousHalfWidth'][FIELDS[j]]=float(np.quantile(maximum,.95))
    return out


def summarize(seed,laws):
    data=read(RUN/f'scores{seed}.json')
    rows,ref=data['rows'],data['analytic']
    assert len(rows)==len(laws)*2 and data['seed']==seed
    assert len(ref)==80 and all(r['seed']==seed for r in rows)
    summary={}
    flat=[]
    for block in ['fresh','novel','familiar','original']:
        summary[block]={}
        for target in TARGETS:
            ids=[i for i,r in enumerate(ref) if r['primary']==target and
                ((r['index']<10)==(block=='original')) and
                (block not in ('novel','familiar') or (r['cell']=='both')==(block=='novel'))]
            assert len(ids)==dict(fresh=30,novel=15,familiar=15,original=10)[block]
            summary[block][target]={}
            for kind in ['hybrid','residual']:
                summary[block][target][kind]=panel(rows,ref,ids,laws,kind,block=='fresh')
                for r in rows:
                    values=table(r[kind])[ids]
                    flat.append(dict(seed=seed,block=block,target=target,kind=kind,mechanism=r['law'],width=r['width'],
                        goals=int(np.isfinite(values[:,4]).sum()),solved=int(np.nansum(values[:,4])),
                        rankPairs=int(np.isfinite(values[:,5]).sum()),rankCorrect=int(np.nansum(values[:,5])),
                        **stats(values)))
    with (DOC/f'runs{seed}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    save(f'results{seed}.json',summary)
    b,g=[summary['fresh'][t]['hybrid'] for t in TARGETS]
    for law in ['analytic',*laws]:
        x,y=[k['analytic'] if law=='analytic' else k['scores'][law] for k in (b,g)]
        print(seed,law,*[round(n,4) for n in [x['fde'],x['nearest'],y['fde'],y['both']*g['goals']]])
    return summary


def select(summary):
    b,g=[summary['fresh'][t]['hybrid']['scores'] for t in TARGETS]
    options=PLAN['candidates']
    picks=dict(bungee=min(options,key=lambda k:b[k]['fde']),magnet=min(options,key=lambda k:g[k]['fde']),
               strict=min(options,key=lambda k:(-g[k]['both'],g[k]['fde'])))
    laws=list(dict.fromkeys([CONTROL,'tether','softWall',*picks.values()]))
    out={'laws':laws,'picks':picks}
    if (DOC/'repeat.json').exists():
        assert read(DOC/'repeat.json')==out
    else:
        save('repeat.json',out)
    print('Second seed',out)
    return laws


if __name__=='__main__':
    summary=summarize(PLAN['seed'],[CONTROL,*PLAN['candidates']])
    selected=select(summary)
    if '--repeat' in sys.argv:
        summarize(PLAN['replicate'],selected)
