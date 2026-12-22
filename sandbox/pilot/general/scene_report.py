"""Recheck paired archives and produce the per-file evidence for scene caching."""
import json
from pathlib import Path
import sys
import numpy as np

from external_sources import ROOT, verify, EVIDENCE
from external_run import DEST, PANEL, public, load_panel
from protocol import HERE
from scene_benchmark import BASE, SAVED, identity, filehash, check_response

METHODS=('hybrid','adaptive','two')


def stats(a):
    a=np.asarray(a)
    return dict(mean=float(a.mean()),median=float(np.median(a)),p90=float(np.percentile(a,90)),
                maximum=float(a.max()))


def comparison(before, after):
    # Time ratios are ratios of means. Resample files to retain timings from paired resets.
    b,a=np.array(before),np.array(after)
    assert b.shape==a.shape and (a>0).all() and (b>0).all()
    ix=np.random.default_rng(75183).integers(0,len(a),(10000,len(a)))
    x=b.reshape(len(b),-1).mean(1)[ix].mean(1)
    y=a.reshape(len(a),-1).mean(1)[ix].mean(1)
    return dict(before=stats(b),after=stats(a),speedup=float(b.mean()/a.mean()),
                faster=int((a<b).sum()),filesFaster=int((a.reshape(len(a),-1).mean(1)<b.reshape(len(b),-1).mean(1)).sum()),
                speedup95=np.percentile(x/y,[2.5,97.5]).tolist())


def check_file(e,f,source):
    name=e['id']
    assert name==f['id']
    archive=DEST/'timings'/(name+'.json')
    path=SAVED/(name+'.json')
    old=json.loads(archive.read_bytes())
    new=json.loads(path.read_bytes())
    assert old['id']==new['id']==name and old['panel']==new['panel']==filehash(PANEL)
    assert old['device']==new['device']==f['device']
    assert new['baseline']==filehash(archive)==f['timingArchive']
    assert new['source']==source
    res=dict(id=name,device=new['device'],artifact=filehash(path),episodes=[])
    if 'registration' in new:
        reg=new['registration']
        assert len(reg['workers'])==3
        assert len(set(p['snapshotBytes'] for p in reg['workers']))==1
        res.update(triangles=e['triangles'],meshBytes=f['meshBytes'],registration=reg)
    for row,b,a,t in zip(public(e),old['predictions'],new['episodes'],f['timed'],strict=True):
        assert row['id']==b['id']==a['id']
        assert list(a['methods'])==list(b['methods'])==t['order']
        assert set(a['methods'])==set(METHODS)
        record=dict(id=row['id'],second=t['second'],seconds=row['packet']['seconds'],before=t['ms'],after={})
        for m in t['order']:
            x=a['methods'][m]
            ref=b['methods'][m]
            check_response(np.array(x['scores']),x['second'],ref)
            assert ref['ms']==t['ms'][m] and x['ms']>0
            record['after'][m]=x['ms']
            if e['engine']=='rapier':
                p=x['profile']
                assert len(p)==8+3*x['second'] and sum(z['plans'] for z in p)==10+12*(1+x['second'])
                assert all(z['bytes']>0 and z['reset']>=0 and z['run']>=0 for z in p)
                if m=='adaptive':
                    record['workerTotals']={k:sum(z[k] for z in p) for k in ('bytes','run','reset','parse','encode')}
        res['episodes'].append(record)
    assert len(res['episodes'])==8
    return res


def summarize(files,previous):
    stats_by_method={}
    def array(when,m):
        return np.array([[t[when][m] for t in f['episodes']] for f in files])
    for m in METHODS:
        b,a=array('before',m),array('after',m)
        assert np.isclose(b.mean(),previous['timing'][m]['mean'])
        s=comparison(b,a)
        s['top1']=previous['groups']['all']['arms'][m]['top1']
        if 'registration' in files[0]:
            setup=np.array([w['registration']['wall'] for w in files])
            s['firstWithSetup']=comparison(b[:,0],a[:,0]+setup)
            s['eightWithSetup']=comparison(b.mean(1),a.mean(1)+setup/8)
            s['oneWithSetupEstimate']=comparison(b,a+setup[:,None])
        stats_by_method[m]=s
    adaptive=array('after','adaptive')
    result=dict(files=files,methods=stats_by_method,
                adaptiveVsHybrid=comparison(array('after','hybrid'),adaptive),
                adaptiveVsTwo=comparison(array('after','two'),adaptive))
    if 'registration' in files[0]:
        ordered=adaptive[np.argsort([f['triangles'] for f in files])]
        result.update(smaller=stats(ordered[:8]),larger=stats(ordered[8:]),
                      setup=stats([w['registration']['wall'] for w in files]))
    return result


def generate():
    verify()
    base=json.loads(BASE.read_bytes())
    assert base['panel']==filehash(PANEL)
    out=dict(panel=base['panel'],freeze=base['freeze'],baseline=filehash(BASE),sources=identity())
    for key in ('rapier','mujoco'):
        source=identity() if key=='rapier' else filehash(HERE/'scene_control.py')
        entries=[e for e in load_panel() if e['engine']==key]
        prev=base['runs'][key]
        files=[check_file(e,f,source) for e,f in zip(entries,prev['files'],strict=True)]
        out[key]=summarize(files,prev)
    pairs=json.loads((ROOT/'scene-pairs.json').read_bytes())
    assert pairs['source']==identity()
    paired=pairs['samples']
    for i,(p,f) in enumerate(zip(paired,out['rapier']['files'],strict=True)):
        assert p['id']==f['id'] and p['index']==i%8
        assert p['order']==(['cached','original'] if (i+i//8)%2 else ['original','cached'])
        r=f['episodes'][p['index']]
        assert p['episode']==r['id'] and p['second']==r['second']
    out['paired']=dict(samples=paired,**comparison(*[[s['ms'][m] for s in paired] for m in ('original','cached')]))
    old,new=[json.loads((ROOT/('scene-'+s+'.json')).read_bytes()) for s in ('reference','parity')]
    out['isolated']=[]
    for a,b in zip(old,new,strict=True):
        assert a['id']==b['id'] and a['paths']==b['paths']
        assert len(a['trials'])==len(b['trials'])==3
        out['isolated'].append(dict(id=a['id'],triangles=a['triangles'],paths=a['paths'],
                                    originalBytes=a['bytes'],before=a['trials'],after=b['trials']))
    assert len(out['isolated'])==8
    return out


if __name__=='__main__':
    data=generate()
    dest=EVIDENCE/'scene-cache.json'
    if '--check' in sys.argv:
        assert json.loads(dest.read_bytes())==data
    else:
        dest.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    for name in ('rapier','mujoco'):
        for key,s in data[name]['methods'].items():
            print(name,key,round(s['before']['mean'],2),'->',round(s['after']['mean'],2),'ms')
    print('Verified all 504 requests, 66,528 scores, 16 adjacent pairs and 8 raw trajectory comparisons.')
