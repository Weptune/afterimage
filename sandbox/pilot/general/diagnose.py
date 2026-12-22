"""Frozen, parameter-free sensitivity checks on native imported scenes."""
import json
import sys
from collections import Counter
import numpy as np
from protocol import OUT, EVIDENCE, digest, jobs
from build import verify, lines, package, get, encode
from afterimage_wm.gen2.physical import launch_scores

def main():
    verify('imports')
    counter=Counter()
    panels=[]
    for j in jobs('imports'):
        public=lines(OUT/'public'/'imports'/(digest(j['source']+'/scene')+'.gz'))
        nominal=next(public)
        with get(j) as f:
            meta=json.loads(next(f))
            group={}
            for line in f:
                row=json.loads(line)
                world,packet,answer=package(j,meta,row)
                assert next(public)['packet']==packet
                x=encode(nominal,packet)
                # Access only demonstrations and commands. Endpoint labels stay outside encode().
                assert np.allclose(x['relative'][:,:,0,1,:3],
                       x['states'][:,:,1,:3]-x['states'][:,:,0,:3])
                assert np.allclose(x['relative'][:,:,0,1,3:6],
                       x['states'][:,:,1,7:10]-x['states'][:,:,0,7:10])
                assert np.allclose(x['relative'][:,:,0,1,6],np.linalg.norm(x['relative'][:,:,0,1,:3],axis=-1))
                for d,probe in enumerate(packet['observations']):
                    for k in [0,1]:
                        expected=[t for t,a,b,on in probe['contacts'] if on and (a,b)==(k,2)]
                        measured=x['contacts'][d,:,k,3]
                        assert np.isclose(measured[measured>0][0] if measured.any() else 0,
                                          expected[0]/120 if expected else 0)
                s=launch_scores(x)
                rev=encode(nominal,dict(packet,candidates=packet['candidates'][::-1]))
                np.testing.assert_allclose(launch_scores(rev),s[::-1])
                blind=launch_scores(x,relative=False)
                plain=launch_scores(x,surface=False)
                group[row['start'],row['side']]=(x,s,answer[0],blind,plain)
                counter['surfaceAffectsScores']+=int(np.max(abs(plain-s))>1e-5)
            for start in [0,1]:
                a,sa,ya,ba,_=group[start,0]
                for side,kind in [(1,'motion'),(2,'surface')]:
                    b,sb,yb,bb,_=group[start,side]
                    for k in ['actions','probes','goals','mode','gravity','objects']:assert np.array_equal(a[k],b[k])
                    # The public representation must not expose the changed surface setting.
                    # The scorer receives the nominal scene for every variant in the package.
                    def changed(k):return a[k].shape!=b[k].shape or not np.allclose(a[k],b[k],atol=1e-5)
                    before,after=np.argsort(-sa),np.argsort(-sb)
                    changedScore=np.max(abs(sa-sb))>1e-5
                    flip=(ya<=.65)!=(yb<=.65)
                    flags=dict(score=changedScore,top1=before[0]!=after[0],
                         top5=set(before[:5])!=set(after[:5]),labels=flip.any(),
                         gap=np.max(abs(ya-yb))>.01,contactHistory=changed('contacts'),
                         relative=changed('relative'),withoutRelative=np.max(abs(ba-bb))>1e-5,
                         ranked=np.any(before!=after),states=changed('states'))
                    if side==1:
                        assert changed('relative')
                        assert np.linalg.norm(a['states'][0,0,1,7:10]-b['states'][0,0,1,7:10])>.01
                    else:
                        np.testing.assert_allclose(a['states'][:,0],b['states'][:,0],atol=1e-6)
                    flags={key:bool(v) for key,v in flags.items()}
                    for k,v in flags.items():counter[kind+'/'+k]+=int(v)
                    panels.append(dict(mesh=meta['name'],start=start,change=kind,**flags))
    assert len(panels)==92
    return dict(pairs=46,cases=138,counts=dict(counter),rows=panels)

if __name__=='__main__':
    report=main()
    print(report['counts'])
    path=EVIDENCE/'sensitivity.json'
    if '--check' in sys.argv:assert report==json.loads(path.read_bytes())
    else:path.write_text(json.dumps(report,indent=2)+'\n')
