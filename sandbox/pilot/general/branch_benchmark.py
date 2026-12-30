"""Development-only imported mesh benchmark. See docs/evidence/shared-branches."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from afterimage_wm.candidate_futures import CandidateFutures
from afterimage_wm.shared_futures import _run, _tile


ROOT = Path(__file__).resolve().parents[2] / 'test-output/general-v1/external-budget-v1'
HEIGHT = {'stadium': .16, 'sponza_closed': .48, 'samurai_monastry': .36}


def fixture(root, name, n, batch, stress=False):
    raw = (root / f'bullet3-{name}-mesh.json').read_bytes()
    world = json.loads(raw)['world']
    ground = next(b for b in world['bodies'] if not b['dynamic'])
    mesh = world['meshes'][ground['asset']]
    v = np.array(mesh['vertices']).reshape(-1,3)+ground['pos']
    tri = v[np.array(mesh['indices']).reshape(-1,3)]
    rng = np.random.default_rng(473)
    # Reject all starts whose bounding box could touch a triangle. The grid
    # itself guarantees separation even at the largest sampled diameter.
    r, pitch = (.052,.112) if stress else (.042,.164)
    y = HEIGHT[name]
    x,z = [np.arange(a+.16,b-.16,pitch) for a,b in zip(v.min(0)[::2],v.max(0)[::2])]
    clear = np.ones((len(x),len(z)), bool)
    lo, hi = tri.min(1)-r, tri.max(1)+r
    mask = (lo[:,1]<=y+.08) & (hi[:,1]>=y)
    for a,b in zip(lo[mask],hi[mask]):
        clear[x.searchsorted(a[0]):x.searchsorted(b[0],'right'),
              z.searchsorted(a[2]):z.searchsorted(b[2],'right')] = False
    a,b = np.nonzero(clear)
    points = np.stack([x[a], z[b]], axis=1)
    if len(points)<n:
        raise ValueError(f'Only {len(points)} clear grid points in {name}')
    order = (np.argsort(np.linalg.norm(points,axis=1)) if stress else rng.permutation(len(a)))[:n]
    points = points[order]
    first = np.argmin(np.linalg.norm(points,axis=1))
    points[[0,first]] = points[[first,0]]
    bodies = []
    for px,pz in points:
        vel = rng.uniform(-1.9,1.9,3)
        vel[1] *= .14
        bodies.append(dict(kind='Ball', dynamic=True, size=[2*r]*3, mass=rng.uniform(.6,1.5),
                           friction=rng.uniform(.1,.55), bounce=rng.uniform(.32,.78),
                           pos=[float(px),y+rng.uniform(0,.08),float(pz)],
                           vel=vel.tolist(), spin=rng.uniform(-5,5,3).tolist()))
    world['bodies'] = [*bodies,ground]
    plans = []
    for j in range(batch):
        angle = j*2.399963
        speed = rng.uniform(2,9)
        plan = [[0,speed*np.cos(angle),rng.uniform(-1,1.5),speed*np.sin(angle)]]
        if j%3==1:
            plan.append([45,1,0,-1])
        plans.append(plan)
    return world, bodies, plans, hashlib.sha256(raw).hexdigest()


def same(a,b):
    for x,y in zip(a,b, strict=True):
        np.testing.assert_array_equal(x['frames'], y['frames'])
        assert x['contacts']==y['contacts']


def elapsed(fn):
    torch.cuda.synchronize()
    start = perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return 1000*(perf_counter()-start), out


@torch.inference_mode()
def run(args,name,n,batch,stress):
    world, bodies, plans, digest = fixture(args.root, name, n, batch, stress)
    setup, solver = elapsed(lambda: CandidateFutures(world))
    seconds = 1
    prep, base = elapsed(lambda: solver.prepare_branches(bodies,seconds))
    rows,g,commands,ticks = solver._inputs(bodies,plans,seconds,None)
    # Non-uniform mass change, including a background body outside the launch.
    edit = [dict(b) for b in bodies]
    for i in [0,n//2]:
        edit[i]['mass'] *= 1.75
    program = dict(gravity=g, rules=[dict(b, bias=np.zeros(6), left=np.zeros((16,14)),
                                         right=np.zeros((6,16))) for b in edit])
    revised, *_ = solver._inputs(bodies,plans,seconds,program)
    def search(mode, ref=None, change=None):
        return solver.simulate(bodies,plans,seconds,change,mode=mode,reference=ref)

    methods = {'dense':lambda: search('dense'), 'shared_build':lambda: search('shared'),
               'shared_warm':lambda: search('shared',base),
               'edit_dense':lambda: search('dense',change=program),
               'edit_shared':lambda: search('shared',base,program)}
    if n<=8:
        methods['warp'] = lambda: search('warp')
    if args.bank:
        bank_ms, bank = elapsed(lambda: solver.prepare_branches(bodies,seconds,plans=plans))
        methods['edit_bank'] = lambda: search('shared',bank,program)
    dense = methods['dense']()
    changed = methods['edit_dense']()
    for key,fn in methods.items():
        same(changed if key.startswith('edit') else dense, fn())
    times = {k:[] for k in methods}
    rng = np.random.default_rng(2951)
    for _ in range(args.reps):
        for key in rng.permutation(list(methods)):
            ms, result = elapsed(methods[key])
            times[key].append(round(ms,3))
            del result

    # Stronger than checking endpoints or launch rankings. Compare every tick's
    # flight start, post-mesh state, resolved (p,v,w) and mesh-contact bit.
    checks = [('launch',rows,base),('edit',revised,base)]
    if args.bank:
        checks.append(('bank',revised,bank))
    details = {}
    for tag,params,ref in checks:
        work = fallback = mesh_ticks = 0
        tile = _tile(n,ticks,True)
        for offset in range(0,batch,tile):
            u = commands[offset:offset+tile]
            _,hits,actual,wake,switch = _run(solver,params,g,u,ticks,ref,offset=offset,record=True)
            _,expected_hits,expected,_,_ = _run(solver,params,g,u,ticks,record=True,exhaustive=True)
            if not torch.equal(actual,expected) or not torch.equal(hits,expected_hits):
                raise AssertionError((name,tag,offset,(actual-expected).abs().max().item()))
            if not torch.isfinite(actual).all():
                raise AssertionError('Nonfinite state')
            work += (ticks-wake).sum().item()
            fallback += (switch<ticks).sum().item()
            mesh_ticks += actual[:,:,:,21].sum().item()
            del expected,actual
        details[tag] = dict(active_fraction=work/(batch*n*ticks), fallback_branches=fallback,
                            mesh_contact_ticks=mesh_ticks, matched_body_ticks=batch*n*ticks)
    def events(r):
        return {(k,*h[:3]) for k,x in enumerate(r) for h in x['contacts']}
    old = base.hits[0].cpu().numpy()
    ref_events = {(k,int(old[i,j]),int(i),int(j)) for i,j in np.argwhere(old) for k in range(batch)}
    now = events(dense)
    summary = {k:np.percentile(v,[50,95]).round(3).tolist() for k,v in times.items()}
    record = dict(scene=name,sha256=digest,triangles=len(solver.tri),bodies=n,plans=batch,
                  stress=stress,setup_ms=setup,first_background_ms=prep,reference_bytes=base.nbytes,
                  timings_ms=times,median_p95=summary,checks=details,
                  first_hits=len(now),added_or_retimed=len(now-ref_events),
                  removed_or_retimed=len(ref_events-now),edit_changed_events=len(events(changed)^now),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/(1<<20),
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/(1<<20))
    if args.bank:
        record.update(bank_bytes=bank.nbytes,bank_ms=bank_ms)
    print(name,n,batch,stress,summary,details['launch'],flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--cases',nargs='+',default=['stadium:100:64','sponza_closed:250:256',
                                                   'samurai_monastry:500:256','stadium:500:64:dense'])
    parser.add_argument('--bank',action='store_true')
    parser.add_argument('--reps',type=int,default=9)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  free_start_mib=torch.cuda.mem_get_info()[0]//(1<<20), results=[])
    for case in args.cases:
        name,n,b,*extra = case.split(':')
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        report['results'].append(run(args,name,int(n),int(b),bool(extra)))
        args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
