"""One persistent loopback worker. The browser owns the complete simulation."""
import json
import sys
from time import perf_counter
import torch
from ..gen2.model import WorldModelV2
from ..gen2.scene import Graph, impulses
from .checkpoint import PATH, REPORT, ROOT, digest


def load():
    path = PATH if PATH.is_file() else ROOT / 'artifacts/gen2-live/v2-5m.pt'
    if not path.is_file():
        raise ValueError('Missing V2 weights. Restore artifacts/gen2-live/v2-5m.pt from Git.')
    state=torch.load(path,map_location='cpu',weights_only=True)
    if digest(state)!=REPORT['weights']:
        raise ValueError('V2 checkpoint verification failed.')
    net=WorldModelV2(width=384)
    net.load_state_dict(state)
    return net.eval().requires_grad_(False).cuda()


def array(x,shape):
    a=torch.tensor(x,dtype=torch.float32)
    if tuple(a.shape)!=shape or not a.isfinite().all() or a.abs().max()>1e8:
        raise ValueError('Invalid scene or trajectory data.')
    return a


def graph(scene):
    n=len(scene['nodes'])
    m=len(scene['surface'])
    if not (1<=n<=160 and 1<=m<=512):
        raise ValueError('V2 needs 1–160 nodes and 1–512 surface samples.')
    nodes=array(scene['nodes'],(n,28))
    moving=torch.where(nodes[:,5]==1)[0]
    if not len(moving) or (nodes[moving,4]!=0).any():
        raise ValueError('V2 requires moving rigid bodies.')
    edges=torch.zeros(n,n,16)
    for a,b,features in scene['edges']:
        if not (0<=a<n and 0<=b<n):
            raise ValueError('Invalid joint or controller.')
        edges[a,b]=array(features,(16,))
    surface=array(scene['surface'],(m,9))
    props=nodes[moving,24:27].clone()
    props[:,0]=props[:,0].exp()
    if not props.isfinite().all() or (props[:,0]<=0).any():
        raise ValueError('Invalid mass.')
    return Graph(*(v.cuda() for v in (nodes,edges,surface,moving,props,nodes[moving,6:9],
        nodes[moving,18:21],nodes[moving,21:24],array(scene['gravity'],()))))


@torch.inference_mode()
def predict(net,q):
    t=perf_counter()
    torch.cuda.reset_peak_memory_stats()
    s=graph(q['scene'])
    shape=(18,len(s.moving),3)
    obs=array(q['observed'],shape).cuda()
    ref=array(q['nominal'],shape).cuda()
    cmd=impulses([q['plan']],s)[0]
    program=net.condition(s,net.prepare(s),obs,ref,cmd,prior=True).export()
    return dict(program=program,ms=round((perf_counter()-t)*1000,1),
                peakMiB=round(torch.cuda.max_memory_allocated()/2**20,1))


def main():
    torch.set_num_threads(2)
    net=None
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if net is None:
                net=load()
            result={} if request.get('op')=='status' else predict(net,request)
            result.update(device=torch.cuda.get_device_name(),weights=REPORT['weights'],parameters=REPORT['parameters'])
            output=json.dumps(result,allow_nan=False,separators=(',',':'))
        except Exception as exc:
            output=json.dumps({'error':str(exc)[:220]})
        print(output,flush=True)


if __name__=='__main__':
    main()
