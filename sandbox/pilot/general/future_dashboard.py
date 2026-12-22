"""Bundle measured top-down trajectories and per-file comparisons for offline viewing."""
import json
import sys
import numpy as np
from protocol import EVIDENCE,HERE
from external_run import load_panel,public
from future_menus import OUT
from gpu_planner import priority


def build():
    results=json.loads((EVIDENCE/'batched-futures.json').read_bytes())
    panel=[e for e in load_panel() if e['engine']=='rapier']
    data=[]
    for i,(e,record) in enumerate(zip(panel,results['files'],strict=True)):
        name=e['id']
        j=i%8
        k=str(j)
        packet=public(e)[j]['packet']
        assert name==record['id'] and packet['goals'][0]['kind']=='reach'
        with np.load(OUT/(name+'-reference.npz')) as ref,np.load(OUT/(name+'-screen.npz')) as gpu:
            def traces(source):
                points=source[k+'frames'][:,:,0,:].astype(float)
                return (points-points[0,0])[:,:,[0,2]].round(4).tolist()
            order=priority(gpu[k+'cost']).tolist()
            costs=ref[k+'cost'][0]
            winners={str(b):int(min(order[:b],key=lambda n:(costs[n],n))) for b in (24,48,96,256)}
            data.append(dict(name=name,episode=j+1,seconds=packet['seconds'],triangles=e['triangles'],
                             target=[packet['goals'][0]['b'][v] for v in (0,2)],gpu=traces(gpu),
                             native=traces(ref),order=order,costs=costs.round(5).tolist(),winners=winners,
                             matched=record['matched'],hidden=record['hidden'],
                             times={key:float(np.mean([r['timing'][key] for r in record['episodes']]))
                                    for key in ['ms','ms48','ms96','native']}))
    content=dict(files=data,comparisons=results['comparisons'],time=results['timing'])
    template=(HERE/'future.html').read_text(encoding='utf8')
    theme=(HERE/'view.html').read_text(encoding='utf8').split('<style>')[1].split('</style>')[0]
    html=template.replace('/*THEME*/',theme).replace('/*DATA*/{}',json.dumps(
        content,separators=(',',':'),allow_nan=False).replace('<',r'\u003c'))
    dest=EVIDENCE/'batched-futures.html'
    if '--check' in sys.argv:
        assert html==dest.read_text(encoding='utf8')
    else:dest.write_text(html,encoding='utf8',newline='\n')


if __name__=='__main__':build()
