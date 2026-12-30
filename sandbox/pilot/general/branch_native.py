"""Spot-check launch trajectories against the production Rapier snapshot adapter."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from afterimage_wm.candidate_futures import CandidateFutures
from .branch_benchmark import ROOT, fixture, same


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = []
    for name,n,stress,control in [('stadium',100,False,None),('sponza_closed',250,False,None),
                                 ('samurai_monastry',500,False,None),('stadium',500,True,None),
                                 ('stadium',100,False,'alone'),('stadium',100,False,'air')]:
        world,bodies,plans,digest = fixture(args.root,name,n,8,stress)
        if control:
            bodies = bodies[:1]
            if control=='air':
                bodies[0]['pos'] = [0.,10.,0.]
            world['bodies'] = [*bodies,world['bodies'][-1]]
        native = subprocess.run(['node',str(Path(__file__).with_suffix('.mjs'))],
                                input=json.dumps(dict(world=world,plans=plans)), text=True,
                                stdout=subprocess.PIPE, check=True)
        paths = np.array(json.loads(native.stdout))
        solver = CandidateFutures(world)
        dense = solver.simulate(bodies, plans, 1, mode='dense')
        shared = solver.simulate(bodies, plans, 1, mode='shared')
        same(dense, shared)
        if control:
            same(dense, solver.simulate(bodies, plans, 1, mode='warp'))
        assert paths.shape == (8,13,3)
        delta = paths - np.array([row['frames'][:,0] for row in shared])
        d = np.linalg.norm(delta,axis=-1)
        assert d[:,0].max()<1e-5 and np.isfinite(d).all()
        row = dict(scene=name,sha256=digest,n=len(bodies),stress=stress,control=control,
                   median_by_frame_m=np.median(d,axis=0).tolist(),endpoint_m=d[:,-1].tolist(),
                   max_path_m=d.max(1).tolist(),within_3cm=int((d.max(1)<=.03).sum()))
        report.append(row)
        print(name,len(bodies),control,'median endpoint, max path (m)',np.median(d[:,-1]),
              np.median(d.max(1)),row['within_3cm'],flush=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
