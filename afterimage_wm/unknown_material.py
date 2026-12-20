"""Forward-only material identification from a clip. No reference outcomes here."""
from itertools import product
import json
from time import perf_counter

import numpy as np
import torch

from .benchmark_chains import load_model, public_scene, verify, WEIGHT, read
from .freeze_delivery import DOC, PANEL, sha
from .mesh_rollout import rasterize
from .triangle_contact import ContactSession

DATA = PANEL.parent/"unknown-material-v1"
OUT = DOC.parent/"afterimage-unknown-material"
GRID = list(product([i/10 for i in range(11)],repeat=2))
PRIOR = (.5,.5)
TRACKS = ("sphere","surface")
METHODS = ("physics","frozen")


def mesh_for(scene):
    name=scene["name"]
    if scene["custom"]:
        v=torch.from_numpy(np.fromfile(DATA/(name+".vertices"),"<f4").reshape(-1,3))
        i=torch.from_numpy(np.fromfile(DATA/(name+".indices"),"<i4").reshape(-1,3))
        mesh=(v,i,[0,0,0],.3,.28)
    else:
        mesh=public_scene(name)[1]
    v,i,offset,*_=mesh
    digest=sha(v.numpy().tobytes()+i.numpy().tobytes()+json.dumps(offset,separators=(",",":")).encode())
    assert digest==scene["geometry"],name
    assert tuple(mesh[-2:])==(.3,.28)
    return mesh


def sphere_table(points,device):
    # Known sphere dimensions, unit mass and zero initial velocities.
    x=torch.zeros((len(points),28),device=device)
    x[:,:3]=x.new_tensor(points)
    x[:,9]=1
    x[:,13:16]=.34
    x[:,16:18]=1
    x[:,18:20]=x.new_tensor([.18,.28])
    x[:,20:23]=.4*.17**2
    x[:,23]=1
    return x


def actions(plans,device):
    assert all(len(p)==1 and p[0]["tick"]==0 for p in plans)
    return torch.tensor([p[0]["impulse"] for p in plans],device=device,dtype=torch.float32)


class MaterialProbe:
    """Serial hypotheses. Use the production contact step, with fixed graph buffers."""
    def __init__(self,model,mesh,learned,batch=18):
        self.learned=learned
        self.session=ContactSession(model,mesh,learned=learned,batch=batch)
        self.device=self.session.device
        self.batch=batch
        self.install(mesh,initial=True)

    def install(self,mesh,initial=False):
        if not initial:
            self.session.replace_scene(mesh)
        if self.learned:
            v,i,*_=mesh
            _,_,_,keys,self.attributes,*_=rasterize(v.cuda(),i.cuda(),.125)
            self.codes=self.session.lookup.surface.features[1:len(keys)+1]
            # Geometry is invariant across hypotheses. Confirm the cached
            # material re-encoding reproduces the original lookup exactly.
            expected=self.codes.clone()
            self.surface(mesh[-2:])
            assert torch.equal(self.codes,expected)

    def surface(self,pair):
        material=self.session.contact.material
        material.copy_(material.new_tensor(pair))
        if self.learned:
            inp=torch.cat([self.attributes,material.expand(len(self.attributes),2)],-1)
            with torch.autocast("cuda",dtype=torch.float16):
                self.codes.copy_(self.session.model.encoder(inp))

    def prepare(self,points,plans):
        self.x=sphere_table(points,self.device)
        self.g=self.x.new_tensor([0.,-9.81,0.])
        self.inputs=actions(plans,self.device)
        assert 0<len(self.inputs)<=self.batch
        self.session.prepare((self.x,self.g,0))
        self.buffers=self.session.steps[len(points),0]

    def run(self,track,pair,clip):
        # No state or contact information carries between counterfactuals.
        sx,sg,state,action,graph,output=self.buffers
        sx.copy_(self.x)
        sg.copy_(self.g)
        if track=="sphere":
            sx[:,18:20]=sx.new_tensor(pair)
        elif track=="surface":
            self.surface(pair)
        else:
            raise ValueError("Unknown material track")
        state.copy_(sx[:,:13])
        action.zero_()
        action[:len(self.inputs),0,0]=self.inputs
        positions=[]
        for t in range(6 if clip else 8):
            graph.replay()
            state.copy_(output)
            if t==0:
                action.zero_()
            if clip:
                positions.append(state[0,:,:3].clone())
        return torch.stack(positions) if clip else state[:len(self.inputs),1,:3].clone()

    def library(self,track,points,plan):
        self.surface((.3,.28))
        self.prepare(points,[plan])
        return torch.stack([self.run(track,pair,True) for pair in GRID])


def identify(library,clip):
    """One independent estimate. Never use sibling examples or the query goal."""
    obs=library.new_tensor(clip)
    if obs.shape!=library.shape[1:] or not obs.isfinite().all():
        raise ValueError("Expected six position frames for three spheres")
    mse=(library-obs).square().sum(-1).mean((1,2))
    best=int(mse.argmin())
    return dict(estimate=GRID[best],demo_rmse=float(mse[best].sqrt()),
                prior_demo_rmse=float(mse[GRID.index(PRIOR)].sqrt()))


def forecast(probe,scene,track):
    torch.cuda.synchronize()
    start=perf_counter()
    bank=probe.library(track,scene["demo"],scene["demoAction"])
    assert bank.isfinite().all()
    torch.cuda.synchronize()
    library_ms=(perf_counter()-start)*1000
    results=[identify(bank,clip) for clip in scene["clips"][track]]
    # The menu and final goal are withheld from the identification stage.
    probe.prepare(scene["query"],scene["menu"])
    prior=probe.run(track,PRIOR,False).cpu().tolist()
    for row in results:
        row["endpoints"]=probe.run(track,row["estimate"],False).cpu().tolist()
    for row in [*results,dict(endpoints=prior)]:
        assert np.isfinite(row["endpoints"]).all()
    return dict(library_ms=library_ms,prior=prior,episodes=results)


@torch.inference_mode()
def main():
    lock=verify()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    path=DATA/"observations.json"
    inputs=read(path)
    assert inputs["version"]==1 and inputs["rates"]==[120,240,480]
    model=load_model()
    probes={}
    rows=[]
    for scene in inputs["scenes"]:
        mesh=mesh_for(scene)
        record=dict(name=scene["name"])
        for method in METHODS:
            if method not in probes:
                probes[method]=MaterialProbe(model,mesh,method=="frozen")
            else:
                probes[method].install(mesh)
            record[method]={track:forecast(probes[method],scene,track) for track in TRACKS}
            print(scene["name"],method,[round(record[method][t]["library_ms"]) for t in TRACKS],flush=True)
        rows.append(record)
        (DATA/(scene["name"]+".predictions.json")).write_text(json.dumps(record,allow_nan=False))
    assert lock==verify()
    result=dict(checkpoint=lock["files"][WEIGHT],device=torch.cuda.get_device_name(),
                inputHash=sha(path.read_bytes()),grid=GRID,prior=PRIOR,rows=rows)
    (OUT/"predictions.json").write_text(json.dumps(result,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
