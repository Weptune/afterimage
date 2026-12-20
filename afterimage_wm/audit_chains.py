"""Forward-only paired interventions. Training and production code remain unchanged."""
from contextlib import contextmanager
import inspect
import json
from math import floor
import sys

import numpy as np
import torch

from .benchmark_chains import OUT as SOURCE, load_model, public_scene, read, read_public
from .chain_planner import ChainPlanner
from .freeze_delivery import DOC, PANEL, ROOT, verify, sha
from .mesh_inputs import schedules
from .multibody import MultiBodyRollout
from .scene_session import SceneLookup
from .trace_chain_screen import ScreenTrace

OUT = DOC.parent/"afterimage-chain-audit"
CACHE = PANEL.parent/"chains-v2/audit"
BASE, TEACHER, UNITY, UNITY_T, SHIFT, PASSIVE, POS, VEL, ANG, PV, PRE, POST = range(12)
RESTART = 12
CONTACT = MultiBodyRollout.pair_response.__code__
source,first = inspect.getsourcelines(MultiBodyRollout.pair_response)
WATCH = first+next(i for i,line in enumerate(source) if "kick = " in line)


@contextmanager
def trace_contacts(history):
    # Observe tensors already computed by the production decoder without
    # duplicating its collision algebra or changing its event order.
    old = sys.gettrace()
    def local(frame,event,arg):
        if event=="line" and frame.f_lineno==WATCH:
            env = frame.f_locals
            history.append(tuple(env[k] for k in ("time_left","jn","normal","confidence","impulse")))
        return local
    def watch(frame,event,arg):
        if frame.f_code is CONTACT:
            return local
    sys.settrace(watch)
    try:
        yield
    finally:
        sys.settrace(old)


def instrument(model):
    history,samples,parts = [],[],[]
    original = model.pair_response
    sample = model.sample
    def response(x,pos,vel,spin,logits,dt):
        # Set sigmoid(confidence) to one by setting only these two lanes' logits.
        # This preserves the learned residual and changes effective restitution.
        alt = logits.clone()
        alt[UNITY:UNITY_T+1].fill_(40.)
        with trace_contacts(history):
            out = original(x,pos,vel,spin,alt,dt)
        parts.append(out[1][:4])
        return out
    def probe(surface,points):
        value = sample(surface,points)
        samples.append(value[TEACHER])
        return value
    model.pair_response = response
    model.sample = probe
    return history,samples,parts


def plane(mesh,y,pitch=.125):
    # Keep grid phase aligned with the original: the unused vertex sets the
    # lower bound to a whole number of cells below the original mesh origin.
    v,_,offset,friction,bounce = mesh
    origin = v.amin(0)+torch.tensor(offset,dtype=torch.float32)
    lower = torch.tensor([-9.,y,-9.])
    anchor = origin+torch.minimum(torch.floor((lower-origin)/pitch),torch.zeros(3))*pitch
    points = torch.tensor([[-9.,y,-9.],[9.,y,-9.],[9.,y,9.],[-9.,y,9.]])
    return (torch.cat((points,anchor[None])),torch.tensor([[0,1,2],[0,2,3]]),[0.,0.,0.],friction,bounce)


def phase_shift(mesh):
    v,i,*props = mesh
    return (torch.cat((v,v.amin(0,keepdim=True)-.0625)),i,*props)


def group(key):
    return next((s for s in ("moving","geometry","elastic") if key.startswith(s+"-")),"standard")


def reference(record,x,key):
    return torch.cat((x[None,:,:13].cpu(),torch.tensor(record[key]["states"],dtype=torch.float32)))


def events(history,n):
    left,mag,normal,confidence,impulse = [torch.stack(z).cpu().numpy() for z in zip(*history)]
    assert len(history)==8*n
    rows = [[] for _ in range(4)]
    for it,k,i,j in np.argwhere(mag[:,:4]>0):
        if i>=j:
            continue
        t = (it//n+1)*18-float(left[it,k,0,0])*120
        rows[k].append(dict(i=int(i),j=int(j),tick=t,step=int(it//n),jn=float(mag[it,k,i,j]),
                            normal=normal[it,k,i,j].tolist(),impulse=impulse[it,k,i,j].tolist(),
                            confidence=float(confidence[it,k,i,j])))
    return rows


def run_world(model,lookup,mesh,public,truth,cmd,first_tick,last_tick):
    x,g,f = public
    n = len(x)
    v,i,*props = mesh
    encoded = model.encode(v.cuda(),i.cuda(),*props)
    lookup.install(encoded)
    history,samples,parts = instrument(model)
    init = x[:,:13].unsqueeze(0).expand(128,-1,-1).contiguous()
    state = init.clone()
    results = []
    first_step,last_step = (first_tick-1)//18,(last_tick-1)//18
    for step in range(8):
        expected = truth[step*18]
        state[TEACHER].copy_(expected)
        state[UNITY_T].copy_(expected)
        if step==first_step:
            state[POS,:,:3].copy_(expected[:,:3])
            state[VEL,:,3:6].copy_(expected[:,3:6])
            state[ANG,:,6:].copy_(expected[:,6:])
            state[PV,:,:6].copy_(expected[:,:6])
            state[PRE].copy_(expected)
        if step==last_step+1:
            state[POST].copy_(expected)
        state[RESTART+step].copy_(expected)
        path,_,_ = model._rollout(x,g,f,state[:,:,:3].contiguous(),state[:,:,3:6].contiguous(),
                    1,model.dt,cmd[:,step:step+1].contiguous(),lookup.surface,
                    angular_state=state[:,:,6:].contiguous())
        state = path[:,0].contiguous().clone()
        results.append(state[:RESTART+8].clone())
    del model.pair_response
    model.sample = lookup
    values = torch.stack(results,1)
    assert values.isfinite().all()
    return (values.cpu().numpy(),events(history,n),torch.stack(samples).cpu().numpy(),
            torch.stack(parts).cpu().numpy())


@torch.inference_mode()
def main():
    verify()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    model = load_model()
    menu = schedules()[:,:,0].contiguous().cuda()
    screen = ScreenTrace(menu.device)
    lookup = SceneLookup(menu.device,(160,96,160),.125)
    model.sample = lookup
    saved = read(SOURCE/"predictions.json")
    cases = {c["key"]:c for p in ("","elastic-","geometry-","moving-")
             for c in read(SOURCE/(p+"panel.json"))["panel"]}
    manifest = read(CACHE/"manifest.json")
    assert set(saved)==set(cases)=={r["key"] for r in manifest}
    observations = {}
    for index,item in enumerate(manifest):
        key = item["key"]
        file = CACHE/(key+".json")
        assert item["sha"]==sha(file.read_bytes())
        data,case,old = read(file),cases[key],saved[key]
        assert data["id"]==old["id"] and key==data["key"]
        mesh = public_scene(case["name"])[1]
        x,g,f = read_public(case["public"])
        truth = reference(data,x,"real").cuda()
        ticks = data["real"]["ticks"]
        controls = menu[[item["id"],item["shift"],0]].contiguous()
        cmd = menu.new_zeros((128,8,len(x),3))
        cmd[:,:,0] = controls[0]
        cmd[SHIFT,:,0],cmd[PASSIVE,:,0] = controls[1],controls[2]
        approx,collisions = screen.run(x,controls,mesh[-2])
        baseline = ChainPlanner(None,mesh,controls,"planar")._screen(x)
        np.testing.assert_array_equal(baseline.numpy(),approx[:,-1,:,:3])
        pred = {}
        with torch.autocast("cuda",dtype=torch.float16):
            for name,geometry in (("mesh",mesh),("flat",plane(mesh,data["floor"])),("phase",phase_shift(mesh))):
                pred[name] = run_world(model,lookup,geometry,(x.cuda(),g.cuda(),f),truth,cmd,ticks[0],ticks[-1])
        raw,contact,probes,kicks = pred["mesh"]
        np.testing.assert_array_equal(raw[BASE,:,:,:3],np.array(old["predicted"],dtype=np.float32))
        arrays = dict(rollout=raw,planar=approx,pairs=collisions[0],kicks=kicks,
                      flat=pred["flat"][0][:2],phase=pred["phase"][0][:2])
        for tag in ("flat","phase"):
            arrays[tag+"_sample_change"] = np.linalg.norm(probes-pred[tag][2],axis=-1)
        arrays["probe_norm"] = np.linalg.norm(probes,axis=-1)
        np.savez_compressed(CACHE/(key+".npz"),**arrays)
        observations[key]=dict(events=contact,trace_sha=item["sha"],id=data["id"],
                               group=group(key),world=case["name"],path=data["real"]["path"],ticks=ticks)
        if index%8==0:
            print(index+1,key,"production parity passed",flush=True)
    assert verify()
    (OUT/"events.json").write_text(json.dumps(observations,separators=(",",":"))+"\n")
    print(len(observations),"exact neural trajectories and planar endpoints checked")


if __name__=="__main__":
    main()

