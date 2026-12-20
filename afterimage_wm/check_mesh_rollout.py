"""Forward-only structural and numerical tests. No outcome labels."""
import json
import torch
from .mesh_inputs import scene, schedules
from .mesh_rollout import MeshRollout, pack_plans, closest, rasterize
from .rigid_probe import read_public


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Invalid input accepted")


def check(device="cpu"):
    model = MeshRollout().eval().requires_grad_(False).to(device)
    (x,g,f), (v,i,origin,mu,e) = scene("courtyard")
    x,g,v,i = (a.to(device) for a in (x,g,v,i))
    surf = model.encode(v,i,origin,mu,e)
    close = lambda a,b: torch.testing.assert_close(a,b,atol=5e-5,rtol=5e-5)
    rejects(lambda: read_public(dict(bodies=x.tolist(),gravity=g.tolist(),floor=0,goal=0)))
    rejects(lambda: pack_plans([[dict(tick=38,impulse=[1,2,3])]],2))
    rejects(lambda: pack_plans([[dict(tick=0,impulse=[1,2,3],solution=True)]],2))
    rejects(lambda: model.encode(v,i-999999,origin,mu,e))
    rejects(lambda: rasterize(v,i,.125,limit=1))
    rejects(lambda: model.encode(v,torch.zeros_like(i),origin,mu,e))

    # A long triangle must be visible far from its centroid. A hole between
    # two pieces of floor must remain empty. Flipping winding must be harmless.
    tri = x.new_tensor([[0,0,0],[3,0,0],[0,0,3]])
    q = x.new_tensor([[.25,1,.25],[2,0,2],[-1,2,-1]])
    point, _ = closest(tri.expand(3,-1,-1),q)
    close(point,x.new_tensor([[.25,0,.25],[1.5,0,1.5],[0,0,0]]))
    verts = torch.cat((tri,tri+x.new_tensor([4,0,0])))
    faces = torch.arange(6,device=device).reshape(2,3)
    field = model.encode(verts,faces,[0,0,0],mu,e)
    probes = x.new_tensor([[.25,0,.25],[3.5,0,.25],[4.25,0,.25],[10,0,0]])
    codes = model.sample(field,probes)
    assert codes[0].norm()>0 and codes[2].norm()>0 and not codes[[1,3]].any()
    flipped = model.encode(verts,faces.flip(1),[0,0,0],mu,e)
    close(codes,model.sample(flipped,probes))
    chunked = rasterize(verts,faces,.125,chunk=111)
    single = rasterize(verts,faces,.125)
    for index in (3,4):
        close(chunked[index],single[index])

    # Exactly the same prefix followed by opposite commands at 450 ms.
    u = x.new_zeros((3,8,2,3))
    u[:,0,0,0] = 2.5
    u[1,3,0,2],u[2,3,0,2] = 5,-5
    y,events,static = model(x,g,f,u,surf)
    assert y.shape==(3,8,2,13) and events.shape==(3,8,2,2,4) and static.shape==(3,8,2,4)
    for output in (y,events,static):
        assert output.isfinite().all() and not output.requires_grad
        close(output[:,:3],output[:1,:3].expand_as(output[:,:3]))
    assert (y[1,3,0,:3]-y[2,3,0,:3]).norm()>1
    assert (events[1,3]-events[2,3]).abs().max()>1e-5
    close(events,events.transpose(2,3))
    close(y[...,6:10].norm(dim=-1),torch.ones_like(y[...,0]))
    close(model(x,g,f,u[1:2],surf)[0],y[1:2])
    close(model(x.flip(0),g,f,u.flip(2),surf)[0],y.flip(2))
    delta=x.new_tensor([1.,0.,-2.])
    shifted=x.clone()
    shifted[:,:3]+=delta
    close(model(shifted,g,f,u,surf.translated(delta))[0][...,:3],y[...,:3]+delta)
    moved = x.clone()
    moved[1,3:6].neg_()
    assert not torch.allclose(events[:,0],model(moved,g,f,u,surf)[1][:,0])
    # Change only mesh position. Test dynamics and event heads, not cache identity.
    absent=surf.translated(x.new_tensor([0.,100.,0.]))
    other=model(x,g,f,u,absent)
    assert all((a[:,0]-b[:,0]).abs().max()>1e-6 for a,b in zip((y,events,static),other))
    close(other[0],model(x,g,f,u,None)[0])
    material=model.encode(v,i,origin,.9,e)
    assert (model(x,g,f,u,material)[0][:,0]-y[:,0]).abs().max()>1e-6
    pinned=x.clone()
    pinned[0,16:18]=0
    close(model(pinned,g,f,u,surf)[0][:,:,0],pinned[0,:13].expand(3,8,-1))

    # Disable the residual head to compare the exact impulse convention with
    # closed-form free flight. Check unequal mass, intermediate poses and no-op.
    for p in model.update.parameters():
        p.zero_()
    x=x.clone()
    x[0,17]=.4
    full=schedules().to(device)
    assert full.shape==(3553,8,2,3)
    t=torch.arange(1,9,device=device).float()*model.dt
    gaps=(t[:,None]-(t[None,:]-model.dt)).clamp_min(0)
    for cmd in full.split(256):
        z=model(x,g,f,cmd,surf)[0]
        dv=cmd*x[None,None,:,17:18]
        pos=x[:,:3]+x[:,3:6]*t[:,None,None]+g*(.5*t[:,None,None]**2)
        close(z[...,:3],pos+torch.einsum("ij,bjnc->binc",gaps,dv))
        close(z[...,3:6],x[:,3:6]+t[:,None,None]*g+dv.cumsum(1))
    return dict(device=device,ballistic_schedules=len(full),checks=[
        "input isolation", "invalid grid and geometry", "face edge vertex projections",
        "large face and gap", "two-sided winding", "chunk consistency", "causal prefix",
        "second impulse", "pair symmetry", "unit quaternion", "independent futures",
        "body permutation", "translation", "moving peer", "geometry and material response",
        "empty space", "static body lock", "impulse / mass and ballistic trajectory"])


@torch.inference_mode()
def main():
    torch.manual_seed(37)
    torch.set_num_threads(2)
    print(json.dumps(check()))
    if torch.cuda.is_available():
        print(json.dumps(check("cuda")))


if __name__=="__main__":
    main()

