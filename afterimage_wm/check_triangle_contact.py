"""Analytic contact checks and frozen network parity. No optimization or fitting."""
import json
import torch

from .benchmark_chains import load_model, read_public, public_scene, tasks, schedules, verify
from .assess_triangle_contact import OUT
from .triangle_contact import ContactSession, TriangleContact, frozen_logits
from .contact_planner import ContactPlanner


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    lock=verify()
    model=load_model()
    device=next(model.parameters()).device
    contact=TriangleContact(device)
    first=tasks()[0]
    x,g,_=read_public(first["public"],device)
    x=x[:2].clone()
    x[:,18]=0
    x[:,19]=1
    x[:,13:16]=.4
    zero=torch.zeros_like(g)
    def mesh(points,faces):
        return torch.tensor(points,dtype=torch.float32),torch.tensor(faces),[0,0,0],0.,1.
    wall=mesh([[0,0,0],[0,2,0],[0,0,2]],[[0,1,2]])
    contact.install(wall)
    state=x[None,:,:13].expand(5,-1,-1).contiguous()
    state[:,1,:3]=10
    state[:,0,:3]=state.new_tensor([[-1,.5,.5],[1,.5,.5],[-1,-.1,.5],[-1,-.1,-.1],[-1,-.3,.5]])
    state[:,0,3]=state.new_tensor([240,-240,240,240,240])
    cmd=torch.zeros_like(state[:,:,:3]).contiguous()
    out,ev=contact.step(x,zero,state,cmd,record=True,ticks=1)
    # Two-sided contact even with a displacement five times the diameter.
    torch.testing.assert_close(out[:2,0,0],state.new_tensor([-1.4,1.4]),atol=1.e-5,rtol=0)
    assert out[2,0,4]<-1 and out[3,0,4]<-1 and out[3,0,5]<-1
    assert out[4,0,0]==1 and not ev.any()
    for speed in out[:,0,3:6].norm(dim=1):
        assert abs(speed.item()-240)<.002
    # Face ordering, degenerate primitives and unused points have no effect.
    reverse=mesh([[0,0,0],[0,2,0],[0,0,2],[-9,0,0]],[[2,1,0],[0,0,0]])
    contact.install(reverse)
    torch.testing.assert_close(out,contact.step(x,zero,state,cmd,ticks=1)[0],rtol=0,atol=1.e-5)
    # Falling sphere and friction on a large horizontal plane.
    ground=mesh([[-10,0,-10],[10,0,-10],[10,0,10],[-10,0,10]],[[0,1,2],[0,2,3]])
    contact.install((*ground[:3],.5,0.))
    x[:,19]=0
    state[:,0,:6]=state.new_tensor([0,.2,0,2,0,0])
    path=state
    for _ in range(8):
        path,_=contact.step(x,g,path,cmd)
    assert torch.all((path[:,0,1]-.2).abs()<1.e-4)
    assert (path[:,0,3]<1.99).all() and (path[:,0,12]<0).all()
    # Gravity-free flight off the edge, without a global floor clamp.
    state[:,0,:6]=state.new_tensor([12,.2,0,0,-3,0])
    assert (contact.step(x,zero,state,cmd)[0][:,0,1]<0).all()
    results=[]
    menu=schedules()[:,:,0].contiguous().cuda()
    session=ContactSession(model,public_scene(first["name"])[1],batch=128)
    for n in (3,4,6,8):
        case=next(q for q in tasks() if q["n"]==n)
        public=read_public(case["public"])
        mesh=public_scene(case["name"])[1]
        session.replace_scene(mesh)
        x,g,_=read_public(case["public"],device)
        u=x.new_zeros(128,8,n,3)
        u[:,:,0]=menu[::27][:128]
        transition=x[None,:,:13].expand(128,-1,-1).contiguous()
        with torch.autocast("cuda",dtype=torch.float16):
            surface=session.lookup.surface
            model.sample=session.lookup
            try:
                orig=model(x,g,0,u[:,:1],surface)[1][:,0]
            finally:
                del model.sample
            score=frozen_logits(session.model,x,g,transition[:,:,:3],
                transition[:,:,3:6]+u[:,0]*x[None,:,17:18],transition[:,:,6:10],transition[:,:,10:],surface)
            torch.testing.assert_close(score,orig,atol=0,rtol=0)
            for step in range(8):
                transition,_,_=session.transition(x,g,transition,u[:,step].contiguous(),record=True)
        compiled=session.predict(public,u)
        assert torch.equal(compiled,transition.cpu()) and torch.isfinite(compiled).all()
        assert torch.equal(compiled.flip(0),session.predict(public,u.flip(0)))
        # Direct 144-tick launch must match eight 18-tick launches in physics channels.
        contact.install(mesh)
        full=contact.step(x,g,x[None,:,:13].expand(128,-1,-1).contiguous(),u.transpose(0,1).contiguous(),ticks=144)[0]
        z=x[None,:,:13].expand(128,-1,-1).contiguous()
        for step in range(8):
            z,_=contact.step(x,g,z,u[:,step].contiguous())
        assert torch.equal(full[:,:,:6],z[:,:,:6]) and torch.equal(full[:,:,10:],z[:,:,10:])
        planner=ContactPlanner(None,mesh,menu)
        assert torch.equal(planner.endpoints(public,list(range(0,128*27,27))),full[:,:,:3].cpu())
        results.append(n)
        print(n,"exact logits, graph, permutation and direct kernel",flush=True)
    # The public lazy iterator must offer no duplicates, and stopping after
    # the planar pass must cause no contact setup or inference.
    case=next(q for q in tasks("geometry-") if q["key"]=="geometry-apartment-3")
    public=read_public(case["public"])
    for opt in (None,model):
        planner=ContactPlanner(opt,public_scene(case["name"])[1],menu)
        generator=planner.proposals(public,case["goal"])
        ids=next(generator)
        assert planner.session is None and len(ids)==4
        for block in generator:
            ids.extend(block)
        assert len(set(ids))==len(ids)==64
        file="original-"+("learned" if opt is not None else "material")+"-1.json"
        if (OUT/file).exists():
            expected=json.loads((OUT/file).read_bytes())["rows"]
            assert ids==next(r["top64"] for r in expected if r["key"]==case["key"])
    assert verify()==lock
    OUT.mkdir(exist_ok=True)
    (OUT/"checks.json").write_text(json.dumps(dict(frozen=True,replay_sizes=results,lazy_proposals=True,thin_wall=True,
        edge=True,vertex=True,resting=True,friction=True,free_flight=True,material_parity=True),indent=2)+"\n")


if __name__=="__main__":
    main()
