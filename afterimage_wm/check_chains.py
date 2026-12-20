"""No fitting. Verify the contact operator and the captured N-body state path."""
import json
import torch

from .benchmark_chains import load_model, tasks, OUT, verify, public_scene, read_public
from .collision_response import ResponseRollout
from .mesh_inputs import schedules
from .multibody import MultiSession, validate


def check_contacts(model,base):
    # Five successive transfers in a single 150 ms transition. The decoder
    # receives no trajectory labels or predefined chain order.
    n = 6
    x = base[:1].expand(n,-1).clone()
    x[:,19] = .6
    p = torch.zeros(1,n,3,device=x.device)
    p[0,:,0] = torch.arange(n,device=x.device)*.37
    v = torch.zeros_like(p)
    v[0,0,0] = 6.
    w = torch.zeros_like(p)
    logits = torch.full((1,n,n,4),20.,device=x.device)
    def solve(x,p,v,w,z):
        return model.pair_response(x,p,v,w,z,.15)
    dp,dv,dr,dw = solve(x,p,v,w,logits)
    final = v+dv
    torch.testing.assert_close(final[0,-1,0],x.new_tensor(6.*.8**5),atol=1.e-5,rtol=0)
    assert dp[0,-1,0]>.1 and final.square().sum()<=v.square().sum()
    for empty in solve(x,p,-v,w,logits):
        assert not torch.count_nonzero(empty)
    # Equal and opposite linear impulse with unequal masses, spin and an oblique hit.
    x[:,17] = torch.linspace(.6,1.4,n,device=x.device)
    x[:,20:23] = .01156/x[:,17,None]
    v[0,0,2] = .5
    w[0,0,2] = 1.
    order = torch.tensor([3,0,5,2,4,1],device=x.device)
    result = solve(x,p,v,w,logits)
    permuted = solve(x[order],p[:,order],v[:,order],w[:,order],logits[:,order][:,:,order])
    for actual,changed in zip(result,permuted):
        torch.testing.assert_close(actual[:,order],changed,rtol=1e-5,atol=1e-5)
    momentum = (result[1]/x[:,17,None]).sum(1)
    assert momentum.abs().max()<1e-5
    # Opposing simultaneous strikes must not pick a winner by index.
    p[0,:3,0] = torch.tensor([-.4,0,.4],device=x.device)
    v.zero_()
    v[0,0,0],v[0,2,0] = 2.,-2.
    x[:,17]=1.
    _,kick,_,_ = solve(x[:3],p[:,:3],v[:,:3],w[:,:3]*0,logits[:,:3,:3])
    assert kick[0,1].abs().max()<1e-6 and kick[0,0,0]<0
    return dict(same_step_links=5,terminal_speed=float(final[0,-1,0]),
                momentum_error=float(momentum.abs().max()),simultaneous_symmetry=True,
                permutation=True,separating_no_impulse=True)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    lock = verify()
    model = load_model()
    old = ResponseRollout(width=416,depth=2)
    old.load_state_dict(model.state_dict(),strict=True)
    old = old.eval().requires_grad_(False).cuda()
    cases = tasks()
    start,mesh = public_scene(cases[0]["name"])
    session = MultiSession(model,mesh,batch=128)
    checks = check_contacts(model,start[0][0].cuda())
    x,g,f = start[0]
    x,g = x.cuda(),g.cuda()
    cmd = schedules()[:16].cuda()
    with torch.autocast("cuda",dtype=torch.float16):
        surface = model.encode(mesh[0].cuda(),mesh[1].cuda(),*mesh[2:])
        ref = old(x,g,f,cmd,surface)
        same = model(x,g,f,cmd,surface)
    for a,b in zip(ref,same):
        assert torch.equal(a,b)
    checks.update(two_body_exact=True,params=sum(p.numel() for p in model.parameters()))
    results = []
    for n in (3,4,6,8):
        case = next(r for r in cases if r["n"]==n)
        state = validate(read_public(case["public"]))
        x,g,f = state
        mesh = public_scene(case["name"])[1]
        session.replace_scene(mesh)
        commands = schedules(n)[::20]
        z = session.predict(state,commands)
        assert z.shape==(len(commands),n,13) and z.isfinite().all()
        # One-step graph replays must match the full unrolled computation.
        with torch.autocast("cuda",dtype=torch.float16):
            path,events,_ = session.model(x.cuda(),g.cuda(),f,commands[:128].cuda(),session.lookup.surface)
        assert events.shape==(128,8,n,n,4) and events.isfinite().all()
        torch.testing.assert_close(z[:128],path[:,-1].cpu(),rtol=0,atol=0)
        # Different padding and candidate order must not affect a branch.
        rev = session.predict(state,commands.flip(0))
        torch.testing.assert_close(z,rev.flip(0),rtol=0,atol=0)
        # A future impulse cannot change any earlier state.
        changed = commands[:128].clone()
        changed[:,5,1,2]+=1
        with torch.autocast("cuda",dtype=torch.float16):
            p2,_,_ = session.model(x.cuda(),g.cuda(),f,changed.cuda(),session.lookup.surface)
        assert torch.equal(p2[:,:5],path[:,:5]) and not torch.equal(p2[:,5:],path[:,5:])
        results.append(dict(bodies=n,world=case["name"],finite=True,exact_replay=True,
                            reverse_order_exact=True,causal=True))
        print(n,"bodies passed",flush=True)
    assert lock==verify()
    (OUT/"checks.json").write_text(json.dumps(dict(contacts=checks,rollouts=results),indent=2)+"\n")
    print(checks)


if __name__=="__main__":
    main()

