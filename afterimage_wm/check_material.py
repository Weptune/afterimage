"""Reference parity and independence checks using public data only."""
import json
import numpy as np
import torch

from .unknown_material import (OUT,DATA,read,verify,MaterialProbe,load_model,mesh_for,actions,
                               sphere_table,identify,GRID,TRACKS,METHODS)


@torch.inference_mode()
def main():
    lock=verify()
    torch.set_num_threads(2)
    inputs=read(DATA/"observations.json")
    assert set(inputs)=={"version","rates","scenes"}
    model=load_model()
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    checked=0
    for scene in inputs["scenes"]:
        assert set(scene)=={"name","geometry","custom","demo","demoAction","menu","query","goal","clips"}
        assert set(scene["clips"])==set(TRACKS)
        assert len(scene["menu"])==18 and len(set(map(str,scene["menu"])))==18
        assert min(np.linalg.norm(np.array(a)-b) for a in scene["demo"] for b in scene["query"])>.44
        assert all(np.asarray(v).shape==(4,6,3,3) for v in scene["clips"].values())
        assert mesh_for(scene)[3:]==(.3,.28)
    for name in ("bank","virtual-city"):
        scene=next(q for q in inputs["scenes"] if q["name"]==name)
        mesh=mesh_for(scene)
        for method in METHODS:
            probe=MaterialProbe(model,mesh,method=="frozen")
            for track in TRACKS:
                for pair in ((.2,.8),(.8,.1)):
                    probe.surface((.3,.28))
                    probe.prepare(scene["demo"],[scene["demoAction"]])
                    demo=probe.run(track,pair,True)
                    # Compare the full clip with ordinary eager steps using a
                    # newly encoded field, including both material channels.
                    actual=(*mesh[:3],*pair) if track=="surface" else mesh
                    probe.session.replace_scene(actual)
                    x=sphere_table(scene["demo"],probe.device)
                    if track=="sphere":
                        x[:,18:20]=x.new_tensor(pair)
                    state=x[None,:,:13].expand(probe.batch,-1,-1).contiguous()
                    u=x.new_zeros((probe.batch,3,3))
                    u[0,0]=actions([scene["demoAction"]],probe.device)[0]
                    test=[]
                    with torch.autocast("cuda",dtype=torch.float16):
                        for _ in range(6):
                            state,_,_=probe.session.transition(x,probe.g,state,u)
                            test.append(state[0,:,:3])
                            u.zero_()
                    torch.testing.assert_close(torch.stack(test),demo,rtol=0,atol=0)
                    checked+=1
    # Reordering the list of observations must only reorder the answers.
    bank=torch.arange(len(GRID),dtype=torch.float32)[:,None,None,None].expand(-1,6,3,3)
    for i in (89,13,109,4,89):
        obs=bank[i].tolist()
        assert identify(bank,obs)["estimate"]==GRID[i]
    assert verify()==lock
    (OUT/"checks.json").write_text(json.dumps(dict(frozen=True,public_schema=True,distinct_starts=True,
        independent_estimates=True,exact_demo_replays=checked),indent=2)+"\n")
    print("Verified",checked,"exact clips and public input checks")


if __name__=="__main__":
    main()
