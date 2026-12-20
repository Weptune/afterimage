"""Verify that scene changes cannot leak state or change terminal predictions."""
import json
import torch

from .fresh_eval import DOC, read, public_scene
from .profile_delivery import load, MeshSession, verify
from .profile_setup import OUT
from .scene_session import SceneSession


def expect_failure(fn,kind):
    try:
        fn()
    except kind:
        return
    raise AssertionError("Invalid request accepted")


@torch.inference_mode()
def main():
    model,commands = load()
    names = list(dict.fromkeys(r["name"] for r in read(DOC/"panel.json")))
    session = None
    checked = {}
    for name in names:
        states,mesh = public_scene(name)
        if session is None:
            session = SceneSession(model,states[0],mesh,commands)
            graph = session.graph
            first = session.predict(states[0],commands)
        else:
            session.replace_scene(mesh)
        assert session.graph is graph
        baseline = MeshSession(model,states[0],mesh)
        for x in states:
            a = baseline.predict(x,commands)
            b = session.predict(x,commands)
            assert torch.equal(a.view(torch.int32),b.view(torch.int32)),name
        checked[name] = len(states)
        del baseline
        print(name,len(states),"starts identical",flush=True)

    # Fail closed on an unsupported grid, then recover without recapturing.
    states,mesh = public_scene(names[0])
    v,i,p,friction,bounce = mesh
    vertices = torch.tensor([[0.,0.,0.],[13.,0.,0.],[0.,0.,1.]])
    bad = vertices,torch.tensor([[0,1,2]]),p,friction,bounce
    expect_failure(lambda:session.replace_scene(bad),ValueError)
    expect_failure(lambda:session.predict(states[0],commands),RuntimeError)

    # Same grid dimensions with changed origin, friction and restitution.
    altered = v,i,[p[0]+.125,p[1],p[2]],.8,.65
    session.replace_scene(altered)
    baseline = MeshSession(model,states[0],altered)
    a = baseline.predict(states[0],commands)
    b = session.predict(states[0],commands)
    assert not torch.equal(first,a) and torch.equal(a.view(torch.int32),b.view(torch.int32))
    session.replace_scene(mesh)
    restored = session.predict(states[0],commands)
    assert torch.equal(first.view(torch.int32),restored.view(torch.int32))
    assert session.graph is graph
    changed = commands.clone()
    changed[0,0,0,0] += 1
    expect_failure(lambda:session.predict(states[0],changed),ValueError)
    lock = verify()
    results = dict(checkpoint=lock["files"]["runs/mesh-response-v1/response.pt"],
                   starts_bitwise_equal=checked,schedules=len(commands),channels_per_schedule=26,
                   unchanged_graph=True,oversize_blocked=True,failed_install_blocks_predict=True,
                   changed_origin_material_equal=True,restored_equal=True,changed_menu_rejected=True)
    OUT.mkdir(exist_ok=True)
    (OUT/"parity.json").write_text(json.dumps(results,indent=2)+"\n")
    print("Switch, invalidation, recovery, material, translation and menu checks passed")


if __name__=="__main__":
    main()

