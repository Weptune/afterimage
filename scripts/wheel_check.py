"""Cross each held route pair with every hidden wheel. Freeze lookups before rendering outcomes."""
from dataclasses import replace
import csv
import gzip
import json
import numpy as np
import torch
from scripts.visual_worlds import trials, mixed_angles, fa, fd
from scripts.visual_inspection import load_view, VIEWS, plan, visual_filter, planner, match_signs
from scripts.register_inspection import reader,shift
from scripts.board_mixture import Board


def render_all(layout,c):
    # Camera returned to the board at this point. The sign is a function only of bay and identity.
    pose=(*fd.CAMERA,(fd.FACING_BOARD+layout.yaw)%fd.math.tau)
    for a in c.offer:
        for k in range(4):
            yield fd.render(layout,fd.Scene("board",board="photo",photo=(a,k)),pose)


@torch.inference_mode()
def cross(mixed):
    raw,original,reveal=load_view("mixed" if mixed else 0)
    if mixed:
        with np.load(VIEWS/"alignment_offsets.npz") as z:
            dx=torch.from_numpy(z["multi"])
        angles=mixed_angles()
    else:
        dx=torch.zeros(len(raw),dtype=torch.long)
        angles=np.zeros(720)
    pre=shift(raw,dx)
    nets,signs=reader(),visual_filter()
    actlist,probs=[],[]
    for seed in range(1,6):
        board=Board()
        board.load_state_dict(torch.load(VIEWS/f"mixture-{seed}.pt",weights_only=True,map_location="cpu"))
        act,p,*_=plan(pre,nets,planner(seed),"mixture",board)
        actlist.append(act.numpy())
        probs.append(p.numpy())
    # No camera choice can depend on a photograph or the hidden wheel.
    cases=[]
    seen=[]
    actual=[]
    for i,(l,pair) in enumerate(trials(14000 if mixed else 10000)):
        frames=torch.from_numpy(np.stack(list(render_all(replace(l,yaw=np.deg2rad(angles[i])),pair[0]))))
        for side,c in enumerate(pair):
            assert pair[0].offer==c.offer
            cases.append(c)
            actual.append([fa.arrangement(c.route,w) for w in fa.WHEELS])
            for opt,b in enumerate(c.offer):
                assert torch.equal(frames[4*opt+c.at_fault[b]],original[2*i+side,opt])
        seen.append(frames)
    photos=shift(torch.stack(seen),dx[::2])
    # Board reference and reveal are identical within each pair. Cache photo readings offline.
    assert torch.equal(pre[::2,0],pre[1::2,0]) and torch.equal(reveal[::2],reveal[1::2])
    ref=pre[::2,0].repeat_interleave(8,0)
    final=shift(reveal,dx)[::2].repeat_interleave(8,0)
    codes=[]
    for batch in zip(ref.split(128),photos.flatten(0,1).split(128),final.split(128)):
        codes.append(match_signs(signs,*batch))
    k,n=map(lambda xs:torch.cat(xs).numpy(),zip(*codes))
    k=np.repeat(k.reshape(-1,2,4),2,0)
    n=np.repeat(n.reshape(-1,8,4)[:,0,:],2,0)
    out=[]
    for seed,(acts,p) in enumerate(zip(actlist,probs),1):
        tag=f"multi-s{seed}-mixed" if mixed else f"mixture-s{seed}-yaw0"
        with gzip.open(VIEWS/f"{tag}.csv.gz","rt") as f:
            saved=list(csv.DictReader(f))
        success=[]
        for i,c in enumerate(cases):
            a=acts[i]
            assert int(saved[i]["choice"])==a
            hit=a!=2 and fa.role(c.route,c.fault,c.offer[a])=="opposite"
            for w,arr in enumerate(actual[i]):
                guess=0 if a==2 else p[i,a,k[i,a,arr[c.offer[a]]]].argmax()
                send=int((n[i]==guess).argmax())
                ok=c.now[send]==arr[c.fault]
                if w==c.wheel:
                    assert send==int(saved[i]["send"])
                success.append((i,w,a,send,int(ok),int(hit)))
        rows=np.array(success).reshape(720,2,8,6)
        complete=rows[:,:,:,4:].all(axis=(1,3))
        out.append(dict(run=tag,complete=int(complete.sum()),total=complete.size,
                        per_wheel=complete.sum(0).tolist(),all_eight=int(complete.all(1).sum()),
                        net=float(rows[:,:,:,4].mean()-.1*(acts!=2).mean())))
        np.savez_compressed(VIEWS/f"wheel-{tag}.npz",rows=rows.astype(np.int16))
    return out


if __name__=="__main__":
    torch.set_num_threads(1)
    scores=cross(False)+cross(True)
    (VIEWS/"wheel.json").write_text(json.dumps(scores,indent=1)+"\n")
    print([(s["complete"],s["all_eight"],round(s["net"],4)) for s in scores])
