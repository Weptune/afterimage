"""Post-hoc tests for alternative representations of the same motion."""
import json
import numpy as np
import torch
from scripts.active_matched import OUT, Planner, ROUTES, SWAPS, features, score
from afterimage.fourdoor_active import apply_swaps, pairing


def equivalent(p, q):
    return sorted(p) == list(range(4)) and all(
        pairing(tuple(r[j] for j in p)) == pairing(tuple(r[j] for j in q))
        for r in ROUTES)


def check(seed):
    model = Planner("learned")
    model.load_state_dict(torch.load(OUT/f"learned-{seed}.pt", weights_only=True, map_location="cpu"))
    model.eval()
    mats = model.ops.softmax(-1)
    ids = mats.argmax(-1)
    hard = torch.eye(4)[ids]
    records = []
    for i,swap in enumerate(SWAPS):
        expected = apply_swaps(range(4), [swap])
        actual = tuple(ids[i].tolist())
        records.append(dict(exchange=swap, decoded=actual, physical=actual==expected,
                            equivalent=equivalent(actual,expected)))
    # Test every route against the trained repair head directly. A successful
    # quotient argument for hard operators requires this base case too.
    results = {}
    for depth in (0,2,4,8,16,32):
        if depth==2:
            x, fs, slots = features([2])
            moves = x[1]
            route = x[0].view(-1,4,4)
            fault, offer = x[2:4]
        else:
            # 32 common words per depth. For each, use all 384 decisive contexts.
            count = 1 if depth == 0 else 32
            idx = np.random.default_rng(812+depth).integers(6,size=(count,depth))
            moves = torch.eye(6)[idx].repeat_interleave(384,dim=0)
            x,fs,slots = features([0])
            perm = torch.eye(4)[torch.tensor([apply_swaps(range(4),[s]) for s in SWAPS])]
            route = x[0].view(-1,4,4).repeat(count,1,1)
            for m in reversed(moves.unbind(1)):
                route = perm[m.argmax(-1)] @ route
            fault, offer = x[2].repeat(count,1), x[3].repeat(count,1,1)
            fs, slots = np.tile(fs,count), np.tile(slots,(count,1))
        for name,bank in (("soft",mats),("hard",hard)):
            r = route
            for m in moves.unbind(1):
                r = bank[m.argmax(-1)] @ r
            ff = fault[:,None,:] @ r
            oo = offer @ r
            z = torch.cat([ff.expand(-1,2,-1),oo],-1)
            a = torch.cat([z[:,:,None,:].expand(-1,-1,4,-1),torch.eye(4).expand(len(z),2,4,4)],-1)
            p = torch.cat([model.head(chunk).softmax(-1) for chunk in a.split(512)]).numpy()
            if depth==2 and name=="soft":
                with np.load(OUT/f"learned-{seed}.npz") as ref:
                    assert np.allclose(p,ref["held"],atol=1e-6)
            results[f"{name}-{depth}"] = score(p,fs,slots,.1)
    return dict(operators=records, results=results)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        rows = [check(i) for i in range(1,6)]
    for r in rows:
        print(sum(x["physical"] for x in r["operators"]),sum(x["equivalent"] for x in r["operators"]),
              {k: round(v["net"],4) for k,v in r["results"].items()})
    (OUT.parent/"transfer.json").write_text(json.dumps(rows,indent=1)+"\n")
