"""Matched, exhaustive inspection under unseen exchange compositions (development).

Train from full action outcomes for sampled hidden wheels. No query label. Both a
uniform photo prior and the 1/4 direct-commit value are given to every planner.
"""
from itertools import combinations, permutations
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from torch import nn

from afterimage.fourdoor_active import ROUTES, WHEELS, apply_swaps, role

OUT = Path("docs/evidence/memory-action/active")
SWAPS = tuple(combinations(range(4), 2))
MODELS = ("blind", "plain", "routed", "learned")
STEPS = 2000
BATCH = 128


def histories(depth):
    """Adjacent entries share all late inputs and swaps. Exchange the two offered slots."""
    for changes in permutations(SWAPS, depth):
        for f, a, b in permutations(range(4), 3):
            for final in ROUTES:
                if role(final, f, a) != "opposite":
                    continue
                for route in (final, apply_swaps(final, ((a,b),))):
                    start = apply_swaps(route, reversed(changes))
                    yield start, changes, f, (a,b)


def features(depths):
    starts, moves, faults, offers, ends = [], [], [], [], []
    for d in depths:
        for start, changes, f, offer in histories(d):
            starts.append(start)
            moves.append([SWAPS.index(c) for c in changes] + [6]*(2-d))
            faults.append(f)
            offers.append(offer)
            ends.append(apply_swaps(start, changes))
    i = np.arange(len(ends))
    f, offer, final = map(np.asarray, (faults, offers, ends))
    fs = final[i, f]
    slots = final[i[:,None], offer]
    oh = np.eye(4, dtype=np.float32)
    moves = np.eye(7,dtype=np.float32)[moves][:,:,:6]
    inputs = [oh[starts].reshape(len(i),16), moves, oh[f], oh[offer], oh[fs], oh[slots]]
    return tuple(map(torch.from_numpy, inputs)), fs, slots


class Planner(nn.Module):
    """All models estimate P(jammed identity | history, chosen camera, photograph)."""
    def __init__(self, name):
        super().__init__()
        self.name = name
        width = 12
        if name == "plain":
            self.start = nn.Linear(16, 48)
            self.update = nn.GRUCell(6, 48)
            width += 48
        if name == "learned":
            self.ops = nn.Parameter(.01 * torch.randn(6, 4, 4))
        self.head = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 64),
                                  nn.SiLU(), nn.Linear(64, 4))

    def forward(self, inputs):
        start, moves, fault, offer, fault_slot, offer_slot = inputs
        if self.name == "routed":
            fault, offer = fault_slot, offer_slot
        if self.name == "learned":
            route = start.view(-1,4,4)
            bank = self.ops.softmax(-1)
            for m in moves.unbind(1):
                transform = bank[m.argmax(-1)]
                route = torch.where(m.any(1)[:,None,None], transform @ route, route)
            fault = (fault[:,None,:] @ route).squeeze(1)
            offer = offer @ route
        if self.name == "plain":
            h = self.start(start)
            for m in moves.unbind(1):
                h = torch.where(m.any(1,keepdim=True), self.update(m,h), h)
            fault = torch.cat([fault,h],1)
        z = torch.cat([fault[:,None,:].expand(-1,2,-1),offer],2)
        photos = torch.eye(4).expand(len(z),2,4,4)
        return self.head(torch.cat([z[:,:,None,:].expand(-1,-1,4,-1),photos],3))


def learn(name, seed, batch):
    x, fs, slots = batch
    torch.manual_seed(seed)
    model = Planner(name)
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    # Same histories and wheels for each model and initialization.
    rng = np.random.default_rng(1412)
    for _ in range(STEPS):
        ids = rng.integers(len(fs),size=BATCH)
        wheels = np.asarray(WHEELS)[rng.integers(8,size=BATCH)]
        photo = wheels[np.arange(BATCH)[:,None],slots[ids]]
        jam = wheels[np.arange(BATCH),fs[ids]]
        scores = model(tuple(z[ids] for z in x))
        logits = scores[np.arange(BATCH)[:,None],np.arange(2),photo]
        loss = nn.functional.cross_entropy(logits.flatten(0,1),
                                           torch.from_numpy(jam).long().repeat_interleave(2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def score(p, fs, slots, price):
    """Counterfactual return averaged over all 8 wheel states, including repair errors."""
    n = len(fs)
    assert p.shape == (n,2,4,4) and np.isfinite(p).all() and (p>=0).all()
    assert np.allclose(p.sum(-1),1)
    estimated = p.max(-1).mean(-1) - price
    action = np.column_stack([estimated,np.full(n,.25)]).argmax(1)
    opposite = ((slots-fs[:,None])%4 == 2)
    assert (opposite.sum(1)==1).all() and (opposite[::2] != opposite[1::2]).all()
    ideal = opposite.argmax(1)
    hit = action == ideal
    repair = p.argmax(-1)
    actual = np.zeros((n,2))
    for wheel in WHEELS:
        arr = np.asarray(wheel)
        guess = repair[np.arange(n)[:,None],np.arange(2),arr[slots]]
        actual += (guess==arr[fs,None])/8
    values = np.column_stack((actual-price,np.full(n,.25)))
    perfect = np.column_stack((.5+.5*opposite-price,np.full(n,.25)))
    oracle = perfect.argmax(1)
    idx = np.arange(n)
    return dict(contexts=n, pairs=n//2, both=int((hit[::2]&hit[1::2]).sum()),
                informative=int(hit.sum()), commits=int((action==2).sum()),
                correct_actions=int((action==oracle).sum()),
                net=float(values[idx,action].mean()), oracle_query=float(values[idx,oracle].mean()),
                oracle_repair=float(perfect[idx,action].mean()), oracle=float(perfect.max(1).mean()))


def run(models=MODELS):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    train = features([0,1])
    held = features([2])
    for name in models:
        for seed in range(1,6):
            prefix = OUT / f"{name}-{seed}"
            path = prefix.with_suffix(".npz")
            if not path.exists():
                model = learn(name,seed,train)
                with torch.no_grad():
                    arrays = {s: torch.cat([model(chunk).softmax(-1) for chunk in
                              zip(*(a.split(512) for a in data[0]))]).numpy()
                              for s,data in (("seen",train),("held",held))}
                    if name == "learned":
                        inputs = held[0]
                        arrays["matrices"] = model.ops.softmax(-1).numpy()
                        for key, edits in (("skip",torch.zeros_like(inputs[1])),
                                           ("reverse",inputs[1].flip(1))):
                            edited = (inputs[0], edits, *inputs[2:])
                            arrays[key] = torch.cat([model(chunk).softmax(-1) for chunk in
                                          zip(*(a.split(512) for a in edited))]).numpy()
                torch.save(model.state_dict(),prefix.with_suffix(".pt"))
                temp = prefix.with_suffix(".tmp.npz")
                np.savez_compressed(temp,**arrays)
                temp.replace(path)
            result = dict(model=name, seed=seed, updates=STEPS, batch=BATCH,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            with np.load(path) as data:
                for s,(_,fs,slots) in (("seen",train),("held",held)):
                    result[s] = {str(c):score(data[s],fs,slots,c) for c in (.1,.5,.8)}
                if name == "learned":
                    expected = np.array([apply_swaps(range(4), [s]) for s in SWAPS])
                    result["rows_recovered"] = int((data["matrices"].argmax(-1)==expected).sum())
                    for key in ("skip","reverse"):
                        result[key] = score(data[key],*held[1:],.1)
            prefix.with_suffix(".json").write_text(json.dumps(result,indent=1)+"\n")
            print(name,seed, result["held"]["0.1"],flush=True)


if __name__ == "__main__":
    run()
