"""Render matched inspection traces. No state labels are inputs to the planner."""
from dataclasses import replace
from itertools import groupby
from pathlib import Path
import numpy as np
from afterimage import fourdoor as fd, fourdoor_active as fa
from afterimage.splits import allocate
from scripts.active_matched import histories, SWAPS

CACHE = Path("runs/visual-inspection")
YAWS = (0, -3, 3)


def trials(offset=10000):
    """One board pair per word, fault, ordered offer. Wheel cycles over eight states per word."""
    rng = np.random.default_rng(40127)
    it = iter(histories(2))
    pairs = zip(it,it)
    for k,(_, block) in enumerate(groupby(pairs,lambda pair: pair[0][1:])):
        options = list(block)
        assert len(options)==8
        pair = options[rng.integers(8)]
        wheel = k % 8
        now = fa.ROUTES[rng.integers(24)]
        layout = fd.Layout.from_seed(allocate("active/dev",offset+k),timing=(k%2,1+k//2%2))
        yield layout, tuple(fa.ActiveCase(start,changes,wheel,f,offer,now) for start,changes,f,offer in pair)


def observe(layout,case):
    """Branch through both purchases in the simulator. Only the chosen photo is exposed after choice."""
    shots = [fa.build(layout,case,a,0) for a in (0,1)]
    tl = shots[0]["timeline"]
    assert np.array_equal(*(e["inputs"][:tl.choice+1] for e in shots))
    assert np.array_equal(*(e["inputs"][tl.reveal] for e in shots))
    # Read event positions from visible bursts, never from state labels. Two ticks per card.
    seen = shots[0]["visible"]
    start = np.flatnonzero(seen & ~np.r_[False,seen[:-1]])
    assert len(start)==4
    on, flash, offer, reveal = start
    end = np.flatnonzero(~seen)[0]
    prefix = [*range(on,end,2),flash,offer]
    assert offer+2 == tl.photo and offer+1 == tl.choice and reveal == tl.reveal
    return (shots[0]["inputs"][prefix], np.stack([e["inputs"][offer+2] for e in shots]),
            shots[0]["inputs"][reveal])


def mixed_angles():
    values=np.array([.75,1.25,2.25,2.75,3.75,5.5])
    return np.random.default_rng(617).permutation(np.tile(np.r_[values,-values],60))


def make(yaw,offset=10000):
    CACHE.mkdir(exist_ok=True,parents=True)
    path=CACHE/f"view{yaw}.npz"
    items=[]
    for k,(lay,pair) in enumerate(trials(offset)):
        degrees=mixed_angles()[k] if yaw=='mixed' else yaw
        group=[]
        for c in pair:
            pre,photos,now=observe(replace(lay,yaw=np.deg2rad(degrees)),c)
            group.append(pre)
            items.append((pre,photos,now))
        assert np.array_equal(group[0][2:],group[1][2:])
    assert len(items)==1440
    pre,photos,now=map(np.stack,zip(*items))
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,pre=pre,photos=photos,now=now)
    temp.replace(path)
    print(yaw,len(items),"traces",len(np.unique(pre[:,1].reshape(len(pre),-1),axis=0)),"unique route images",flush=True)


if __name__=="__main__":
    for yaw in YAWS:
        make(yaw)
