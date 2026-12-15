"""Frozen visual policy, mechanical intervention, and calibration receipts."""
from pathlib import Path
import numpy as np

DATA = Path("docs/evidence/visual-diagnostic")
OUT = Path("docs/evidence/physical-audit")


def door_images(raw):
    return raw.reshape(-1,3,12,3,12,3).transpose(0,1,3,2,4,5).reshape(-1,9,12,12,3)[:,1:]


def slide(tile,free,drive):
    """A five-pixel slide behind the right frame. The lamp stays on the frame."""
    after = tile.copy()
    active = free & drive
    after[active,3:8,6:11] = tile[active,3:8,1:6]
    after[active,3:8,1:6] = (6,14,21)
    return after


def observe(before,after):
    return (before!=after).any(axis=(1,2,3))


def lamp_policy(count,ids,reply):
    from scripts.diagnostic_search import solve,play
    from scripts.diagnostic_joint import tables
    p,y,q = tables(count)
    grid = (len(ids),len(p))
    policy = np.broadcast_to(solve(p[None],q[None],4),grid)
    aligned = np.take_along_axis(reply,ids[:,None,:],axis=2)
    seq,guess,_ = play(policy,ids[:,y],np.broadcast_to(p,grid),aligned)
    actual = np.pad(ids,((0,0),(0,1)),constant_values=8)[np.arange(len(ids))[:,None,None],seq]
    # Rank the recommendation first, keep the learned order everywhere else.
    rank = np.broadcast_to(ids[:,None,:],(*reply.shape[:2],8)).copy()
    assert (rank[:,:,:2]==guess[...,None]).any(2).all()
    replace = rank[:,:,0]!=guess
    rank[replace,:2] = rank[replace,:2][:,::-1]
    return actual.astype(np.uint8),rank.astype(np.uint8)


def mode_stream(rng,n,t):
    toggles = rng.random((n,t))<1/64
    toggles[:,0] = rng.random(n)<.5
    return np.cumsum(toggles,axis=1)%2==0


def fit(tiles,archive,query,rank,seed=14736):
    # One uniform physical choice per calibration board. The regime is
    # reconstructed solely by comparing training outcomes with recommendations.
    rng = np.random.default_rng(seed)
    mode = mode_stream(rng,512,192)
    board = rng.integers(len(archive["truth"]),size=mode.shape)
    index = board.flatten()
    rows = np.arange(len(index))
    choices = rank[index,0]
    target = np.where(mode.flatten(),choices[:,0],choices[:,1])
    assert (rank[:,0,0]==archive["truth"]).all()
    requested = rng.integers(8,size=len(index))
    pushed = choices[rows,requested]
    drive = rng.random(len(index))<.8
    before = tiles[index,pushed]
    result = slide(before,pushed!=target,drive)
    changed = observe(before,result)
    correct = choices[:,0]==target
    state = correct.reshape(mode.shape)
    switch = (state[:,1:]!=state[:,:-1]).mean()
    # Both transition directions share a hazard. Smooth each observation cell.
    totals = np.bincount(2*requested+correct,minlength=16).reshape(8,2)
    moved = np.bincount(2*requested+correct,weights=changed,minlength=16).reshape(8,2)
    likelihood = (moved+1)/(totals+2)
    return dict(board=board.astype(np.uint16),truth=target.astype(np.uint8),
                push=pushed.astype(np.uint8),drive=drive,changed=changed,
                rank=rank[:,0],query=query[:,0],hazard=switch,likelihood=likelihood,
                lamp_cost=.03*(query[index,0]<8).sum(-1).mean())


def run():
    import torch
    from scripts.diagnostic_search import boards,worlds
    from scripts.diagnostic_joint import read_model,order
    from scripts.visual_diagnostic import SkipPredictor
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    data = boards(2048,14719)
    case = worlds(data)
    for j in range(32):
        assert np.array_equal(case["reply"][:,j],case["reply"][:,j^28])
        assert np.all(case["truth"][:,j]!=case["truth"][:,j^28])
    with np.load(DATA/"joint-training.npz") as f:
        train = dict(f)
    tiles = door_images(train["raw"])
    old = None
    for seed in (1,2,3):
        net = SkipPredictor()
        net.load_state_dict(torch.load(DATA/f"model-skip-{seed}.pt",map_location="cpu",weights_only=True))
        prior,effect = read_model(net.eval(),data["raw"])
        ids = order(prior,effect)
        with np.load(DATA/f"fit-{seed}-1.npz") as f:
            tq,tr = lamp_policy(f["count"],f["order"],train["reply"][:,None,:])
            query,rank = lamp_policy(f["count"],ids,case["reply"])
        inside = np.arange(32)%8<4
        assert np.array_equal(rank[...,0]==case["truth"],np.broadcast_to(inside,case["truth"].shape))
        fit_data = fit(tiles,train,tq,tr)
        if old is not None:
            # Collapse identical downstream policies instead of counting replications.
            assert all(np.array_equal(a,b) for a,b in zip(old,(query,rank,tq,tr,ids)))
        old = (query,rank,tq,tr,ids)
        np.savez_compressed(OUT/f"vision-{seed}.npz",prior=prior,effect=effect,order=ids.astype(np.uint8))
    np.savez_compressed(OUT/"boards.npz",**data,**case,query=query,rank=rank,order=ids.astype(np.uint8))
    np.savez_compressed(OUT/"fit.npz",**fit_data)
    print("Three policies identical. Fitted hazard and lamp expense",fit_data["hazard"],fit_data["lamp_cost"])
    print("Motion frequencies, columns wrong and right",fit_data["likelihood"])


if __name__=="__main__":
    run()
