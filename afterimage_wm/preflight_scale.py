"""Verify all pilot cells using only deterministic simulation and inference."""
from io import BytesIO
import gc

import numpy as np
import torch

from .analyze_scale import decisions
from .build_cascade import digest
from .build_scale import BLOCK, Bank, base_block, batch_indices
from .scale_validation import TRANSFER, audit_transfer, development, fingerprint, score_paths
from .scaling_plan import BATCH, DOC, SEEDS, STEPS, VOLUMES
from .train_scale import (RECIPE, dataset, evaluation, initialize, losses, pilot,
                          sources, state_hash, write_json)


def check_schedule(n,seed):
    spec = Bank(pairs=n,seed=seed)
    schedule = list(batch_indices(spec))
    rows,shots = (np.stack(x) for x in zip(*schedule))
    assert rows.shape==shots.shape==(STEPS,BATCH)
    np.testing.assert_array_equal(rows[:,::2]^1,rows[:,1::2])
    np.testing.assert_array_equal(shots[:,::2],shots[:,1::2])
    counts = np.bincount((25*rows+shots).ravel(),minlength=50*n)
    assert counts.shape==(50*n,) and (counts==max(VOLUMES)//n).all()
    return {i:schedule[i] for i in (0,STEPS//2,STEPS-1)}


def split_check(dev):
    starts = set()
    for name,b in dev.items():
        d,t = b["inputs"],b["truth"]
        for x in (*d.values(),b["goals"]["goals"]):
            np.testing.assert_array_equal(x,x[t["twin"]])
        for key in ("bodies","demo_bodies"):
            for x in d[key][::2]:
                assert x.tobytes() not in starts
                starts.add(x.tobytes())
        assert np.linalg.norm(d["bodies"][:,0,:2]-d["demo_bodies"][:,0,:2],axis=-1).min()>.04
        assert np.linalg.norm(d["actions"][:,:,None]-d["demo_actions"][:,None],axis=-1).min()>.04
        perfect = score_paths(b,{"oracle":t["target"]})
        np.testing.assert_allclose(perfect["informed"],perfect["methods"]["oracle"]["utility"])
    for seed in SEEDS:
        for index in range(max(VOLUMES)//BLOCK):
            d = base_block(seed,"train",index)[0]
            for key in ("bodies","demo_bodies"):
                assert all(x.tobytes() not in starts for x in d[key])
    return len(starts)


@torch.inference_mode()
def run():
    if not __debug__:
        raise RuntimeError("Preflight requires assertions")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 GPU required for the selected pilot")
    device = "cuda"
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = pilot()
    rec = dict(source=sources(),recipe=RECIPE,matrix=digest(DOC/"matrix.csv"),jobs=rows,
               torch=str(torch.__version__),numpy=np.__version__,device=torch.cuda.get_device_name(),
               mode="forward only, random initialization",cells={})
    dev = development()
    rec["validation"] = {k:fingerprint(b) for k,b in dev.items()}
    rec["disjoint_dev_starts"] = split_check(dev)
    rec["transfer_checks"] = {}
    for key in TRANSFER:
        rec["transfer_checks"][key] = audit_transfer(key,dev[key])
        print(key,"validation passed",flush=True)
    schedules = {n:check_schedule(n,rows[0]["seed"]) for n in sorted({r["pairs"] for r in rows})}
    seen = {}
    for spec in dict.fromkeys(Bank.from_job(r) for r in rows):
        gc.collect()
        torch.cuda.empty_cache()
        tokens,y,identity = dataset(spec,device)
        assert tokens.base.shape==(spec.pairs*2,72,16)
        assert torch.equal(tokens.base[::2,60:],tokens.base[1::2,60:])
        assert torch.equal(tokens.commands[::2],tokens.commands[1::2])
        assert (tokens.base[::2,:60]!=tokens.base[1::2,:60]).flatten(1).any(1).all()
        for r in rows:
            if Bank.from_job(r)!=spec:
                continue
            torch.cuda.reset_peak_memory_stats()
            net = initialize(r,device).eval()
            start = state_hash(net)
            if start!=seen.setdefault(r["width"],start):
                raise RuntimeError("Mismatched initialization")
            for i,pair in schedules[spec.pairs].items():
                loss = list(losses(net,tokens,y,pair))
                assert len(loss)==BATCH//RECIPE["micro"]
                assert torch.isfinite(torch.stack(loss)).all()
                assert all(not v.requires_grad for v in loss)
            if not any(c["initial"]==start for c in rec["cells"].values()):
                # Verify checkpoint round-trip in memory. Do not write weights.
                buf = BytesIO()
                torch.save(net.state_dict(),buf)
                buf.seek(0)
                restored = initialize(r,device).eval()
                restored.load_state_dict(torch.load(buf,weights_only=True,map_location=device))
                assert state_hash(restored)==start
                del restored,buf
                summaries,paths = evaluation(net,dev,device,r)
                groups = summaries["source"]["by_exposure"]
                assert groups["trained_laws"]["pairs"]==64*r["families"]
                assert sum(g["pairs"] for g in groups.values())==768
                # Ensure actual validation metadata is safe to restore with restricted loading.
                buf = BytesIO()
                torch.save(summaries,buf)
                buf.seek(0)
                assert summaries==torch.load(buf,weights_only=True,map_location="cpu")
                del buf
                for law in TRANSFER:
                    recalc = decisions(dev[law],paths[law])
                    entry = summaries[law]["methods"]["model"]
                    np.testing.assert_allclose(recalc["excess"].mean(),entry["above_blind"],atol=1e-9)
                    np.testing.assert_allclose(recalc["swap"].mean(),entry["matched_minus_swapped"],atol=1e-9)
                del summaries,paths
            assert start==state_hash(net) and all(p.grad is None for p in net.parameters())
            rec["cells"][r["run"]] = dict(initial=start,data=identity,
                checked_batches=[1,STEPS//2+1,STEPS],forward_peak_mib=torch.cuda.max_memory_allocated()/2**20)
            print(r["run"],"passed",flush=True)
            del net
        del tokens,y
    assert rec["source"]==sources() and len(rec["cells"])==8
    write_json(DOC/"preflight.json",rec)
    print("All eight cells validated. No optimizer, backward pass or weights written.")


if __name__=="__main__":
    run()
