"""Test an unfamiliar change without exposure to malfunctioning equipment."""
import numpy as np
from scripts.unnamed_fit import OUT, OLD
from scripts.physical_boards import door_images,slide,observe
from scripts.physical_policy import inputs,update,transition,T,N

CHECKS = np.arange(0,T,5)
SHIFT = np.array([-4.,-2.,-1.,1.,2.,4.])
RULES = ("suspected","mobile","random","alternate")
SCENES = ("healthy","outage","lamp_flip","weak","echo","camera","both","changing")


def evidence(pred,motion):
    # Arithmetic mean of likelihood ratios over all start times and signed shifts.
    n,t = pred.shape
    running = np.zeros((n,len(SHIFT)))
    values = []
    for j in range(t):
        ratio = np.exp(motion[:,j,None]*SHIFT)/(1+pred[:,j,None]*np.expm1(SHIFT))
        running = (running+1)*ratio
        values.append((running.mean(1)+(t-j-1))/t)
    return np.stack(values,axis=1)


def assess(records):
    rank,changed,pred = records
    score = evidence(pred,changed)
    first = np.where(score>=20,CHECKS+1,T+1).min(1)
    return score,first


def proposals(fit,rule,random,callback):
    # No condition argument, no availability flag, no repair outcomes.
    p = np.full(N,.5)
    lik = fit["likelihood"]
    ranks,seen,probs = [],[],[]
    for j,t in enumerate(CHECKS):
        pred = (1-p[:,None])*lik[:,0]+p[:,None]*lik[:,1]
        if rule=="suspected":
            k = (p<.5).astype(int)
        elif rule=="mobile":
            k = pred.argmax(1)
        elif rule=="alternate":
            k = np.full(N,j%2)
        elif rule=="random":
            k = random[:,j]
        else:
            raise ValueError(rule)
        moved = callback(t,k)
        ranks.append(k)
        seen.append(moved)
        probs.append(pred[np.arange(N),k])
        p = update(p,moved,lik[k])[0]
        for _ in range(5):
            p = transition(p,fit["hazard"])
    return np.stack(ranks,1),np.stack(seen,1),np.stack(probs,1)


def run():
    with np.load(OLD/"boards.npz") as f, np.load(OLD/"fit.npz") as a:
        d,fit = dict(f),dict(a)
    tiles = door_images(d["raw"])
    env = inputs(d,17420)
    random = np.random.default_rng(17421).integers(8,size=(N,len(CHECKS)))
    rows = []
    for scene in SCENES:
        def response(t,k):
            idx = env["board"][:,t]
            base = env["base"][:,t]
            q = d["rank"][idx,base,k]
            threshold = 8
            if t>=64 and scene=="weak":
                threshold = 4
            if t>=64 and scene in ("outage","both"):
                threshold = 0
            invert = np.full(N,scene=="lamp_flip" and t>=64 or scene=="both" and t>=96)
            if scene=="changing":
                invert = ~env["normal"][3,:,t]
            if scene=="echo":
                # A hidden reversal on 65 is omitted from the displayed motion.
                invert[:] = False
            target = d["truth"][idx,np.where(invert,base^28,base)]
            before = tiles[idx,q]
            after = slide(before,q!=target,env["drive"][:,t]<threshold)
            if scene=="camera" and t>=64:
                after = before
            return observe(before,after)
        records = []
        for rule in RULES:
            triple = proposals(fit,rule,random,response)
            score,first = assess(triple)
            records.append((*triple,score,first))
        rows.append(records)
    packed = {name:np.stack([[v[j] for v in runs] for runs in rows])
              for j,name in enumerate(("rank","changed","pred","score","first"))}
    packed["rank"] = packed["rank"].astype(np.uint8)
    np.savez_compressed(OUT/"encounter.npz",**packed,**env)
    print("First alarm by board 96")
    print((packed["first"]<=96).mean(2))
    print("First alarm by board 192")
    print((packed["first"]<=192).mean(2))


if __name__=="__main__":
    run()
