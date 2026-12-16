"""NumPy-only verification of saved evidence. Frozen CNN inference requires PyTorch separately."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image

from scripts.summarize_pri_studies import ROOT, load, make_summary
from verifiable_exec import pri_compositional as bench
from verifiable_exec.pri_theory import compare


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def check_digest(path,expected):
    data=path.read_bytes()
    variants=[data]
    if path.suffix in (".py",".md",".json"):
        lf=data.replace(b"\r\n",b"\n")
        variants.extend([lf,lf.replace(b"\n",b"\r\n")])
    require(any(hashlib.sha256(d).hexdigest()==expected for d in variants),str(path))


def verify_core():
    inv=load("frozen_inventory")
    require(len(inv["sha256"])==19,"frozen inventory count")
    for path,sha in inv["sha256"].items():
        check_digest(Path(path),sha)
    for split,n in (("val",48),("test",72)):
        d=load("pri_wm_"+split)
        for name,c in d["conditions"].items():
            for k,v in c["policies"].items():
                require(v["n"]==n*3*5 and abs(v["ret"]-np.mean(c["per_seed"][k]))<.00006,
                        f"single-cover denominators or return {split} {name} {k}")
            for key,ci in c["paired_cis"].items():
                other=key.removeprefix("pri_wm_minus_")
                delta=c["policies"]["pri_wm"]["ret"]-c["policies"][other]["ret"]
                require(abs(delta-ci["mean"])<1e-6,f"single-cover paired mean {name} {other}")


def verify_two():
    sources=("verifiable_exec/pri_2cover_study.py","verifiable_exec/pri_compositional.py")
    val=load("pri_2cover_val")
    require(len(val["sha256"])==12,"four files per seed")
    for split in ("val","test"):
        d=load("pri_2cover_"+split)
        require(d["sha256"]==val["sha256"],"two-cover file sets")
        for k,src in zip(("runner_sha256","env_sha256"),sources):
            require(d[k]==val[k],"validation lock "+k)
            check_digest(Path(src),d[k])
        for path,h in d["sha256"].items():
            check_digest(ROOT/"two_cover_models"/path,h)
        kits=bench.kits(split)
        require(d["kit_ids"]==[k.id for k in kits] and d["covers"]==[list(k.covers) for k in kits],"two-cover split")
        require(bench.occlusion_proofs(split)==d["pixel_proofs"],"pixel proofs")
        rows=np.array(d["rows"])
        shape=(3,len(kits),8,4,6)
        require(rows.shape==(np.prod(shape),15),"two-cover dimensions")
        require(np.array_equal(rows[:,:5],np.indices(shape).reshape(5,-1).T),"two-cover IDs")
        for r in rows:
            si,ki,tr,ri,pi,a,b=r[:7].astype(int)
            ret,defects,reopens,locks,travel,repairs,steps,joint=r[7:]
            require(a in range(3) and b in range(3),"invalid work order")
            cfg=bench.REGIMES[d["regimes"][ri]]
            require(locks==(a==bench.LOCK)+(int(b==bench.LOCK)) and travel==int(a==bench.DEFER)+int(b==bench.DEFER),"action counts")
            expected=8.8-defects*cfg[0]-reopens*(cfg[1]+.6)-locks*cfg[2]-travel*.55-repairs*1.4
            require(abs(ret-expected)<1e-7,"two-cover simulator return")
            pair=tuple(bench.DEFER if t==bench.HIDES else bench.EARLY for t in kits[ki].covers)
            require(joint==int((a,b)==pair),"joint order")
    require(set(bench.OPPOSING).isdisjoint(k.covers for k in bench.kits("train")),"held-out combinations leaked")


def verify_online():
    val=load("pri_online_val")
    ind=load("pri_indicator_val")
    for split in ("val","test"):
        d=load("pri_online_"+split)
        require(d["lock"]==val["lock"] and len(d["lock"])==16,"drift lock")
        for name,sha in d["lock"].items():
            check_digest(Path("verifiable_exec")/name if name.endswith(".py") else ROOT/"models"/name,sha)
        streams=2 if split=="val" else 3
        start=84000 if split=="val" else 85000
        keys=set()
        for row in d["rows"]:
            key=tuple(row[k] for k in ("seed_idx","stream","episode","shift","policy"))
            require(key not in keys and key[0] in range(3) and key[1] in range(streams) and -4<=key[2]<24,"drift index")
            keys.add(key)
            require(row["kit"]==start+28*key[1]+key[2]+4,"drift split")
            require(row["n_checks"]==len(row["checks"]) and row["unread"]==sum(r[1]==2 for r in row["checks"]),"missingness counts")
            require(row["verified"]==len(row["labels"]),"label counts")
        require(len(keys)==3*streams*28*5*4,"drift completeness")
        a=load("pri_indicator_"+split)
        require(a["lock"]==ind["lock"] and len(a["lock"])==7,"indicator lock")
        for name,sha in a["lock"].items():
            check_digest(Path("verifiable_exec/pri_indicator_study.py") if name=="source" else ROOT/"indicator_models"/name,sha)
        start,n=(86000,48) if split=="val" else (87000,72)
        require(len(a["rows"])==3*n*4,"indicator count")
        cells=set()
        for si,ki,g,m,f,u,r in a["rows"]:
            cells.add((si,ki,g))
            require(start<=ki<start+n and si in range(3) and np.allclose(np.sum(m,axis=-1),1),"indicator split or channel")
            require(all(len(x)==8 and set(x)<=set(range(3)) for x in (f,u,r)),"indicator reports")
        require(len(cells)==len(a["rows"]),"duplicate indicator row")


def verify_extra():
    val=load("pri_extra_baselines_val")
    for split,n,start in (("val",48,60000),("test",72,70000)):
        d=load("pri_extra_baselines_"+split)
        require(d["files"]==val["files"] and len(d["files"])==18,"extra baseline files")
        require(d["kit_ids"]==list(range(start,start+n)),"extra split")
        for p,meta in d["files"].items():
            check_digest(ROOT/"extra_models"/p,meta["sha256"])
            require(meta["seconds"]>0 and meta["parameters"]>0,"train metadata")
        for regime,pols in d["kit_means"].items():
            require(len(pols)==(9 if regime=="default_cam_on" else 4),"baseline count")
            for label,v in pols.items():
                arr=np.asarray(v)
                require(arr.shape==(3,n,9) and np.isfinite(arr).all(),f"extra means {regime} {label}")


def verify_theory():
    d=load("theory_verification")
    cfg=load("pri_wm_val")["conditions"]
    cases=set()
    for r in d["rows"]:
        cases.add((r["kit"],r["seed"]))
        for regime,expected in zip(d["regimes"],r["values"],strict=True):
            c=cfg[regime];e=c["econ"]
            v=e["c_defect"],e["c_reopen"],e["c_lock"],c["cam_access"]=="on"
            actual=compare(np.array(r["empirical"]),np.array(r["forecast"]),v,r["risk"],c["p_int"],not c["post_close_jolt"])
            require(np.allclose(actual,expected,atol=1e-9),"empirical regret or bound")
    require(cases=={(k,s) for k in range(88000,88072) for s in range(3)},"theory cohorts")


def verify_replay():
    d=load("pri_showcase_replays")
    require([len(c["runs"]) for c in d["cases"]]==[3,2,2,4],"replay count")
    with np.load(ROOT/"pri_showcase_replays.npz") as arrays:
        for ci,c in enumerate(d["cases"]):
            for ri,r in enumerate(c["runs"]):
                pixels=arrays[f"case{ci}_run{ri}"]
                require(pixels.shape==(len(r["actions"]),96,96,3) and len(r["frames"])==len(pixels),"replay lengths")
                for encoded,a in zip(r["frames"],pixels):
                    png=np.array(Image.open(BytesIO(base64.b64decode(encoded))))
                    require(np.array_equal(png,a),"physical replay frame disagrees with archive")
                require(np.allclose(np.sum(r["channel"],axis=-1),1),"replay channel")


def verify_extensions():
    verify_core()
    verify_two()
    verify_online()
    verify_extra()
    verify_theory()
    verify_replay()
    require(make_summary()==load("study_summary"),"table reconstruction")
    manifest=load("release_inventory")
    for path,sha in manifest["sha256"].items():
        check_digest(Path(path),sha)
    print("PASS: frozen and extension weights, three studies, kit/stream pairing, pixel proofs, decision bounds, replays and tables.")
