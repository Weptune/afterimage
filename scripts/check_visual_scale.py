"""Reconstruct visual and active evaluation metrics directly from archived arrays."""
from pathlib import Path
import argparse
import json
import numpy as np

ROOT = Path("docs/evidence/visual-scale")
VISUAL = ("gru96_1600", "gru352_16", "gru352_160", "gru352_1600", "gru1248_1600",
          "gru2208_1600","match_1600","attention_1600","store_1600","gru96_long",
          "event_full","movie_pixel","movie_full","wide_full","event_scaled",
          "movie_scaled","event_aux","movie_aux","shared_aux","pool_aux","slots_aux","event_paired","pool_paired","pool_common_aux","pool_full","event_joint","pool_joint")


def latch():
    with np.load(ROOT/"labels.npz") as f:
        labels = {k:f[k] for k in f.files}
    with np.load(ROOT/"red-range.npz") as f:
        lo, hi = f["low"], f["high"]
    for seed in range(1,4):
        with np.load(ROOT/f"gru96_1600_{seed}.npz") as first, np.load(ROOT/f"gru96_1600_{seed}_steps3600.npz") as extended:
            assert np.array_equal(first["loss"],extended["loss"][:600])
    result = {}
    for tag in VISUAL:
        runs = []
        for seed in (1,2,3):
            key = (f"gru96_1600_{seed}_steps3600" if tag=="gru96_long" else
                   f"{tag}_{seed}" if tag.split("_")[-1].isdigit() else f"{tag}-{seed}")
            with np.load(ROOT/f"{key}.npz") as f:
                assert len(f["loss"]) == (3600 if tag=="gru96_long" else 600)
                row = dict(parameters=int(f["parameters"]))
                for mode in ("train","dev","paint"):
                    rgb = f[mode]
                    target = labels[mode][:len(rgb)]
                    assert rgb.shape == target.shape and np.isfinite(rgb).all()
                    a = np.arange(len(rgb))%16
                    safe = 1 ^ (a//8) ^ ((a//2)%2)
                    assert np.array_equal(safe,target[:,:,0].argmin(1))
                    red = rgb[:,:,0]
                    pred = red.argmin(1)
                    ok = pred==safe
                    row[mode] = float(ok.mean())
                    if mode=="dev":
                        assert len(rgb)==2048
                        row["groups"] = float(ok.reshape(-1,8,2).all(1).mean())
                        row["left"] = float((pred==0).mean())
                        row["mse"] = (float(f["dev_mse"].mean(dtype=float)) if "dev_mse" in f
                                      else float(((rgb-target)**2).mean(dtype=float)))
                        if "examples" in f:
                            assert np.array_equal(f["examples"][:,[0,1],7,[7,8]],rgb[:16])
                            assert np.array_equal(f["actual"][:,[0,1],7,[7,8],0].argmin(1),safe[:16])
                            row["adjusted"] = float((((red-lo)/(hi-lo)).argmin(1)==safe).mean())
                        if "dev_aux" in f:
                            row["aux"] = float((f["dev_aux"][:,:,0].argmin(1)==safe).mean())
                runs.append(row)
        result[tag] = dict(runs=runs,mean={k:float(np.mean([r[k] for r in runs])) for k in runs[0]})
    return result


def weighted(z):
    # Equal prior over ambiguity and clean. Rows 0 and 2 are two branches.
    x,y,z = z.reshape(3,-1).mean(1)
    return float((x+2*y+z)/4)


def bay():
    summary = {}
    for n in (4,8,16,32):
        with np.load(ROOT/f"codes-{n}.npz") as f:
            true = (f["actual"]==f["panel"][:,None]).all(2)
            displayed = (f["view"]==f["panel"][:,None]).all(2)
            j = f["jam"]
            assert np.array_equal(true.argmax(1),j) and (true.sum(1)==1).all()
            assert np.array_equal(f["view"][:2048],f["view"][4096:])
            assert np.array_equal(f["panel"][:2048],f["panel"][4096:])
            assert (j[:2048]!=j[4096:]).all()
            assert (displayed.sum(1).reshape(3,2048)==np.array([2,1,2])[:,None]).all()
            assert (displayed[np.arange(len(j)),j]).all()
        for tag in ("concat","difference"):
            for top in (False,True):
                rows = []
                for seed in (1,2,3):
                    file = "transfer" if n==32 or top else "bays"
                    prefix = ("old_" if n==32 and not top else "")+str(n)+"_"
                    with np.load(ROOT/f"{file}-{tag}-{seed}.npz") as f:
                        def get(k):
                            return f[prefix+k]
                        assert np.array_equal(j,get("jam"))
                        action = get("value").argmax(1)
                        q = get("query")
                        assert np.array_equal(q,np.where(action==n,-1,action))
                        for k in ("stop","repeat","query"):
                            assert np.array_equal(get(k)[:2048],get(k)[4096:])
                        success = get("learned")==j
                        paid = q>=0
                        ok = success.reshape(3,-1)
                        row = dict(accuracy=weighted(success),paid=weighted(paid),
                                   net=weighted(success-.1*paid),
                                   both=float((ok[0]&ok[2]).mean()),
                                   clean=float(ok[1].mean()),clean_buy=float(paid[2048:4096].mean()),
                                   useful=float((paid[:2048]&displayed[np.arange(2048),q[:2048]]).mean()))
                        for k in ["stop","random","forced","repeat"]+(["old_query","new_query"] if top else []):
                            row[k] = weighted(get(k)==j)
                        rows.append(row)
                key = f"{'top' if top else 'sum'}_{tag}_{n}"
                summary[key] = dict(runs=rows,mean={k:float(np.mean([r[k] for r in rows])) for k in rows[0]})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    result = dict(latch=latch(),bays=bay())
    path = ROOT/"summary.json"
    if args.write:
        path.write_text(json.dumps(result,indent=2)+"\n")
    else:
        assert result==json.loads(path.read_text())
    print("Reconstructed 81 latch fits and 12 active policies, including paired tests and exchanges.")


if __name__=="__main__":
    main()
