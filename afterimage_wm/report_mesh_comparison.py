"""Render audited, seed-specific comparison tables from the saved results."""
import json
from pathlib import Path

DEST = Path(__file__).resolve().parents[1]/"docs/evidence/afterimage-mesh-training"


def main():
    result = json.loads((DEST/"results.json").read_text())
    lines = ["# Width comparison · detailed measurements",""]
    models = result["models"]
    runs = {w:json.loads((DEST/f"train-{w}.json").read_text()) for w in models}
    def table(title, headings, rows):
        lines.extend(["### "+title,"","| "+" | ".join(map(str,headings))+" |","|:---|"+"---:|"*(len(headings)-1)])
        for row in rows:
            assert len(row)==len(headings)
            lines.append("| "+" | ".join(map(str,row))+" |")
        lines.append("")

    names = {w:f"{r['params']:,}" for w,r in runs.items()}
    table("Training budget",["Parameters","Updates","Seconds","Peak MiB","Epoch 1 loss","Epoch 6 loss"],
          [(names[w],r["updates"],r["history"][-1]["elapsed_s"],r["peak_mib"],
            r["history"][0]["loss"],r["history"][-1]["loss"]) for w,r in runs.items()])
    table("Training objective by epoch",["Parameters",1,2,3,4,5,6],
          [[names[w]]+[f"{e['loss']:.4f}" for e in r["history"]] for w,r in runs.items()])
    pct = lambda v:f"{v*100:.2f}%"
    cm = lambda v:f"{v*100:.2f}"
    for split,title in [("test","Held-out imports"),("dev","Development imports")]:
        items={names[w]:r[split] for w,r in models.items()}
        first=next(iter(items.values()))
        pair=first["pair"]
        lines.extend(["## "+title,"",f"{pair['positives']:,} of {pair['cases']:,} action sequences had a ball-to-ball collision. "
                      f"Always predicting a miss gives {pct(1-pair['positives']/pair['cases'])} accuracy.",""])
        table("Any ball-to-ball contact",["Parameters","AP","Precision","Recall","F1","Accuracy","True positives","Predicted","Peak timing MAE (ms)"],
              [[k]+[pct(r["pair"][m]) for m in ("average_precision","precision","recall","f1","accuracy")]+
               [r["pair"]["true_positive"],r["pair"]["predicted"],round(r["pair"]["peak_bin_mae_ms_on_hits"],1)] for k,r in items.items()])
        table("Static contact onset by interval",["Parameters","AP","Precision","Recall","F1"],
              [[k]+[pct(r["static"][m]) for m in ("average_precision","precision","recall","f1")] for k,r in items.items()])
        table("Position error in centimeters",["Parameters","Both bodies ADE","Target final","Target on hit","Target on miss","Target final p90"],
              [[k]+[cm(r[m]) for m in ("ade","target_fde_m","target_on_hit_m","target_on_miss_m","target_p90_m")] for k,r in items.items()])
        table("Both bodies by horizon in centimeters",["Parameters"]+[f"{i*150} ms" for i in range(1,9)],
              [[k]+[cm(v) for v in r["mean_position_m_by_step"]] for k,r in items.items()])
        planners={k:r["planning"] for k,r in items.items()}
        planners["Analytic motion"]=result["analytic_motion"][split]
        table("Robust planning successes",["Parameters","Goals","Top 1","Top 7","Top 16","Top 64","Both at 64","Median rank"],
              [[k,p["cases"]]+[p[str(i)]["robust"] for i in (1,7,16,64)]+
               [f"{p['64']['bothGoals']}/{p['pairs']}",p.get("median_rank","—")] for k,p in planners.items()])
        for world in sorted(first["by_world"]):
            rows=[]
            for k,r in items.items():
                local=r["by_world"][world]
                rows.append([k,pct(local["pair"]["average_precision"]),pct(local["pair"]["f1"]),
                             cm(local["target_fde_m"]),cm(local["target_on_hit_m"]),
                             "/".join(map(str,r["planning"]["64"]["byWorld"][world]))])
            rows.append(["Analytic motion","—","—","—","—","/".join(map(str,planners["Analytic motion"]["64"]["byWorld"][world]))])
            table(world.title(),["Parameters","Pair AP","Pair F1","Target final (cm)","On hit (cm)","Top 64"],rows)
    (DEST/"tables.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()

