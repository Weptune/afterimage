"""Collect the latch access, decision-audit and supervised results and the carousel reference
into compact evidence files and Markdown tables.

Reads run outputs under runs/ and writes to an evidence folder:
  latch_access_summary.json        mean and per-seed test accuracy for every reader and backbone
  latch_composition_summary.json   readers that test the retrieval/composition explanation
  latch_decision_audit.csv         one row per development episode, every scoring variant
  latch_supervised_rows.csv        one row per episode for every supervised run
  latch_supervised_summary.json    per-run summaries
  carousel_*                       reference summary, symbolic rows, rendered pair rows
  tables.md                        the Markdown tables quoted in the README
"""

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

TARGETS = ("safe_bay", "lamp", "fault_bay", "recorder_color", "final_left_color")


def pct(x):
    return f"{100 * x:.1f}"


def seeds(runs):
    xs = [r["test"] for r in runs]
    return f"{pct(np.mean(xs))} ({', '.join(pct(x) for x in xs)})"


def access_tables(access):
    lines, summary = [], {}
    for backbone in [k for k in access if k not in ("meta", "parity_diagnostic")]:
        lines += [f"\n**{backbone}**\n", "| Reader | " + " | ".join(TARGETS) + " |", "|---|" + "---:|" * len(TARGETS)]
        for kind in ("summary", "history", "marked", "aligned"):
            cells = []
            for t in TARGETS:
                runs = access[backbone][f"{kind}/{t}"]
                cells.append(seeds(runs))
                summary[f"{backbone}/{kind}/{t}"] = [r["test"] for r in runs]
            lines.append(f"| {kind} | " + " | ".join(cells) + " |")
        rule = access[backbone]["rule_from_aligned_components"]
        summary[f"{backbone}/rule_from_aligned_components"] = rule
        lines.append(f"\nHand rule applied to three aligned component readers: {', '.join(pct(x) for x in rule)}")
        if "supervision_curve_safe_bay" in access[backbone]:
            curve = access[backbone]["supervision_curve_safe_bay"]
            summary[f"{backbone}/supervision_curve_safe_bay"] = curve
            lines.append("\nSafe-bay accuracy against number of training layouts (16 episodes each):\n")
            lines += ["| Layouts | history | aligned |", "|---:|---:|---:|"]
            for n, v in curve.items():
                lines.append(f"| {n} | {pct(np.mean(v['history']))} | {pct(np.mean(v['aligned']))} |")
    summary["parity_diagnostic"] = access["parity_diagnostic"]
    lines.append(f"\nReader sanity check, XOR of two bits among 30 noise dimensions: test {pct(access['parity_diagnostic']['test'])}")
    return "\n".join(lines), summary


def composition_table(comp):
    names = {"history": "history reader, safe-bay label only, 3,000 updates",
             "history_long": "history reader, safe-bay label only, 30,000 updates",
             "history_aux": "history reader, safe bay + fault + recorder + left colour labels",
             "aligned": "MLP on the three correct latents (privileged timing)",
             "symbolic": "MLP on true one-hot components",
             "symbolic_noisy": "MLP on true one-hot components + 200 noise dimensions"}
    lines = ["| Reader | Safe bay, test (3 reader seeds) | Train |", "|---|---:|---:|"]
    out = {}
    for k, label in names.items():
        if k in comp:
            out[k] = dict(test=[r["test"] for r in comp[k]], train=[r["train"] for r in comp[k]])
            lines.append(f"| {label} | {seeds(comp[k])} | {pct(np.mean(out[k]['train']))} |")
    out["rule_on_true_components"] = comp.get("rule_on_true_components")
    return "\n".join(lines), out


def audit_csv(audit, path):
    rows = audit["rows"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    lines = ["| Scoring variant | Correct | Chose left |", "|---|---:|---:|"]
    for k, v in audit["summary"].items():
        if isinstance(v, dict) and "correct" in v:
            lines.append(f"| {k} | {pct(v['correct'])} | {pct(v['chose_left'])} |")
    return "\n".join(lines)


def supervised(runs_dir, path):
    keep = ("id", "layout", "case", "safe_bay", "p_right", "chosen_bay", "correct", "lamp_correct")
    summaries, rows_out = {}, []
    for d in sorted(p for p in runs_dir.iterdir() if (p / "eval.json").exists()):
        e = json.loads((d / "eval.json").read_text())
        meta = json.loads((d / "training.json").read_text())["meta"] if (d / "training.json").exists() else {}
        summaries[d.name] = dict(summary=e["summary"], meta=meta)
        for r in e["rows"]:
            rows_out.append(dict(run=d.name, **{k: r[k] for k in keep}))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", *keep])
        w.writeheader()
        w.writerows(rows_out)
    lines = ["| Run | Safe choice | All four cases right | Fixed-early pairs reversed | Fixed-late pairs reversed | Lamp | Wall time |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in summaries.items():
        x = s["summary"]
        lines.append(f"| {name} | {pct(x['safe_choice'])} | {x['all_four'][0]}/{x['all_four'][1]} | "
                     f"{x['fixed_early']['reversed']}/{x['fixed_early']['pairs']} | {x['fixed_late']['reversed']}/{x['fixed_late']['pairs']} | "
                     f"{pct(x['lamp'])} | {s['meta'].get('wall_seconds', 0) / 60:.0f} min |")
    return "\n".join(lines), summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    parts = []
    acc = args.runs / "latch/access/access.json"
    if acc.exists():
        text, summ = access_tables(json.loads(acc.read_text()))
        (args.out / "latch_access_summary.json").write_text(json.dumps(summ, indent=1))
        parts += ["## Information access readers (test accuracy %, mean and three reader seeds)", text]
    comp = args.runs / "latch/access/composition.json"
    if comp.exists():
        text, summ = composition_table(json.loads(comp.read_text()))
        (args.out / "latch_composition_summary.json").write_text(json.dumps(summ, indent=1))
        parts += ["## Retrieval versus composition (trained backbone)", text]
    aud = args.runs / "latch/decision_audit.json"
    if aud.exists():
        parts += ["## Decision audit", audit_csv(json.loads(aud.read_text()), args.out / "latch_decision_audit.csv")]
    sup = args.runs / "latch/supervised"
    if sup.exists():
        text, summ = supervised(sup, args.out / "latch_supervised_rows.csv")
        (args.out / "latch_supervised_summary.json").write_text(json.dumps(summ, indent=1))
        parts += ["## Supervised RGB sequence classifiers (768 development episodes each)", text]
    rec = args.runs / "latch/access/random_reconcile.json"
    if rec.exists():
        r = json.loads(rec.read_text())
        shutil.copy(rec, args.out / "latch_random_reconcile.json")
        cols = [f"{f}/{m}" for f in ("fault", "recorder", "left_colour") for m in ("ridge", "mlp")]
        lines = ["| Network | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
        for name, v in r.items():
            lines.append(f"| {name} | " + " | ".join(pct(v[c]) for c in cols) + " |")
        parts += ["## Single-frame facts from trained and random networks (same features, two probes)", "\n".join(lines)]
    diag = args.runs / "latch/access/composition_diag.json"
    if diag.exists():
        d = json.loads(diag.read_text())
        shutil.copy(diag, args.out / "latch_composition_diag.json")
        lines = ["| Reader | safe | fault | recorder | left colour |", "|---|---:|---:|---:|---:|"]
        for name, v in d.items():
            last = v["test_curve"][-1]
            lines.append(f"| jointly supervised history reader, {name} | " + " | ".join(pct(last[k]) for k in ("safe", "fault", "rec", "left")) + " |")
        parts += ["## Jointly supervised history readers (test, final checkpoint)", "\n".join(lines)]
    inter = args.runs / "latch/interventions/interventions_summary.json"
    if inter.exists():
        d = json.loads(inter.read_text())
        shutil.copy(inter, args.out / "latch_interventions_summary.json")
        shutil.copy(inter.parent / "intervention_rows.csv", args.out / "latch_intervention_rows.csv")
        levels = ("input", "stored_l0", "span_l0", "final_l0", "stored_l1")
        lines = ["| Model | Factor | n | " + " | ".join(levels) + " | lamp answer flips (input) |",
                 "|---|---|---:|" + "---:|" * (len(levels) + 1)]
        for model, fs in d.items():
            for factor, v in fs.items():
                lines.append(f"| {model} | {factor} | {v['n']} | " + " | ".join(pct(v[f'{l}_flip']) for l in levels) +
                             f" | {pct(v['input_lamp_flip'])} |")
        parts += ["## Interventions: percentage of safe-bay answers that flip", "\n".join(lines)]
    ref = args.runs / "carousel/reference"
    for name in ("carousel_reference_summary.json", "carousel_symbolic_rows.csv", "carousel_pair_rows.csv"):
        if (ref / name).exists():
            shutil.copy(ref / name, args.out / name)
    for name in ("carousel_opening.png", "carousel_pair_replay.mp4", "carousel_pair_trace.json"):
        src = args.runs / "carousel/replay" / name
        if src.exists():
            shutil.copy(src, args.out / name)
    csup = args.runs / "carousel/supervised"
    if csup.exists():
        lines, summ = [], {}
        for d in sorted(p for p in csup.iterdir() if (p / "eval.json").exists()):
            e = json.loads((d / "eval.json").read_text())
            summ[d.name] = e["summary"]
        if summ:
            keys = sorted({k for s in summ.values() for k in s})
            lines = ["| Measure | " + " | ".join(summ) + " |", "|---|" + "---:|" * len(summ)]
            for k in keys:
                lines.append(f"| {k} | " + " | ".join(f"{pct(s[k][0])} (n={s[k][1]})" if k in s else "" for s in summ.values()) + " |")
            (args.out / "carousel_supervised_summary.json").write_text(json.dumps(summ, indent=1))
            parts += ["## Carousel learners (development layouts)", "\n".join(lines)]
    cur = args.runs / "latch/curriculum"
    if cur.exists():
        summ, rows_out = {}, []
        for d in sorted(p for p in cur.iterdir() if (p / "eval.json").exists()):
            e = json.loads((d / "eval.json").read_text())
            meta = json.loads((d / "training.json").read_text())["meta"]
            summ[d.name] = dict(summary=e["summary"], meta=meta)
            rows_out += [dict(run=d.name, **{k: r[k] for k in ("id", "layout", "fault_bay", "left_at_fault", "swap", "lamp",
                                                                 "safe_bay", "p_right", "chosen_bay", "correct")}) for r in e["rows"]]
        (args.out / "latch_curriculum_summary.json").write_text(json.dumps(summ, indent=1))
        with open(args.out / "latch_curriculum_rows.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
        lines = ["| Run | Safe choice | Groups | Wall time |", "|---|---:|---:|---:|"]
        for name, v in summ.items():
            x = v["summary"]
            lines.append(f"| {name} | {pct(x['safe_choice'])} | {x['all_four'][0]}/{x['all_four'][1]} | {v['meta']['wall_seconds'] / 60:.0f} min |")
        parts += ["## Decision-label curricula", "\n".join(lines)]
    (args.out / "tables.md").write_text("\n\n".join(parts) + "\n")
    print((args.out / "tables.md").read_text())


if __name__ == "__main__":
    main()
