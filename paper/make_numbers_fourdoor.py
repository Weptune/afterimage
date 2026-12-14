# Executed by paper/make_numbers.py with define, frac, n, rows, EV, ROOT in scope.
import json
from collections import defaultdict
from pathlib import Path

FD = EV / "fourdoor-development"


def parity_image_runs():
    agg = defaultdict(lambda: [0, 0, 0, 0])
    runs = defaultdict(set)
    for d in sorted((FD / "parity_runs").glob("*")):
        name = d.name                                   # f{fold}-{model}[-plabels]-i{seed}
        model = name.split("-", 1)[1].rsplit("-i", 1)[0]
        fold = int(name[1])
        seed = int(name.rsplit("-i", 1)[1])
        by = defaultdict(dict)
        for r in rows(d / "rows.csv.gz"):
            by[(r["readout"], r["pair"], r["kind"])][r["which"]] = (int(r["correct"]), int(r["held"]))
        for (ro, pair, kind), m in by.items():
            ok = m["a"][0] and m["b"][0]
            held = m["a"][1]
            k = (model, ro.split(":")[1], "opp" if kind.startswith("opposite") else "same")
            g = agg[k]
            g[2 * held] += ok
            g[2 * held + 1] += 1
        runs[model].add((fold, seed))
    return agg, runs


agg, runs = parity_image_runs()
src = "docs/evidence/fourdoor-development/parity_runs"
for model, key in (("filter", "Filter"), ("learned", "Learned"), ("unstructured", "Unstr"), ("bayset", "Bayset"),
                   ("unstructured-plabels", "UnstrPlab"), ("bayset-plabels", "BaysetPlab")):
    mem = "none" if model in ("unstructured", "bayset", "unstructured-plabels", "bayset-plabels") else "joint"
    g = agg.get((model, mem, "opp"))
    if g is None:
        continue
    define(f"Par{key}Held", frac(g[2], g[3]), src)
    define(f"Par{key}Seen", frac(g[0], g[1]), src)
    folds = sorted({f for f, _ in runs[model]})
    seeds = sorted({s for _, s in runs[model]})
    define(f"Par{key}Runs", f"{len(runs[model])} runs ({len(folds)} folds, {len(seeds)} initialization{'s' if len(seeds) > 1 else ''})", src)
    gs = agg.get((model, mem, "same"))
    if gs:
        define(f"Par{key}Same", frac(gs[0] + gs[2], gs[1] + gs[3]), src)
for model, key in (("filter", "Filter"), ("learned", "Learned")):
    for mem, mk in (("pairs", "Pairs"), ("marginal", "Marg"), ("parity", "Parity"), ("commit", "Commit")):
        g = agg.get((model, mem, "opp"))
        if g:
            define(f"Par{key}{mk}Held", frac(g[2], g[3]), src)
            define(f"Par{key}{mk}Seen", frac(g[0], g[1]), src)
