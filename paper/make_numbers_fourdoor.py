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

# Learned movement law: mass on same-parity arrangements.
law = json.loads((FD / "learned_law.json").read_text())
vals = [v["same_parity_mass_mean"] for v in law.values()]
define("LearnedLawMass", f"{min(vals):.3f}--{max(vals):.3f}" if len(vals) > 1 else f"{vals[0]:.3f}",
       "docs/evidence/fourdoor-development/learned_law.json")
define("LearnedLawRuns", str(len(vals)), "docs/evidence/fourdoor-development/learned_law.json")

# Shift evaluation.
shift = {}
for line in (FD / "shift" / "table.md").read_text().splitlines()[2:]:
    c = [x.strip() for x in line.split("|")[1:-1]]
    s_ok, s_n = map(int, c[1].split("/")); h_ok, h_n = map(int, c[2].split("/"))
    shift[c[0]] = (s_ok + h_ok, s_n + h_n)
for cond, key in (("base", "Base"), ("palette", "Palette"), ("cover30", "Cover"), ("yaw3", "YawThree"), ("yaw6", "YawSix")):
    define(f"Shift{key}", frac(*shift[cond]), "docs/evidence/fourdoor-development/shift/table.md")
stage = json.loads((FD / "shift" / "perception_by_stage.json").read_text())
define("ShiftYawPhotoBay", f"{100 * stage['yaw3']['photo_bay']:.0f}\\%", "docs/evidence/fourdoor-development/shift/perception_by_stage.json")
define("ShiftYawPhotoId", f"{100 * stage['yaw3']['photo_id']:.0f}\\%", "docs/evidence/fourdoor-development/shift/perception_by_stage.json")

# Interventions on the filters' belief before the first photograph.
iv = defaultdict(lambda: [0, 0, 0, 0])
iv_runs = set()
for r in rows(FD / "interventions" / "rows.csv"):
    g = iv[r["edit"]]
    g[0] += int(r["to_donor"]); g[1] += int(r["unchanged"]); g[2] += int(r["correct"]); g[3] += int(r["recipients"])
    iv_runs.add(r["run"])
labels = dict(identity="none (identity patch)", same_parity_donor="$q$ from a same-parity donor", swap_parity="$q$ from the opposite-parity donor",
              flip_q="$q \\to 1-q$", orth_noise="random, same size, $q$ unchanged", swap_full="whole belief from the donor",
              pairs_only="project onto pairwise tables")
body = ["\\begin{tabular}{lrrr}\\toprule", "Edit & Recipients & Moved to the other answer & Unchanged\\\\\\midrule"]
for k in ("identity", "same_parity_donor", "swap_parity", "flip_q", "orth_noise", "swap_full", "pairs_only"):
    g = iv[k]
    body.append(f"{labels[k]} & {n(g[3])} & {n(g[0])} & {n(g[1])}\\\\")
body.append("\\bottomrule\\end{tabular}")
define("InterventionTable", "\n".join(body), "docs/evidence/fourdoor-development/interventions/rows.csv")
g = iv["orth_noise"]
define("OrthChanged", f"{100 * (g[3] - g[1]) / g[3]:.0f}\\%", "docs/evidence/fourdoor-development/interventions/rows.csv")
define("InterventionRuns", str(len(iv_runs)), "docs/evidence/fourdoor-development/interventions/rows.csv")

# Assistance ladder, learned event times.
for key, d in (("Supplied", "f0-supplied-i1"), ("Learned", "f0-learned-i1")):
    s_ = json.loads((FD / "time_runs" / d / "summary.json").read_text())
    pre = "supplied" if key == "Supplied" else "learned"
    held = [s_[f"{pre}:joint {k} held"] for k in ("opposite", "opposite_minimal")]
    seen = [s_[f"{pre}:joint {k} seen"] for k in ("opposite", "opposite_minimal")]
    define(f"Time{key}Held", frac(sum(x["pairs_ok"] for x in held), sum(x["pairs"] for x in held)), f"docs/evidence/fourdoor-development/time_runs/{d}")
    define(f"Time{key}Seen", frac(sum(x["pairs_ok"] for x in seen), sum(x["pairs"] for x in seen)), f"docs/evidence/fourdoor-development/time_runs/{d}")
    if key == "Learned":
        w = s_["weight_on_true_event_frame"]
        define("TimeLearnedWeight", f"{min(w.values()):.2f}--{max(w.values()):.2f}", f"docs/evidence/fourdoor-development/time_runs/{d}")

# Noisy parity learners.
def noisy(name):
    agg = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows(FD / name / "rows.csv.gz"):
        if r["test"] != "in_dist":
            continue
        for k in ((r["model"], r["subset"], r["r1"]), (r["model"], r["subset"], "all")):
            g = agg[k]
            g[0] += int(r["correct"]); g[1] += int(r["n"]); g[2] += int(r["chose_cue2"]); g[3] += int(r["exact_correct"])
    return agg


na = noisy("noisy_lamp")
accs = [na[(m, "all", "all")][0] / na[(m, "all", "all")][1] for m in ("gru", "mlp", "sign", "scalar")]
define("NoisyArrRange", f"{100 * min(accs):.1f}--{100 * max(accs):.1f}\\%", "docs/evidence/fourdoor-development/noisy_lamp")
npl = noisy("noisy_parity_lamp")
src = "docs/evidence/fourdoor-development/noisy_parity_lamp"
for m, key in (("gru", "GRU"), ("mlp", "MLP"), ("scalar", "Scalar"), ("sign", "Bit")):
    g = npl[(m, "all", "all")]; define(f"Noisy{key}All", f"{100 * g[0] / g[1]:.1f}\\%", src)
    g = npl[(m, "conflict", "all")]; define(f"Noisy{key}Conflict", f"{100 * g[0] / g[1]:.1f}\\%", src)
    g = npl[(m, "conflict", "0.6")]; define(f"Noisy{key}Reverse", f"{100 * g[2] / g[1]:.1f}\\%", src)
    g = npl[(m, "conflict", "0.9")]; define(f"Noisy{key}Hold", f"{100 * (1 - g[2] / g[1]):.1f}\\%", src)
g = npl[("gru", "all", "all")]; define("NoisyExactAll", f"{100 * g[3] / g[1]:.1f}\\%", src)
g = npl[("gru", "conflict", "all")]; define("NoisyExactConflict", f"{100 * g[3] / g[1]:.1f}\\%", src)
define("NoisyEpisodes", n(npl[("gru", "all", "all")][1] // 5), src)

# Noisy parity, numeric reliability (privileged parity tokens): held-out reliabilities.
nn_ = defaultdict(lambda: [0, 0, 0])
for r in rows(FD / "noisy_parity_numeric" / "rows.csv.gz"):
    if r["subset"] != "conflict":
        continue
    g = nn_[(r["model"], r["test"])]
    g[0] += int(r["correct"]); g[1] += int(r["n"]); g[2] += int(r["chose_cue2"])
src = "docs/evidence/fourdoor-development/noisy_parity_numeric"
for test, key in (("r1=0.55", "FiftyFive"), ("r1=0.7", "Seventy"), ("r1=0.8", "Eighty"), ("r1=0.95", "NinetyFive")):
    g = nn_[("gru", test)]
    define(f"NumGRURev{key}", f"{100 * g[2] / g[1]:.0f}\\%", src)
g = nn_[("mlp", "in_dist")]
define("NumMLPConflict", f"{100 * g[0] / g[1]:.0f}\\%", src)
