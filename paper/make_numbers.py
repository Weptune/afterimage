"""Generate paper/numbers.tex: every numeric macro used in the manuscript, recomputed from archived rows.

    python paper/make_numbers.py

Sources are listed next to each macro in the generated file. A missing source raises an error; no
value is filled in by hand.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "docs" / "evidence"
macros = []


def n(x):
    return f"{x:,}".replace(",", "{,}")


def frac(a, b, pct=True):
    s = f"{n(a)}/{n(b)}"
    if pct and b:
        p = 100 * a / b
        s += f" ({p:.0f}\\%)" if p in (0, 100) or abs(p - round(p)) < 1e-9 else f" ({p:.1f}\\%)"
    return s


def define(name, value, source):
    assert name.isalpha(), name
    macros.append((name, value, source))


def rows(path):
    p = Path(path)
    data = gzip.open(p, "rt").read() if p.suffix == ".gz" else p.read_text()
    return list(csv.DictReader(io.StringIO(data)))


# ----------------------------------------------------------------------------- three doors
def three_door():
    led = json.loads((EV / "ledger" / "expected_runs.json").read_text())
    agg = defaultdict(lambda: [0, 0, 0, 0])
    for r in led:
        if r.get("held_n") is None:
            continue
        g = agg[(r["group"], r["label"])]
        g[0] += r["held_ok"]; g[1] += r["held_n"]; g[2] += r["seen_ok"]; g[3] += r["seen_n"]
    src = "docs/evidence/ledger/expected_runs.json"
    g = agg[("structured-rotation", "structured:joint")]
    define("StructHeld", frac(g[0], g[1]), src); define("StructSeen", frac(g[2], g[3]), src)
    g = agg[("structured-rotation", "structured:marginal")]
    define("StructMargHeld", frac(g[0], g[1]), src)
    g = agg[("structured-learned", "structured:joint")]
    define("LearnedHeld", frac(g[0], g[1]), src)
    g = agg[("structured-learned", "structured:marginal")]
    define("LearnedMargHeld", frac(g[0], g[1]), src)
    g = agg[("unstructured", "unstructured:none")]
    define("UnstrHeld", frac(g[0], g[1]), src); define("UnstrSeen", frac(g[2], g[3]), src)
    g = agg[("equivariant", "equivariant:none")]
    define("EquivHeldPilot", frac(g[0], g[1]), src)
    g = agg[("equivariant-plabels", "equivariant:none")]
    define("EquivPlabHeld", frac(g[0], g[1]), src)
    g = agg[("rgb-decision", "*")]
    define("RGBDecSeen", frac(g[2], g[3]), src)
    g = agg[("rgb-components", "*")]
    define("RGBCompSeen", frac(g[2], g[3]), src); define("RGBCompHeld", frac(g[0], g[1]), src)
    # Symbolic learners from the coverage table recount (raw rows in runs/; counts archived in coverage.md).
    sym = defaultdict(lambda: [0, 0, 0, 0])
    for line in (EV / "ledger" / "coverage.md").read_text().splitlines():
        parts = [x.strip() for x in line.split("|")]
        if len(parts) == 8 and parts[1] in ("v1", "circular"):
            _, src_, model, fold, seeds, seen, held, _ = parts
            s_ok, s_n = map(int, seen.split("/")); h_ok, h_n = map(int, held.split("/"))
            sym[model][0] += s_ok; sym[model][1] += s_n; sym[model][2] += h_ok; sym[model][3] += h_n
            if model == "gru" and fold == "2":
                define("SymGRUSeenFoldTwo", frac(s_ok, s_n), "docs/evidence/ledger/coverage.md")
    s = "docs/evidence/ledger/coverage.md"
    define("SymMLPSeen", frac(sym["mlp"][0], sym["mlp"][1]), s); define("SymMLPHeld", frac(sym["mlp"][2], sym["mlp"][3]), s)
    define("SymGRUSeen", frac(sym["gru"][0], sym["gru"][1]), s); define("SymGRUHeld", frac(sym["gru"][2], sym["gru"][3]), s)
    define("SymTransSeen", frac(sym["transformer"][0], sym["transformer"][1]), s)
    define("SymCircHeld", frac(sym["circular"][2], sym["circular"][3]), s)
    # Component substitution.
    cs = json.loads((EV / "carousel-folds-development" / "component_substitution" / "summary.json").read_text())
    s = "docs/evidence/carousel-folds-development/component_substitution/summary.json"
    for f, name in ((0, "Zero"), (1, "One"), (2, "Two")):
        d = cs[f"fold{f}"]
        define(f"CSFold{name}", frac(d["substitution"]["0000"], d["held_decisive_episodes"]), s)
        define(f"CSNativeFold{name}", frac(d["native_ok"], d["held_decisive_episodes"]), s)
    define("CSFoldZeroFix", frac(cs["fold0"]["substitution"]["0010"], cs["fold0"]["held_decisive_episodes"]), s)
    # Transition projection.
    tp = rows(EV / "carousel-folds-development" / "transition_projection" / "rows.csv")
    s = "docs/evidence/carousel-folds-development/transition_projection/rows.csv"
    by = defaultdict(lambda: [0, 0])
    for r in tp:
        if r["readout"] == "marginal" and r["split"] == "held":
            by[r["variant"]][0] += int(r["pairs_ok"]); by[r["variant"]][1] += int(r["pairs"])
    define("ClassavgMargHeld", frac(*by["classavg"]), s)
    lo = min(by[f"noise_{i}"][0] for i in range(3)); hi = max(by[f"noise_{i}"][0] for i in range(3))
    define("NoiseMargHeld", f"{n(lo)}--{n(hi)}/{n(by['noise_0'][1])}", s)
    # Pixel world model diagnosis.
    wm = json.loads((EV / "carousel-folds-development" / "world_model" / "diagnostics.json").read_text())
    s = "docs/evidence/carousel-folds-development/world_model/diagnostics.json"
    define("WMBayTwo", n(wm["choices"]["2"]), s)
    define("WMEpisodes", n(wm["episodes"]), s)
    define("WMCorrect", frac(wm["episodes_correct"], wm["episodes"]), s)
    define("WMMaxMargin", f"{wm['max_margin']:.0f}", s)
    # Timing v2: does any count change?
    tv = (EV / "carousel-timing-v2" / "table.md").read_text()
    define("TimingVTwoRows", str(sum(1 for l in tv.splitlines() if l.startswith("| ") and "/" in l)), "docs/evidence/carousel-timing-v2/table.md")


def main():
    three_door()
    for extra in sorted((ROOT / "paper").glob("make_numbers_*.py")):
        ns = {"define": define, "frac": frac, "n": n, "rows": rows, "EV": EV, "ROOT": ROOT}
        exec(compile(extra.read_text(), str(extra), "exec"), ns)
    out = ["% Generated by paper/make_numbers.py from archived evidence. Do not edit by hand."]
    for name, value, source in macros:
        out.append(f"\\newcommand{{\\{name}}}{{{value}}}% {source}")
    (ROOT / "paper" / "numbers.tex").write_text("\n".join(out) + "\n")
    print(f"{len(macros)} macros")


if __name__ == "__main__":
    main()
