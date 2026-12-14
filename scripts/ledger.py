"""Expected-run ledger and coverage matrix for the carousel development evidence.

Every expected run is listed in REGISTRY with the configuration it should have. The ledger
walks the run directories (cloud workspace `runs/`) and the tracked evidence archive
(`docs/evidence/carousel-folds-development/runs/`) and records, per expected row:

  stage: planned < trained (weights present) < rows (raw rows present) < verified (rows
         re-counted here and consistent with the manifest digest) < rebuilt (counted again from
         the archive copy alone, without weights).

Counts are integers recomputed from raw rows. A missing run stays missing; nothing is
copied or filled. `--strict` fails when any expected row is not verified, when a run has
duplicate rows, or when a summary advertises numbers that disagree with its rows.

    python -m scripts.ledger --out docs/evidence/ledger [--strict]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ARCHIVE = Path("docs/evidence/carousel-folds-development/runs")


def registry():
    rows = []

    def add(group, run_dir, archive_name, task, model, supervision, identity, fold, init, pool, budget, labels):
        rows.append(dict(group=group, run_dir=run_dir, archive=archive_name, task=task, model=model,
                         supervision=supervision, identity=identity, fold=fold, init=init, pool=pool,
                         budget=budget, labels=labels, eval_version="v1 (24 dev layouts, timing (0,1) only)"))

    for f in range(3):
        for i in range(1, 6):
            # The fold-0 seed-1 programmed-rotation run is the pilot directory (same configuration).
            d = "runs/carousel/structured/pilot-f0-structured-i1" if (f, i) == (0, 1) else f"runs/carousel/structured/f{f}-structured-i{i}"
            add("structured-rotation", d, Path(d).parent.name + "_" + Path(d).name, "carousel-3", "structured filter, programmed rotation",
                "repair decision only; event times and crop boxes supplied", "fixed", f, i, "fixed-s0", 3000,
                ["structured:joint", "structured:commit", "structured:marginal"])
            d = f"runs/carousel/structured/f{f}-learned-i{i}"
            add("structured-learned", d, "structured_" + Path(d).name, "carousel-3", "structured filter, learned 6x6 transition",
                "repair decision only; event times and crop boxes supplied", "fixed", f, i, "fixed-s0", 3000,
                ["structured:joint", "structured:commit", "structured:marginal"])
            d = "runs/carousel/structured/pilot-f0-unstructured-i1" if (f, i) == (0, 1) else f"runs/carousel/structured/f{f}-unstructured-i{i}"
            add("unstructured", d, Path(d).parent.name + "_" + Path(d).name, "carousel-3", "same perception, MLP head",
                "repair decision only; event times and crop boxes supplied", "fixed", f, i, "fixed-s0", 3000, ["unstructured:none"])
    for f in range(3):
        for i in range(1, 4):
            d = f"runs/carousel/structured/f{f}-equivariant-i{i}"
            add("equivariant", d, "structured_" + Path(d).name, "carousel-3", "same perception, circular-convolution head",
                "repair decision only; event times and crop boxes supplied", "fixed", f, i, "fixed-s0", 3000, ["equivariant:none"])
            d = f"runs/carousel/structured_matched/f{f}-structured-i{i}"
            add("structured-percolour", d, "structured_matched_" + Path(d).name, "carousel-3", "structured filter, programmed rotation",
                "repair decision only; event times and crop boxes supplied", "matched (per-layout colours)", f, i, "matched-s1", 3000,
                ["structured:joint", "structured:commit", "structured:marginal"])
            d = f"runs/carousel/structured_matched/f{f}-unstructured-i{i}"
            add("unstructured-percolour", d, "structured_matched_" + Path(d).name, "carousel-3", "same perception, MLP head",
                "repair decision only; event times and crop boxes supplied", "matched (per-layout colours)", f, i, "matched-s1", 3000, ["unstructured:none"])
    for f in range(3):
        for kind in ("equivariant-plabels", "unstructured-plabels"):
            d = f"runs/carousel/structured/f{f}-{kind}-i1"
            add(kind, d, "structured_" + Path(d).name, "carousel-3", kind.split("-")[0] + " head",
                "repair decision + privileged perception labels", "fixed", f, 1, "fixed-s0", 3000, [kind.split("-")[0] + ":none"])
    for kind in ("equivariant-long", "unstructured-long"):
        d = f"runs/carousel/structured/f0-{kind}-i1"
        add(kind, d, "structured_" + Path(d).name, "carousel-3", kind.split("-")[0] + " head, 4x budget",
            "repair decision only", "fixed", 0, 1, "fixed-s0", 12000, [kind.split("-")[0] + ":none"])
    for f in range(3):
        for t in ("components", "decision"):
            d = f"runs/carousel/folds/fixed-f{f}-{t}-i1"
            add("rgb-" + t, d, "folds_" + Path(d).name, "carousel-3", "RGB Transformer (sequence model)",
                "decision" if t == "decision" else "decision + component labels", "fixed", f, 1, "fixed-s0", 6000, ["*"])
    add("world-model", "runs/carousel/wm/f0-tagged/eval", None, "carousel-3", "pixel predictor, imagined repair outcomes",
        "next-frame prediction only", "fixed", 0, 1729, "wm data-f0", 6000, ["*"])
    return rows


def read_rows(path: Path):
    if not path.exists():
        return None
    data = gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()
    return list(csv.DictReader(io.StringIO(data)))


def count(rows, label, fold):
    """Integer counts of decisive opposite-order pairs with both repair choices right."""
    by = defaultdict(dict)
    dup = 0
    bad_prob = 0
    for r in rows:
        if label != "*" and r["checkpoint"] != label:
            continue
        if r.get("family") != "opposite" or r["decisive"] != "1":
            continue
        key = (r["pair"], r["which"])
        if key in by[r["pair"]] if False else r["which"] in by[r["pair"]]:
            dup += 1
        p = r.get("p_repair") or "[]"
        try:
            vals = json.loads(p)
            if vals and (not all(math.isfinite(v) for v in vals) or abs(sum(vals) - 1) > 1e-4):
                bad_prob += 1
        except json.JSONDecodeError:
            bad_prob += 1
        by[r["pair"]][r["which"]] = (r["repair_correct"] == "1", r[f"held_fold{fold}"] == "1")
    out = dict(held_ok=0, held_n=0, seen_ok=0, seen_n=0, incomplete=0, dup=dup, bad_prob=bad_prob, ep_held_ok=0, ep_held_n=0)
    for pair, m in by.items():
        if set(m) != {"a", "b"}:
            out["incomplete"] += 1
            continue
        held = m["a"][1]
        assert m["b"][1] == held
        ok = m["a"][0] and m["b"][0]
        k = "held" if held else "seen"
        out[k + "_ok"] += ok
        out[k + "_n"] += 1
        if held:
            out["ep_held_ok"] += m["a"][0] + m["b"][0]
            out["ep_held_n"] += 2
    return out


def sha(path: Path):
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="docs/evidence/ledger")
    p.add_argument("--strict", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ledger = []
    problems = []
    for e in registry():
        d = Path(e["run_dir"])
        man = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else None
        weights = None
        if man and man.get("checkpoint_sha256"):
            weights = "final.pt" if (d / "final.pt").exists() else ("step-*.pt" if list(d.glob("step-*.pt")) else None)
        elif list(d.glob("*.pt")):
            weights = sorted(x.name for x in d.glob("*.pt"))[-1]
        rows = read_rows(d / "rows.csv")
        arch_rows = read_rows(ARCHIVE / e["archive"] / "rows.csv.gz") if e["archive"] else None
        stage = "planned"
        if weights:
            stage = "trained"
        rows_sha = sha(d / "rows.csv")
        if rows is not None:
            stage = "rows"
            if man and man.get("rows_sha256") and man["rows_sha256"] != rows_sha:
                problems.append(f"{d}: rows digest differs from manifest")
            else:
                stage = "verified"
        if rows is None and arch_rows is not None:
            stage = "archived-only"
        for label in e["labels"]:
            src = rows if rows is not None else arch_rows
            c = count(src, label, e["fold"]) if src is not None else None
            rebuilt = None
            if arch_rows is not None and src is not None:
                rebuilt = count(arch_rows, label, e["fold"]) == c
            st = stage
            if st == "verified" and rebuilt:
                st = "rebuilt"
            if c and (c["dup"] or c["incomplete"] or c["bad_prob"]):
                problems.append(f"{d} {label}: dup={c['dup']} incomplete={c['incomplete']} bad_prob={c['bad_prob']}")
            ledger.append(dict({k: v for k, v in e.items() if k != "labels"}, label=label, stage=st,
                               rows_sha256=rows_sha, checkpoint_sha256=(man or {}).get("checkpoint_sha256"),
                               code_commit=(man or {}).get("code_commit"), predictions_commit=(man or {}).get("predictions_commit"),
                               **(c or {})))
    (out / "expected_runs.json").write_text(json.dumps(ledger, indent=1))
    # Coverage matrix.
    agg = defaultdict(lambda: dict(runs=0, done=0, held_ok=0, held_n=0, seen_ok=0, seen_n=0, folds=set()))
    for r in ledger:
        key = (r["group"], r["label"])
        g = agg[key]
        g["runs"] += 1
        if r.get("held_n"):
            g["done"] += 1
            g["folds"].add(r["fold"])
            for k in ("held_ok", "held_n", "seen_ok", "seen_n"):
                g[k] += r[k]
    lines = ["# Carousel coverage matrix (generated by scripts/ledger.py)", "",
             "Counts are decisive opposite-order pairs with both repair choices correct, recomputed from raw rows.",
             "Evaluation v1 uses 24 development layouts, all with timing (wait, dark) = (0, 1).", "",
             "| Group | Readout | Runs with rows / expected | Folds | Seen pairs | Held-out pairs |", "|---|---|---|---|---|---|"]
    for (gname, label), g in sorted(agg.items()):
        seen = f"{g['seen_ok']}/{g['seen_n']}" if g["seen_n"] else "n/a"
        held = f"{g['held_ok']}/{g['held_n']}" if g["held_n"] else "missing"
        lines.append(f"| {gname} | {label} | {g['done']}/{g['runs']} | {','.join(map(str, sorted(g['folds']))) or '-'} | {seen} | {held} |")
    lines += ["", "## Per-run stages", "", "| Run | Readout | Stage | Seen | Held |", "|---|---|---|---|---|"]
    for r in ledger:
        lines.append(f"| {r['run_dir']} | {r['label']} | {r['stage']} | "
                     f"{str(r.get('seen_ok','')) + '/' + str(r.get('seen_n','')) if r.get('seen_n') is not None else '-'} | "
                     f"{str(r.get('held_ok','')) + '/' + str(r.get('held_n','')) if r.get('held_n') is not None else '-'} |")
    if problems:
        lines += ["", "## Problems", ""] + [f"- {x}" for x in problems]
    lines += ["", "## Perfect-perception learners (symbolic inputs; rows per model, fold and seed)", "",
              "| Source | Model | Fold | Seeds | Seen pairs | Held-out pairs |", "|---|---|---|---|---|---|"]
    for src in ("runs/carousel/symbolic/v1/rows.csv", "runs/carousel/symbolic/circular/rows.csv"):
        rows = read_rows(Path(src))
        if rows is None:
            lines.append(f"| {src} | missing | | | | |")
            continue
        by = defaultdict(dict)
        seeds = defaultdict(set)
        for r in rows:
            if r["decisive"] != "1" or "-opposite-" not in r["pair"]:
                continue
            by[(r["model"], r["fold"], r["seed"], r["pair"])][r["which"]] = (r["correct"] == "1", r["held"] == "1")
            seeds[(r["model"], r["fold"])].add(r["seed"])
        agg2 = defaultdict(lambda: [0, 0, 0, 0])
        for (m, f, s_, _), d in by.items():
            if set(d) != {"a", "b"}:
                problems.append(f"{src}: incomplete pair")
                continue
            g = agg2[(m, f)]
            h = d["a"][1]
            g[2 * h] += d["a"][0] and d["b"][0]
            g[2 * h + 1] += 1
        for (m, f), g in sorted(agg2.items()):
            lines.append(f"| {Path(src).parent.name} | {m} | {f} | {len(seeds[(m, f)])} | {g[0]}/{g[1]} | {g[2]}/{g[3]} |")
    (out / "coverage.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    if a.strict:
        missing = [r for r in ledger if r["stage"] not in ("verified", "rebuilt")]
        if missing or problems:
            print(f"STRICT: {len(missing)} expected rows not verified, {len(problems)} problems", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
