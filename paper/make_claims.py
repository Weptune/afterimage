"""Claim-to-evidence ledger: one row per material number in the manuscript.

Every numeric macro in paper/numbers.tex appears here with its status, source, supervision, command
and caveat. Theory claims (enumeration) are listed separately. Writes docs/CLAIMS_LEDGER.md and .csv.

    python paper/make_claims.py
"""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CMD = dict(
    ledger="python -m scripts.ledger --out docs/evidence/ledger",
    cs="python -m scripts.carousel_component_substitution ...",
    tp="python -m scripts.carousel_transition_projection ...",
    wm="python -m scripts.carousel_wm_diagnostics ...",
    tv2="python -m scripts.carousel_timing_v2 ... && python -m scripts.report_timing_v2",
    par="bash jobs/run_queue.sh jobs/fourdoor_parity_images.txt",
    shift="python -m scripts.fourdoor_shift_eval --runs runs/fourdoor/parity/f?-filter-i1 ...",
    law="python -m scripts.fourdoor_learned_law ...",
    iv="python -m scripts.fourdoor_interventions --runs ...",
    time="bash jobs/learned_time.sh",
    noisy="bash jobs/noisy2.sh (parity tokens); jobs/token_learners.sh (arrangement tokens)",
    active="bash jobs/active2.sh",
    sym="python -m scripts.fourdoor_symbolic --task parity ...",
)

# prefix -> (claim family, supervision, command key, caveat)
RULES = [
    (r"^(Struct|Learned|Unstr|Equiv|RGB)", ("Three-door carousel, learned models", "decision only unless 'Plab'/'Comp' (privileged labels)", "ledger",
                                            "Development layouts (24); folds share one task structure.")),
    (r"^Sym", ("Three-door perfect-perception learners", "exact event tokens; decision only", "ledger", "Symbolic inputs, not pixels.")),
    (r"^CS", ("Three-door common-solver test", "component labels (privileged) in training", "cs", "Recomposition uses a programmed rule.")),
    (r"^(Classavg|Noise)", ("Learned-transition marginal readout", "decision only", "tp", "Intervention on frozen matrices.")),
    (r"^WM", ("Pixel world model diagnosis", "next-frame prediction", "wm", "One fold, one seed (1729).")),
    (r"^TimingVTwo", ("Evaluation v2 crossed timing", "as in source runs", "tv2", "Rescoring only.")),
    (r"^Par", ("Four-door parity, image models", "decision only; event times and crop boxes supplied; 'Plab' = privileged perception labels", "par",
               "Development layouts (24); fold count in the 'Runs' macro.")),
    (r"^LearnedLaw", ("Four-door learned movement law", "decision only", "law", "")),
    (r"^Shift", ("Frozen filters under visual shifts", "decision only", "shift", "Evaluation only; 8 layouts.")),
    (r"^(Intervention|Orth)", ("Edits of the filter's belief before the first photograph", "decision only", "iv", "Designed model.")),
    (r"^Time", ("Learned event times (assistance ladder)", "decision only", "time", "One fold, one initialization, reduced pool.")),
    (r"^Noisy", ("Noisy parity learners", "exact tokens; 'Arr' arrangement tokens, others privileged parity tokens", "noisy", "Not visual.")),
    (r"^Active", ("Active inspection learners", "exact tokens; all-action simulator logs", "active", "Not visual.")),
    (r"^SymPar", ("Four-door perfect-perception learners", "exact tokens; decision only", "sym", "Symbolic inputs.")),
]

THEORY = [
    ("Every single-door and pairwise table is identical for the two parity classes (n = 4); all tables up to order n-2 for n = 3..6",
     "tests/test_fourdoor.py; scripts/ndoor_identity.py", "enumeration"),
    ("Best success 1/4, 1/3, 1 with the early arrangement or its parity; 1/4, 1/3, 1/2 with pairwise tables or nothing",
     "tests/test_fourdoor.py::Parity", "enumeration"),
    ("Belief after uniform motion by a group depends only on coset masses (C4, A4, S4; three wheel cosets)", "tests/test_fourdoor.py::CosetPrinciple", "proof + enumeration"),
    ("Three-door: uniform rotation leaves q/3 and (1-q)/3; rank-two mixing; per-bay odds uniform", "tests/test_compact.py", "proof + enumeration"),
    ("Noisy parity: conflict posteriors 1/3 and 3/4; full 33/40 and 7/10; vote-only 3/4 and 1/2; best one bit 63/80 and 3/5; purchase 3/8, 7/20, 1/4",
     "tests/test_fourdoor_active_noisy.py", "enumeration"),
    ("Active: 1/4, 2/5, 13/20, 9/10 for immediate, less informative, best fixed, adaptive", "tests/test_fourdoor_active_noisy.py", "enumeration"),
    ("Passive four-door: 384 cases, 96 direct, 288 decisive, 12 changing and 3 preserving comparisons per sextet", "tests/test_fourdoor.py::Passive", "enumeration"),
]


def main():
    text = (ROOT / "paper" / "numbers.tex").read_text()
    used = "".join((ROOT / "paper" / f).read_text() for f in
                   ["s1_intro.tex", "s2_failure.tex", "s2b_principle.tex", "s3_carousel.tex", "s4_parity.tex", "s5_decisions.tex",
                    "s6_mechanism.tex", "s7_related.tex", "s8_conclusion.tex", "appendix_cycle.tex", "abstract_cycle.tex"]
                   if (ROOT / "paper" / f).exists())
    rows = []
    for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*?)\}% (.*)", text):
        name, value, source = m.groups()
        rule = next((r for pat, r in RULES if re.match(pat, name)), ("other", "", "", ""))
        rows.append(dict(macro=name, value=value.replace("\n", " "), status="development", family=rule[0], supervision=rule[1],
                         source=source, command=CMD.get(rule[2], ""), caveat=rule[3], used_in_text=int(f"\\{name}" in used)))
    for claim, src, kind in THEORY:
        rows.append(dict(macro="", value=claim, status=f"theory ({kind})", family="exact", supervision="", source=src,
                         command="python -m unittest tests.test_fourdoor tests.test_fourdoor_active_noisy tests.test_compact",
                         caveat="", used_in_text=1))
    rows.append(dict(macro="", value="Junction study C/D joint accuracy 74.06/71.56 vs 47.81/48.28; verdict reproduced from rows",
                     status="confirmed (locked, earlier study)", family="junction", supervision="", source="paper/afterimage-cd-rows.zip",
                     command="python reproduce_results.py (inside the extracted ZIP)", caveat="Different test; heading-cone competitor", used_in_text=1))
    out = ROOT / "docs" / "CLAIMS_LEDGER.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# Claim-to-evidence ledger (generated by paper/make_claims.py)", "",
          "| Macro | Value | Status | Family | Supervision | Source | Caveat | In text |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["macro"] == "InterventionTable":
            r = dict(r, value="(table)")
        md.append(f"| {r['macro']} | {r['value']} | {r['status']} | {r['family']} | {r['supervision']} | {r['source']} | {r['caveat']} | {'yes' if r['used_in_text'] else 'no'} |")
    (ROOT / "docs" / "CLAIMS_LEDGER.md").write_text("\n".join(md) + "\n")
    unused = [r["macro"] for r in rows if r["macro"] and not r["used_in_text"]]
    print(f"{len(rows)} rows; macros defined but not used in the text: {len(unused)}")


if __name__ == "__main__":
    main()
