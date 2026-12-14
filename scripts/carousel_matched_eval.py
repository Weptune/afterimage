"""Score carousel classifiers on exactly matched episodes (afterimage.carousel_pairs).

For each checkpoint and each development layout, every branch of the opposite-order, photo and
nuisance families is run through the model on the repair branch (frames up to the reveal).
Raw, unrounded probabilities are written for both heads; every row carries stable branch and
pair IDs, the layout seed, the elementary factors, and held-out flags for the legacy two-triple
split and each of the three structural folds.

Endpoints (primary first):
  opposite_decisive_both_repair   both repair choices right on a decisive opposite-order pair
  opposite_decisive_both_identity both jammed-identity answers right on such a pair
  per-episode repair and identity accuracy by family, decisiveness and held-out status
  photo pairs both right; nuisance pairs consistent (same choice on both branches)

The identity head of the historical classifiers reads the reveal token, after the final
arrangement is shown; it is reported as "post-reveal identity". The pre-reveal identity question
is not available for these checkpoints.

    python -m scripts.carousel_matched_eval --checkpoints A.pt B.pt --identity fixed --out DIR
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from afterimage.carousel_doors import NAMES, layout_range, libraries
from afterimage.carousel_folds import displacement, held_out
from afterimage.carousel_pairs import audit, nuisance_pairs, opposite_pairs, photo_pairs
from afterimage.sequence_models import SequenceClassifier
from scripts.carousel_supervised import AUX

FAMILIES = {"opposite": opposite_pairs, "photos": photo_pairs, "nuisance": nuisance_pairs}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    """Rebuild a SequenceClassifier from its state dict (heads and comparison layers inferred)."""
    snap = torch.load(path, map_location="cpu", weights_only=True)
    state = snap["model"]
    heads = {k.split(".")[1]: v.shape[0] for k, v in state.items() if k.startswith("heads.") and k.endswith(".weight")}
    compare = state["cmp_q.weight"].shape[0] // 32 if "cmp_q.weight" in state else 0
    model = SequenceClassifier(heads, context=state["pos"].shape[1], compare=compare)
    model.load_state_dict(state)
    return model.eval(), sorted(heads)


@torch.inference_mode()
def run(model, episodes, stop):
    f = torch.from_numpy(np.stack([e.inputs for e in episodes]))
    a = torch.from_numpy(np.stack([e.actions for e in episodes])).long()
    out = model(f, a, [bool(x) for x in episodes[0].visible], stop)
    jam = out["jammed"].softmax(1).double().numpy() if "jammed" in out else None
    return out["repair_bay"].softmax(1).double().numpy(), jam


def git_commit():
    """HEAD commit, suffixed with -dirty when tracked files differ from it."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def evaluate_models(models, layouts):
    """models: {name: (model, heads)}. Returns (rows, audits) on the matched families."""
    rows, audits = [], []
    for layout in layouts:
        for fam, maker in FAMILIES.items():
            pairs = maker(layout.seed)
            eps = []
            for pair in pairs:
                facts, (ea, eb) = audit(layout, pair)
                audits.append(dict(layout=layout.seed, **facts))
                eps += [(pair, "a", ea), (pair, "b", eb)]
            for name, (model, heads) in models.items():
                pr, pj = run(model, [e for _, _, e in eps], layout.reveal)
                for i, (pair, which, ep) in enumerate(eps):
                    c = ep.case
                    row = dict(checkpoint=str(name), branch=pair.branch_id(which), pair=pair.id, family=fam,
                               which=which, layout=layout.seed, order=c.order, start=c.start, turn=c.turn,
                               fault_bay=c.fault_bay, clue_bay=c.clue_bay, clue_id=c.clue[1],
                               displacement=displacement(c.fault_bay, c.clue_bay), now="".join(map(str, c.now)),
                               decisive=int(c.fault_bay != c.clue_bay), jammed=c.jammed, repair_bay=c.repair_bay,
                               held_legacy=int(held_out("legacy", c.order, c.fault_bay, c.clue_bay)),
                               **{f"held_fold{k}": int(held_out(k, c.order, c.fault_bay, c.clue_bay)) for k in range(3)},
                               p_repair=json.dumps(pr[i].tolist()), repair_choice=int(pr[i].argmax()))
                    row["repair_correct"] = int(row["repair_choice"] == c.repair_bay)
                    if pj is None:
                        row.update(p_jammed="", jammed_choice="", identity_correct="")
                    else:
                        row.update(p_jammed=json.dumps(pj[i].tolist()), jammed_choice=int(pj[i].argmax()),
                                   identity_correct=int(int(pj[i].argmax()) == c.jammed))
                    rows.append(row)
    return rows, audits


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    p.add_argument("--identity", choices=("matched", "fixed"), required=True)
    p.add_argument("--layout-start", type=int, default=7_300_000,
                   help="first development layout (default: the historical carousel development range)")
    p.add_argument("--layouts", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    _, dev = libraries()
    layouts = layout_range(a.layout_start, a.layouts, dev, a.identity)
    models = {ck: load(ck) for ck in a.checkpoints}
    rows, audits = evaluate_models(models, layouts)
    write_csv(rows, a.out / "rows.csv")
    write_csv(audits, a.out / "pair_audit.csv")
    manifest = dict(code_commit=git_commit(), identity=a.identity, layouts=[l.seed for l in layouts],
                    checkpoints={str(ck): dict(sha256=sha256(ck), heads=heads) for ck, (_, heads) in models.items()},
                    rows=len(rows), rows_sha256=sha256(a.out / "rows.csv"), audit_sha256=sha256(a.out / "pair_audit.csv"))
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    from scripts.carousel_score import score
    summary = score(a.out / "rows.csv")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
