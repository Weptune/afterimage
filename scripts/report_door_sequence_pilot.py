"""Combine the seed-1729 pilot evaluations with the controls and draw predicted frames for a real pair."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from afterimage import door_sequences
from afterimage.door_sequences import Case, build, libraries, query_candidates, scene_range
from afterimage.door_world_model import build_model, door_losses
from scripts.door_sequence_controls import DEV_START
from scripts.door_sequence_pilot import readout, scene_bootstrap, summarize

ORDER = ("tagged", "whole_frame", "selective", "spatial")
ROW_KEYS = ("id", "query", "arm", "scene", "swap", "change", "divergent", "answer", "status_pred",
            "status_correct", "assign_correct", "l1_full", "l1_door", "l1_sign", "gate_conf", "gate_first",
            "gate_second")
CONTROLS = ("last_frame_hidden0", "history_only", "bay_rule", "color_match", "stripe_alignment",
            "stripe_matcher_mean", "oracle")


def predicted_pair_figure(checkpoints, path):
    _, library = libraries()
    scene = scene_range(DEV_START, 216, library)[3]
    prior = (0, 1)
    cases = (Case(prior, 0, 0, "partly_covered"), Case(prior, 1, 1, "partly_covered"))
    eps = [build(scene, c, "hidden") for c in cases]
    q = scene.query_index
    font = font_manager.findfont("DejaVu Sans")
    big, small = ImageFont.truetype(font, 24), ImageFont.truetype(font, 18)
    s = 4
    pw, ph = 64 * s, 48 * s
    canvas = Image.new("RGB", (220 + (len(checkpoints) + 1) * (pw + 14), 120 + 2 * (ph + 60)), "white")
    d = ImageDraw.Draw(canvas)
    changed = int(np.any(eps[0].inputs[scene.return_index] != eps[1].inputs[scene.return_index], axis=-1).sum())
    d.text((20, 16), f"Predicted hidden-bay frame for the sign-swap pair (scene 6200003, partly covered, {door_sequences.PROFILE} signs)",
           font=big, fill="#15253a")
    d.text((20, 52), f"Same history and pose; only {changed} sign pixels in the glimpse differ. Correct answers: a = A open, b = B shut.",
           font=small, fill="#3a4a5a")
    preds = {}
    for name, ckpt in checkpoints.items():
        snap = torch.load(ckpt, map_location="cpu", weights_only=True)
        model = build_model(snap["variant"])
        model.load_state_dict(snap["model"])
        model.eval()
        with torch.inference_mode():
            _, _, kept = door_losses(model, torch.from_numpy(np.stack([e.inputs for e in eps])),
                                     torch.from_numpy(np.stack([e.actions for e in eps])).long(),
                                     list(eps[0].visible), train_conf_loss=False, keep_predictions={q})
        preds[name] = (kept[q].clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()
    record = {}
    for row, ep in enumerate(eps):
        y = 100 + row * (ph + 60)
        d.text((20, y + 70), f"Episode {'ab'[row]}", font=big, fill="#15253a")
        d.text((20, y + 104), f"answer: {'shut' if ep.answer else 'open'}", font=small, fill="#26384a")
        canvas.paste(Image.fromarray(ep.query_frame).resize((pw, ph), Image.NEAREST), (220, y))
        if row == 0:
            d.text((220, y - 26), "true frame", font=small, fill="#26384a")
        c = query_candidates(ep)
        cands = np.stack([c["status"][0], c["status"][1], c["correct"], c["wrong"]])
        for j, name in enumerate(checkpoints):
            x = 220 + (j + 1) * (pw + 14)
            img = preds[name][row]
            canvas.paste(Image.fromarray(img).resize((pw, ph), Image.NEAREST), (x, y))
            r = readout(img, cands)
            ok = r["status"] == ep.answer
            if row == 0:
                d.text((x, y - 26), name, font=small, fill="#26384a")
            d.text((x, y + ph + 4), f"reads {'shut' if r['status'] else 'open'} ({'right' if ok else 'wrong'})",
                   font=small, fill="#1a7a3a" if ok else "#b02020")
            record.setdefault(name, []).append(dict(id=ep.id, status=r["status"], answer=ep.answer))
    canvas.save(path)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Directory holding eval-<variant>.json")
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sign-profile", choices=sorted(door_sequences.SIGN_PROFILES), default="standard")
    parser.add_argument("--tag", default="", help="Suffix for output names, e.g. -large")
    parser.add_argument("--step", type=int, default=6000, help="Checkpoint step drawn in the prediction figure")
    args = parser.parse_args()
    door_sequences.set_sign_profile(args.sign_profile)
    args.out.mkdir(parents=True, exist_ok=True)
    evals = {v: json.loads((args.runs / f"eval-{v}.json").read_text()) for v in ORDER
             if (args.runs / f"eval-{v}.json").exists()}
    summaries = {v: summarize(e["rows"]) for v, e in evals.items()}
    controls = json.loads((args.controls / "control_summary.json").read_text())["table"]
    contrasts = {}
    for arm in ("repainted", "partly_covered", "stable", "fully_hidden"):
        for a, b in (("spatial", "selective"), ("selective", "whole_frame"), ("spatial", "tagged")):
            if a in evals and b in evals:
                contrasts[f"{arm}:{a}-{b}"] = scene_bootstrap(evals[a]["rows"], evals[b]["rows"], arm=arm)
    training = {}
    for v in evals:
        t = json.loads((args.runs / f"s1729-{v}" / "training.json").read_text())
        rt = t["runtime"]
        hist = t["history"]
        training[v] = dict(parameters=rt["parameters"], updates=rt["updates"], transitions=rt["transitions"],
                           wall_minutes=rt["wall_seconds"] / 60, threads=rt["threads"], peak_rss_mib=rt["peak_rss_mib"],
                           transitions_per_second=rt["mean_transitions_per_second"],
                           final_train_prediction=float(np.mean([h["prediction"] for h in hist[-200:]])),
                           checkpoint=Path(rt["checkpoint"]).as_posix(), checkpoint_sha256=rt["checkpoint_sha256"])
    out = dict(models=summaries, contrasts=contrasts, training=training,
               evaluation={v: dict(checkpoint=Path(e["checkpoint"]).as_posix(), sha256=e["checkpoint_sha256"]) for v, e in evals.items()})
    for v, e in evals.items():
        with gzip.open(args.out / f"eval_rows{args.tag}-{v}.csv.gz", "wt", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ROW_KEYS, extrasaction="ignore")
            w.writeheader()
            for r in e["rows"]:
                w.writerow({k: (round(r[k], 5) if isinstance(r.get(k), float) else r.get(k)) for k in ROW_KEYS})
    (args.out / f"pilot_summary{args.tag}.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    rows = []
    for arm in ("stable", "repainted", "partly_covered", "fully_hidden"):
        rows.append(f"\n**{arm}**\n\n| Method | Visible | Hidden | Hidden, divergent | Hidden, divergent and swapped | Joint, divergent |\n|---|---:|---:|---:|---:|---:|")
        for name in CONTROLS:
            t = controls[arm][name]
            rows.append(f"| {name} | {t['visible']:.1%} | {t['hidden']:.1%} | {t['hidden_divergent']:.1%} | {t['hidden_divergent_swap']:.1%} | {t['joint_divergent']:.1%} |")
        for v, s in summaries.items():
            t = s[arm]
            rows.append(f"| world model: {v} | {t['visible']:.1%} | {t['hidden']:.1%} | {t['hidden_divergent']:.1%} | {t['hidden_divergent_swap']:.1%} | {t['joint_divergent']:.1%} |")
    (args.out / f"pilot_table{args.tag}.md").write_text("\n".join(rows).replace("%", "%") + "\n")
    ckpts = {v: args.runs / f"s1729-{v}" / f"step-{args.step:06d}.pt" for v in evals}
    fig = predicted_pair_figure(ckpts, args.out / f"pilot_predictions_pair{args.tag}.png")
    (args.out / f"pilot_predictions_pair{args.tag}.json").write_text(json.dumps(fig, indent=2) + "\n")
    print("\n".join(rows))
    print(json.dumps(contrasts, indent=1))


if __name__ == "__main__":
    main()
