"""Saved-state forks for the latch task: one remembered fault, two possible late clues.

For every development layout, final door arrangement and service-lamp state, and each early
fault side, the model runs once over the frames before the recorder lights. That state
(latent, memory, the full token context and the observation flag) is saved, cloned and fed the
two valid recorder images: "the left bay held A" or "held B". The two futures share every
later frame except the recorder swatch, so only the clue differs. In each branch the model
then sees the shutters open and is asked, in darkness, what happens if it sends the cart left
or right, and what the service lamp looks like. The bay whose predicted outcome looks more
like an intact door is chosen, and the simulator executes the cart route through that bay.

The complementary family holds the clue fixed and changes the early fault side. Those
prefixes differ, so they come from separate runs.

Without a checkpoint the script scores the exact solver only, which is useful for testing.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from afterimage.door_world_model import build_model
from afterimage.latch_doors import (Case, build, cart_path, lamp_candidates, layout_range, libraries,
                                    outcome_candidates)

DEV_START = 7_100_000
QUERIES = ("send_left", "send_right", "lamp")


def clone(state, repeat=1):
    out = []
    for v in state:
        if torch.is_tensor(v):
            out.append(v.clone().repeat(repeat, *([1] * (v.dim() - 1))) if repeat > 1 else v.clone())
        else:
            out.append(v)
    return type(state)(*out)


def states_equal(a, b):
    for x, y in zip(a, b):
        if torch.is_tensor(x):
            if not torch.equal(x, y):
                return False
        elif x != y:
            return False
    return True


def to_tensor(frames):
    return torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float().div(255)


@torch.inference_mode()
def rollout(model, state, inputs, actions, visible, start, stop, keep=()):
    """Condition on visible frames and transition on actions for t in [start, stop)."""
    preds = {}
    for t in range(start, stop):
        if visible[t]:
            state = model.condition(to_tensor(inputs[:, t]), state)
        state = model.transition(state, torch.from_numpy(np.ascontiguousarray(actions[:, t])).long())
        if t + 1 in keep:
            preds[t + 1] = (model.decode(state).clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()
    return state, preds


def outcome_choice(pred_left, pred_right, cand_left, cand_right):
    """Prefer the bay whose predicted outcome is nearer the intact render than the jammed one."""
    def jam_margin(pred, cand):
        diff = np.any(cand[0] != cand[1], axis=-1)
        p = pred.astype(float)[diff]
        return np.abs(p - cand[0][diff]).mean() - np.abs(p - cand[1][diff]).mean()   # > 0 means looks jammed
    left, right = jam_margin(pred_left, cand_left), jam_margin(pred_right, cand_right)
    return (0 if left < right else 1), float(left), float(right)


def lamp_read(pred, cand):
    diff = np.any(cand[0] != cand[1], axis=-1)
    p = pred.astype(float)[diff]
    return int(np.abs(p - cand[1][diff]).mean() < np.abs(p - cand[0][diff]).mean())


def score_layout(model, layout, *, check_restart=False):
    rows, forks = [], []
    for arrangement in range(2):                 # door in the left bay after darkness
        for lamp in range(2):
            for fault in range(2):
                branches = [Case(fault, left, left ^ arrangement, lamp) for left in range(2)]
                eps = {(b, q): build(layout, branches[b], q) for b in range(2) for q in QUERIES}
                clue = layout.clue
                ref = eps[(0, "send_left")]
                for b in range(2):
                    for q in QUERIES:
                        assert np.array_equal(eps[(b, q)].inputs[:clue], ref.inputs[:clue])
                        assert np.array_equal(eps[(b, q)].actions[:clue], ref.actions[:clue])
                record = dict(layout=layout.seed, fault_bay=fault, arrangement=arrangement, lamp=lamp)
                record_gap = None
                if model is not None:
                    prefix = ref.inputs[None]
                    state = model.initial(to_tensor(prefix[:, 0]))
                    saved, _ = rollout(model, state, prefix, ref.actions[None], ref.visible, 0, clue)
                    snapshot = clone(saved)
                    branch_out = {}
                    for b in range(2):
                        inputs = np.stack([eps[(b, q)].inputs for q in QUERIES])
                        actions = np.stack([eps[(b, q)].actions for q in QUERIES])
                        start = clone(saved, repeat=len(QUERIES))
                        _, preds = rollout(model, start, inputs, actions, ref.visible, clue, len(ref.actions),
                                           keep={layout.outcome, layout.lamp_query})
                        branch_out[b] = preds
                        if check_restart and b == 1:
                            fresh = model.initial(to_tensor(inputs[:, 0]))
                            _, again = rollout(model, fresh, inputs, actions, ref.visible, 0, len(ref.actions),
                                               keep={layout.outcome})
                            # A fresh batch-of-three run differs from the batch-of-one prefix only by float
                            # reduction order; allow one grey level and require identical choices.
                            gap = np.abs(again[layout.outcome].astype(int) - preds[layout.outcome].astype(int)).max()
                            assert gap <= 2, f"fork differs from a fresh run by {gap} grey levels"
                            record_gap = int(gap)
                    assert states_equal(saved, snapshot), "saved state was modified by a branch"
                    if record_gap is not None:
                        record["fresh_run_max_grey_gap"] = record_gap
                for b, case in enumerate(branches):
                    e = {q: eps[(b, q)] for q in QUERIES}
                    row = dict(record, id=e["send_left"].id, case=case.name, left_at_fault="AB"[case.left_at_fault],
                               swap=case.swap, jammed="AB"[case.jammed], safe="AB"[case.safe], safe_bay=case.safe_bay)
                    if model is not None:
                        preds = branch_out[b]
                        cl, cr = outcome_candidates(e["send_left"]), outcome_candidates(e["send_right"])
                        bay, ml, mr = outcome_choice(preds[layout.outcome][0], preds[layout.outcome][1], cl, cr)
                        route = cart_path(layout, case, bay)
                        lamp_pred = lamp_read(preds[layout.lamp_query][2], lamp_candidates(e["lamp"]))
                        row.update(chosen_bay=bay, chosen_door="AB"[case.occupant(bay, True)], correct=int(bay == case.safe_bay),
                                   jam_margin_left=ml, jam_margin_right=mr, route_completed=int(route["completed"]),
                                   route_collided=int(route["collided"]), lamp_pred=lamp_pred, lamp_correct=int(lamp_pred == lamp))
                    rows.append(row)
                if model is not None:
                    a, b = rows[-2], rows[-1]
                    lamp_preds = (a["lamp_pred"], b["lamp_pred"])
                    forks.append(dict(record, family="fixed_early", a=a["id"], b=b["id"],
                                      safe_bay_a=a["safe_bay"], safe_bay_b=b["safe_bay"],
                                      chosen_a=a["chosen_bay"], chosen_b=b["chosen_bay"],
                                      reversed=int(a["chosen_bay"] != b["chosen_bay"]),
                                      both_correct=int(a["correct"] and b["correct"]),
                                      lamp_changed=int(lamp_preds[0] != lamp_preds[1])))
    if model is not None:
        index = {(r["fault_bay"], r["arrangement"], r["lamp"], r["left_at_fault"]): r for r in rows}
        for arrangement in range(2):
            for lamp in range(2):
                for left in "AB":
                    a, b = index[(0, arrangement, lamp, left)], index[(1, arrangement, lamp, left)]
                    forks.append(dict(layout=layout.seed, family="fixed_late", arrangement=arrangement, lamp=lamp,
                                      left_at_fault=left, a=a["id"], b=b["id"], safe_bay_a=a["safe_bay"],
                                      safe_bay_b=b["safe_bay"], chosen_a=a["chosen_bay"], chosen_b=b["chosen_bay"],
                                      reversed=int(a["chosen_bay"] != b["chosen_bay"]),
                                      both_correct=int(a["correct"] and b["correct"])))
    return rows, forks


def summarize(rows, forks):
    out = dict(episodes=len(rows), layouts=len({r["layout"] for r in rows}))
    if "correct" not in rows[0]:
        return out
    out["safe_choice"] = float(np.mean([r["correct"] for r in rows]))
    out["route_completed"] = float(np.mean([r["route_completed"] for r in rows]))
    out["lamp_correct"] = float(np.mean([r["lamp_correct"] for r in rows]))
    out["by_case"] = {c: float(np.mean([r["correct"] for r in rows if r["case"] == c]))
                      for c in ("fault_left_A", "fault_left_B", "fault_right_A", "fault_right_B")}
    for fam in ("fixed_early", "fixed_late"):
        fs = [f for f in forks if f["family"] == fam]
        out[fam] = dict(pairs=len(fs), reversed=sum(f["reversed"] for f in fs), both_correct=sum(f["both_correct"] for f in fs))
        if fam == "fixed_early":
            out[fam]["lamp_changed"] = sum(f["lamp_changed"] for f in fs)
    groups = {}
    for r in rows:
        groups.setdefault((r["layout"], r["arrangement"], r["lamp"]), []).append(r["correct"])
    out["all_four_correct"] = dict(groups=len(groups), count=sum(all(v) for v in groups.values()))
    out["always_same_bay"] = float(np.mean([r["chosen_bay"] == 0 for r in rows]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layouts", type=int, default=48)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = None
    meta = {}
    if args.checkpoint:
        snap = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = build_model(snap["variant"], snap.get("context", 16))
        model.load_state_dict(snap["model"])
        model.eval()
        meta = dict(checkpoint=str(args.checkpoint), variant=snap["variant"], context=snap.get("context", 16), step=snap["step"])
    _, library = libraries()
    rows, forks = [], []
    for i, layout in enumerate(layout_range(DEV_START, args.layouts, library)):
        r, f = score_layout(model, layout, check_restart=(i == 0))
        rows += r
        forks += f
    summary = summarize(rows, forks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(meta=meta, summary=summary, rows=rows, forks=forks), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
