"""Watchable replay and contact sheet for the latch task.

The camera panel shows exactly the 64 x 48 frames the model receives, enlarged, with dark
frames drawn as 'vision off'. Everything else (map, door letters, fault marker, cart path,
exact belief) is an annotation layer for human readers that the model never sees.

Outputs
  latch_contact_sheet.png  2 x 2 grid: fault side x recorder, the same layout, arrangement and lamp
  latch_replay.mp4         one episode in time order, then its saved-state fork into both clues
  latch_replay_trace.json  case truth, actions, sensor flags, model choices and cart routes shown
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from afterimage.door_world_model import build_model
from afterimage.latch_doors import (CAMERA, LANES, Case, build, cart_path, enumerate_assignments, layout_range,
                                    libraries, outcome_candidates)
from scripts.latch_forks import clone, outcome_choice, rollout, to_tensor

DEV_START = 7_100_000
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
INK, MUTED, ACCENT, RED, GREEN = "#15253a", "#56667a", "#2a62b8", "#c0262d", "#1d7a3e"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def camera(frame, visible, scale=6):
    img = Image.fromarray(frame).resize((64 * scale, 48 * scale), Image.NEAREST)
    if not visible:
        img = Image.new("RGB", img.size, "#101318")
        d = ImageDraw.Draw(img)
        d.text((img.width // 2 - 52, img.height // 2 - 12), "vision off", font=font(22), fill="#8a94a6")
    return img


def phase(layout, t, query):
    if t < layout.facing:
        return "Looking at the service lamp"
    if t < layout.event:
        return "Facing the bays; signs are behind gray shutters"
    if t < layout.event + 2:
        return "A latch jams (red lamp). Whose latch was it?"
    if t < layout.dark_start:
        return "Signs still hidden"
    if t < layout.clue:
        return "Lights out. The doors may swap bays"
    if t < layout.clue + 2:
        return "Fault recorder: the LEFT bay, AT FAULT TIME, held this door"
    if t < layout.reveal:
        return "Recorder off"
    if t == layout.reveal:
        return "Shutters open: where are A and B now?"
    if query == "lamp":
        return "Dark query: what does the service lamp show?"
    return "Cart sent through the chosen bay (outcome hidden until committed)"


def belief_text(layout, case, t):
    if t < layout.event:
        return "Exact belief: no fault seen yet"
    if t < layout.clue:
        m = enumerate_assignments(fault_bay=case.fault_bay)
        return f"Exact belief: one jammed; A {m['A']:.0%}, B {m['B']:.0%}"
    if t <= layout.reveal:
        return "Exact belief: the clue settles which door"
    m = enumerate_assignments(case.fault_bay, case.left_at_fault)
    return f"Answer: {'A' if m['A'] == 1 else 'B'} jammed"


def topdown(layout, case, t, query, size=300, route=None):
    """Annotation map: bays, door letters, fault marker and cart path. Not a model input."""
    cell = size / 8
    img = Image.new("RGB", (size, int(size * 0.75)), "white")
    d = ImageDraw.Draw(img)

    def xy(x, y):
        return ((x - 1.0) * cell, (y - 3.0) * cell)
    d.rectangle([*xy(1, 3), *xy(5, 8)], fill="#eef1f5", outline="#9aa6b4")
    after = t >= layout.dark_start
    for bay, row in enumerate(LANES):
        d.rectangle([*xy(5, row), *xy(9, row + 1)], fill="#eef1f5", outline="#9aa6b4")
        lx, ly = xy(7.3, row)
        d.text((lx, ly + 6), "left bay" if bay == 0 else "right bay", font=font(15), fill=MUTED)
        door = case.occupant(bay, after)
        x0, y0 = xy(6, row)
        x1, y1 = xy(7, row + 1)
        shown = t >= layout.reveal          # letters only once the signs are visible to the camera
        color = "#f3d3d5" if (t > layout.reveal and door == case.jammed) else "#dfe6ee"
        d.rectangle([x0, y0, x1, y1], fill=color, outline=INK)
        d.text((x0 + 8, y0 + 4), "AB"[door] if shown else "?", font=font(20, True), fill=INK)
        if t >= layout.event and bay == case.fault_bay:
            d.text((x0 - 120, y1 + 2), "fault seen here", font=font(13, True), fill=RED)
            d.ellipse([x0 - 22, y0 + 8, x0 - 6, y0 + 24], fill=RED if t < layout.dark_start else "#e8a0a4")
    cx, cy = xy(*CAMERA[:2])
    d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=ACCENT)
    if route is not None:
        pts = [xy(x, y) for x, y in route["path"]]
        d.line(pts, fill=GREEN if route["completed"] else RED, width=4)
        ex, ey = pts[-1]
        d.text((ex - 30, ey + 8), "through" if route["completed"] else "blocked", font=font(14, True),
               fill=GREEN if route["completed"] else RED)
    d.text((6, img.height - 20), "annotation only", font=font(13), fill=MUTED)
    return img


def load(checkpoint):
    snap = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model(snap["variant"], snap.get("context", 16))
    model.load_state_dict(snap["model"])
    return model.eval(), snap


def model_branches(model, layout, fault, arrangement, lamp):
    """Saved state before the clue, forked into both recorder images."""
    out = {}
    eps = {left: {q: build(layout, Case(fault, left, left ^ arrangement, lamp), q)
                  for q in ("send_left", "send_right")} for left in range(2)}
    ref = eps[0]["send_left"]
    state = model.initial(to_tensor(ref.inputs[None, 0]))
    saved, _ = rollout(model, state, ref.inputs[None], ref.actions[None], ref.visible, 0, layout.clue)
    for left in range(2):
        e = eps[left]
        inputs = np.stack([e["send_left"].inputs, e["send_right"].inputs])
        actions = np.stack([e["send_left"].actions, e["send_right"].actions])
        _, preds = rollout(model, clone(saved, 2), inputs, actions, ref.visible, layout.clue, len(ref.actions),
                           keep={layout.outcome})
        bay, ml, mr = outcome_choice(preds[layout.outcome][0], preds[layout.outcome][1],
                                     outcome_candidates(e["send_left"]), outcome_candidates(e["send_right"]))
        out[left] = dict(pred=preds[layout.outcome], bay=bay, margins=(ml, mr))
    return out


def contact_sheet(layout, arrangement, lamp, model, path):
    s = 4
    pw, ph = 64 * s, 48 * s
    cols = ("early fault", "recorder clue", "shutters open", "cart via the safe bay")
    cell_w = 30 + len(cols) * (pw + 10) + (2 * (pw // 2 + 10) if model else 0) + 30
    cell_h = ph + 150
    canvas = Image.new("RGB", (cell_w * 2 + 40, cell_h * 2 + 130), "white")
    d = ImageDraw.Draw(canvas)
    d.text((24, 18), "Which door jammed? Four cases from one layout", font=font(30, True), fill=INK)
    d.text((24, 60), f"Development layout {layout.seed}. Rows: where the latch jammed. Columns: which door the recorder says "
                     "held the LEFT bay at fault time. Final arrangement and lamp are identical in all four cells.",
           font=font(18), fill=MUTED)
    branches = {f: model_branches(model, layout, f, arrangement, lamp) for f in range(2)} if model else None
    records = []
    for fault in range(2):
        for left in range(2):
            case = Case(fault, left, left ^ arrangement, lamp)
            e = build(layout, case, "send_left" if case.safe_bay == 0 else "send_right")
            x0 = 20 + left * (cell_w + 10)
            y0 = 110 + fault * (cell_h + 10)
            d.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], outline="#c9d1dc", width=2)
            title = f"Fault {'LEFT' if fault == 0 else 'RIGHT'}, recorder shows {'AB'[left]}  ->  {'AB'[case.jammed]} jammed, send cart via {'AB'[case.safe]}"
            d.text((x0 + 14, y0 + 10), title, font=font(19, True), fill=INK)
            frames = (e.targets[layout.event], e.targets[layout.clue], e.targets[layout.reveal], e.targets[layout.outcome + 1])
            for j, (name, f) in enumerate(zip(cols, frames)):
                cx = x0 + 14 + j * (pw + 10)
                canvas.paste(Image.fromarray(f).resize((pw, ph), Image.NEAREST), (cx, y0 + 44))
                d.text((cx, y0 + 50 + ph), name, font=font(16), fill=MUTED)
            rec = dict(id=e.id, case=case.name, jammed="AB"[case.jammed], safe="AB"[case.safe], safe_bay=case.safe_bay)
            if model:
                b = branches[fault][left]
                mx = x0 + 14 + len(cols) * (pw + 10)
                for k in range(2):
                    canvas.paste(Image.fromarray(b["pred"][k]).resize((pw // 2, ph // 2), Image.NEAREST),
                                 (mx + k * (pw // 2 + 10), y0 + 44))
                    d.text((mx + k * (pw // 2 + 10), y0 + 48 + ph // 2), f"predicted if sent {'left' if k == 0 else 'right'}",
                           font=font(13), fill=MUTED)
                ok = b["bay"] == case.safe_bay
                route = cart_path(layout, case, b["bay"])
                d.text((mx, y0 + 70 + ph // 2), f"model sends {'left' if b['bay'] == 0 else 'right'}: "
                                                f"{'safe' if ok else 'WRONG'}", font=font(17, True), fill=GREEN if ok else RED)
                d.text((mx, y0 + 96 + ph // 2), f"executed cart: {'through' if route['completed'] else 'blocked'}",
                       font=font(16), fill=GREEN if route["completed"] else RED)
                rec.update(model_bay=b["bay"], model_correct=int(ok), route_completed=int(route["completed"]))
            records.append(rec)
    canvas.save(path)
    return records


def video(layout, case, model, out_dir):
    """Chronological replay of one episode, then the saved-state fork into both clues."""
    frames_dir = Path(tempfile.mkdtemp())
    e = build(layout, case, "send_left" if case.safe_bay == 0 else "send_right")
    route = cart_path(layout, case, case.safe_bay)
    n = 0
    W, H = 1280, 720
    for t in range(len(e.targets)):
        img = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(img)
        d.text((40, 24), "Which door jammed?", font=font(34, True), fill=INK)
        d.text((40, 72), phase(layout, t, e.query), font=font(24), fill=ACCENT)
        img.paste(camera(e.targets[t], e.visible[t], scale=9), (40, 120))
        d.text((40, 562), f"camera input, step {t:2d} of {len(e.targets) - 1}", font=font(16), fill=MUTED)
        shown_route = route if t >= layout.decision else None
        img.paste(topdown(layout, case, t, e.query, size=560, route=shown_route), (680, 120))
        d.text((680, 556), belief_text(layout, case, t), font=font(20, True), fill=INK)
        d.text((680, 588), "The recorder names the LEFT bay's door at fault time.", font=font(17), fill=MUTED)
        d.text((680, 612), "Fault left: that door jammed. Fault right: the other one.", font=font(17), fill=MUTED)
        reps = 4 if layout.event <= t < layout.reveal + 3 else 3
        for _ in range(reps):
            img.save(frames_dir / f"{n:04d}.png")
            n += 1
        if t == layout.reveal:
            d.rectangle([40, 648, 1240, 708], fill="#fff4d6")
            d.text((56, 664), f"Your turn: the latch jammed on the {'left' if case.fault_bay == 0 else 'right'} bay and the "
                              f"recorder showed {'AB'[case.left_at_fault]}. Which bay is safe now?",
                   font=font(21, True), fill=INK)
            for _ in range(24):
                img.save(frames_dir / f"{n:04d}.png")
                n += 1
    if model is not None:
        arrangement = case.occupant(0, True)
        b = model_branches(model, layout, case.fault_bay, arrangement, case.lamp)
        img = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(img)
        d.text((40, 24), "Same saved memory, two possible clues", font=font(32, True), fill=INK)
        d.text((40, 70), f"State saved just before the recorder lit (fault {'left' if case.fault_bay == 0 else 'right'}). "
                         "Only the recorder image differs below.", font=font(20), fill=MUTED)
        for left in range(2):
            alt = Case(case.fault_bay, left, left ^ arrangement, case.lamp)
            ea = build(layout, alt, "send_left")
            x = 40 + left * 620
            img.paste(Image.fromarray(ea.targets[layout.clue]).resize((256, 192), Image.NEAREST), (x, 120))
            d.text((x, 318), f"recorder: left bay held {'AB'[left]}  ->  {'AB'[alt.jammed]} jammed", font=font(19, True), fill=INK)
            for k in range(2):
                img.paste(Image.fromarray(b[left]["pred"][k]).resize((256, 192), Image.NEAREST), (x + k * 280, 360))
                d.text((x + k * 280, 556), f"model's predicted outcome, cart {'left' if k == 0 else 'right'}",
                       font=font(15), fill=MUTED)
            ok = b[left]["bay"] == alt.safe_bay
            r = cart_path(layout, alt, b[left]["bay"])
            d.text((x, 590), f"model sends {'left' if b[left]['bay'] == 0 else 'right'} -> "
                             f"{'correct' if ok else 'wrong'}; executed cart {'passes' if r['completed'] else 'is blocked'}",
                   font=font(19, True), fill=GREEN if ok else RED)
            d.text((x, 624), f"correct: {'left' if alt.safe_bay == 0 else 'right'} (door {'AB'[alt.safe]})", font=font(17), fill=MUTED)
        for _ in range(24):
            img.save(frames_dir / f"{n:04d}.png")
            n += 1
    mp4 = out_dir / "latch_replay.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "6", "-i", str(frames_dir / "%04d.png"),
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(mp4)], check=True)
    return dict(id=e.id, case=case.name, actions=e.actions.tolist(), visible=e.visible.astype(int).tolist(),
                safe_bay=case.safe_bay, route=dict(completed=route["completed"], path=route["path"]), seconds=n / 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--layout-index", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    _, library = libraries()
    layout = layout_range(DEV_START, args.layout_index + 1, library)[args.layout_index]
    model, snap = load(args.checkpoint) if args.checkpoint else (None, None)
    sheet = contact_sheet(layout, 1, 1, model, args.out / "latch_contact_sheet.png")
    trace = video(layout, Case(0, 0, 1, 1), model, args.out)
    meta = dict(layout=layout.seed, selection="first development layout; arrangement B-left, lamp on; "
                "video case fault left, recorder A, swap", checkpoint=str(args.checkpoint) if args.checkpoint else None,
                step=snap["step"] if snap else None, contact_sheet=sheet, video=trace)
    (args.out / "latch_replay_trace.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "video"}, indent=1))


if __name__ == "__main__":
    main()
