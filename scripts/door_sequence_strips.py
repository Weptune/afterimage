"""Draw two real paired episodes from the development scenes and record exactly what changed."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from afterimage.door_sequences import Case, build, libraries, scene_range, TURN
from scripts.door_sequence_controls import DEV_START

SCALE = 4
NAMES = ("A", "B")


def find_pair(family, arm, scenes):
    for scene in scenes:
        for a in range(2):
            for change in range(2):
                if family == "sign_swap":
                    prior = (a, 1 - a)
                    first = Case(prior, 0, change, arm)
                    second = Case(prior, 1, prior[0] ^ first.seen_status, arm)
                    return scene, first, second
                # Without a swap the hidden door is A, so flip A's earlier status.
                return scene, Case((0, a), 0, change, arm), Case((1, a), 0, change, arm)


def panel(frame, dark=False):
    img = np.zeros_like(frame) + 18 if dark else frame
    return Image.fromarray(img).resize((64 * SCALE, 48 * SCALE), Image.NEAREST)


def diff_panel(a, b):
    mask = np.any(a != b, axis=-1)
    base = (0.35 * a.astype(float)).astype(np.uint8)
    base[mask] = (255, 40, 200)
    return Image.fromarray(base).resize((64 * SCALE, 48 * SCALE), Image.NEAREST), int(mask.sum())


def draw(family, scene, cases, path):
    eps = [{q: build(scene, c, q) for q in ("visible", "hidden")} for c in cases]
    p, r, q = scene.pre_wait, scene.return_index, scene.query_index
    cols = [("first view", p, "in"), ("second view", p + TURN, "in"), ("dark", p + TURN + 1, "dark"),
            ("return glimpse", r, "in"), ("hidden query target", q, "hid"), ("visible query target", q, "vis")]
    font_file = font_manager.findfont("DejaVu Sans")
    big, small = ImageFont.truetype(font_file, 26), ImageFont.truetype(font_file, 19)
    pw, ph, gap, left, top = 64 * SCALE, 48 * SCALE, 14, 300, 110
    canvas = Image.new("RGB", (left + len(cols) * (pw + gap), top + 3 * (ph + 70) + 20), "white")
    d = ImageDraw.Draw(canvas)
    title = {"sign_swap": "Same history, same pose and seen status; only the returned sign differs",
             "history_flip": "Same return glimpse and actions; only the hidden door's earlier status differs"}[family]
    d.text((20, 18), title, font=big, fill="#15253a")
    d.text((20, 56), f"Development scene {scene.seed}, arm {cases[0].arm}, layout {'->'.join(scene.layout)}, "
                     f"dark frames before the glimpse: {scene.blind - 1}, forward steps in the dark: {scene.forward}", font=small, fill="#3a4a5a")
    record = dict(family=family, scene=scene.seed, arm=cases[0].arm, ids=[], changed_pixels={})
    for row, (case, ep) in enumerate(zip(cases, eps)):
        y = top + row * (ph + 70)
        hidden_door = NAMES[case.hidden]
        d.text((20, y + 20), f"Episode {'ab'[row]}", font=big, fill="#15253a")
        lines = [f"earlier A={'open' if not case.prior[0] else 'shut'}, B={'open' if not case.prior[1] else 'shut'}",
                 f"swap: {'yes' if case.swap else 'no'}; returned {NAMES[case.returned]}",
                 f"hidden bay holds {hidden_door}: {'shut' if case.prior[case.hidden] else 'open'}",
                 f"visible answer: {'shut' if case.seen_status else 'open'}"]
        for i, line in enumerate(lines):
            d.text((20, y + 58 + 26 * i), line, font=small, fill="#26384a")
        record["ids"].append(ep["hidden"].id)
        for j, (label, t, kind) in enumerate(cols):
            x = left + j * (pw + gap)
            frame = ep["visible"].targets[t] if kind == "vis" else ep["hidden"].targets[t]
            canvas.paste(panel(frame, dark=kind == "dark"), (x, y))
            if row == 0:
                d.text((x, y - 30), label + ("" if kind != "in" else f"  (t={t})"), font=small, fill="#26384a")
            if kind == "dark":
                d.text((x + 70, y + ph // 2 - 12), "no frame", font=small, fill="#9aa")
    y = top + 2 * (ph + 70)
    d.text((20, y + 20), "Changed pixels", font=big, fill="#a0157a")
    for j, (label, t, kind) in enumerate(cols):
        x = left + j * (pw + gap)
        if kind == "dark":
            continue
        key = "visible" if kind == "vis" else "hidden"
        a, b = eps[0][key].targets[t], eps[1][key].targets[t]
        img, n = diff_panel(a, b)
        canvas.paste(img, (x, y))
        d.text((x, y + ph + 6), f"{n} pixels differ", font=small, fill="#a0157a")
        record["changed_pixels"][label] = n
    canvas.save(path)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _, library = libraries()
    scenes = scene_range(DEV_START, 216, library)
    records = []
    for family, arm, name in (("sign_swap", "partly_covered", "pair_sign_swap.png"),
                              ("history_flip", "repainted", "pair_history_flip.png")):
        scene, a, b = find_pair(family, arm, scenes[3:])
        records.append(draw(family, scene, (a, b), args.out / name))
    (args.out / "pairs_shown.json").write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
