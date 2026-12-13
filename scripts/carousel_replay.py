"""Paired replay and opening figure: same odds, same photograph, different door to repair.

Two histories on the same layout differ only in the carousel view (cyclic order A->B->C versus
A->C->B). The flash, the fault photograph and the final arrangement are pixel-identical. The
camera panels are exactly the 64 x 48 frames a model would receive. Everything else (the list
of possible arrangements, probabilities, door letters, the answer) is annotation.

Selection rule: the first development layout at 7,300,000, flash at bay 2, photograph of bay 1
showing A, both carousel starts at bay 0 = A, final arrangement C, A, B (left to right).
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from afterimage.carousel_doors import (NAMES, Case, arrangement, build, compatible_worlds, jammed_posterior, layout_range,
                                       libraries, repair_outcome)

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
INK, MUTED, ACCENT, RED, GREEN, GOLD = "#15253a", "#56667a", "#2a62b8", "#c0262d", "#1d7a3e", "#b07a00"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def pair(layout, fault_bay=2, clue_bay=1, clue_id=0, now=(2, 0, 1)):
    cases = []
    for order in (+1, -1):
        r = (clue_id - order * clue_bay) % 3
        start = 0
        turn = [d for d in range(3) if arrangement(start, order)[d] == arrangement(r, order)[0]][0]
        c0 = Case(order, start, turn, fault_bay, clue_bay, (0, 1, 2))
        final = tuple(c0.at_fault.index(now[i]) for i in range(3))
        cases.append(Case(order, start, turn, fault_bay, clue_bay, final))
    return cases


def camera(frame, visible, scale):
    img = Image.fromarray(frame).resize((64 * scale, 48 * scale), Image.NEAREST)
    if not visible:
        img = Image.new("RGB", img.size, "#101318")
        d = ImageDraw.Draw(img)
        d.text((img.width // 2 - 50, img.height // 2 - 12), "vision off", font=font(20), fill="#8a94a6")
    return img


def phase(layout, t):
    if t < layout.view - 1:
        return "Reference board: the first sign is A, the second B, the third C"
    if t < layout.shutter:
        return "The carousel: read the doors left to right, wrapping around"
    if t < layout.flash:
        return "Shutters close, lights out. The carousel turns by an unseen amount"
    if t < layout.flash + 2:
        return "A latch flashes at the right-hand bay (bay 2). Which door was there?"
    if t < layout.photo:
        return "Dark again"
    if t < layout.photo + 2:
        return "Fault photograph: at the moment of the flash, the MIDDLE bay held this door"
    if t < layout.reveal:
        return "The doors are rearranged once more, unseen"
    if t == layout.reveal:
        return "Shutters open: where is every door now?"
    return "The repair cart drives to the chosen bay"


def belief_panel(layout, case, t, width=560):
    img = Image.new("RGB", (width, 210), "white")
    d = ImageDraw.Draw(img)
    order_seen = t >= layout.view
    flash_seen = t >= layout.flash
    photo_seen = t >= layout.photo
    if not order_seen:
        d.text((10, 8), "Waiting for the carousel view", font=font(17), fill=MUTED)
        return img
    s = case.order
    d.text((10, 6), f"Carousel order seen: {'A -> B -> C' if s > 0 else 'A -> C -> B'}", font=font(18, True), fill=INK)
    if not flash_seen:
        return img
    d.text((10, 36), "Possible arrangements at the flash (bays 0, 1, 2):", font=font(16), fill=MUTED)
    solved = t > layout.reveal                      # keep the answer hidden until the viewer's turn has passed
    clue = case.clue if solved else None
    for i, r in enumerate(range(3)):
        a = arrangement(r, s)
        ok = clue is None or a[clue[0]] == clue[1]
        x = 14 + i * 180
        d.rectangle([x, 62, x + 160, 100], outline=GREEN if (ok and solved) else "#c9d1dc", width=3 if ok and solved else 1,
                    fill="white" if ok else "#f1f1f1")
        txt = "  ".join(NAMES[v] for v in a)
        d.text((x + 34, 68), txt, font=font(22, True), fill=INK if ok else "#b5bcc6")
        if not ok:
            d.line([x + 6, 81, x + 154, 81], fill=RED, width=3)
    post = jammed_posterior(s, case.fault_bay, clue)
    label = "Probability that each door jammed:" if solved or not photo_seen else \
        "The photograph rules some arrangements out. Which remain?"
    d.text((10, 112), label, font=font(16), fill=MUTED)
    for i in range(3):
        x = 14 + i * 180
        h = int(48 * post[i])
        d.rectangle([x + 40, 196 - h, x + 100, 196], fill=GOLD if post[i] > 0.9 else "#8fa6c8")
        d.text((x + 10, 172), NAMES[i], font=font(20, True), fill=INK)
        d.text((x + 108, 176), f"{post[i]:.2f}", font=font(15), fill=INK)
    return img


def frames_for(layout, cases, out_dir):
    eps = [build(layout, c, f"repair_{c.repair_bay}") for c in cases]
    W, H = 1280, 760
    n = 0
    for t in range(layout.outcome + 2):
        img = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(img)
        d.text((30, 16), "Same odds, same photograph, different door to repair", font=font(30, True), fill=INK)
        d.text((30, 60), phase(layout, t), font=font(21), fill=ACCENT)
        for col, (c, e) in enumerate(zip(cases, eps)):
            x = 30 + col * 630
            d.text((x, 98), f"History {col + 1}", font=font(20, True), fill=INK)
            img.paste(camera(e.targets[t], e.visible[t], 6), (x, 126))
            d.text((x + 392, 130), f"camera step {t:2d}", font=font(14), fill=MUTED)
            d.text((x + 392, 150), "(model input)", font=font(14), fill=MUTED)
            img.paste(belief_panel(layout, c, t), (x, 424))
            if t > layout.reveal:
                o = repair_outcome(layout, c, c.repair_bay)
                d.text((x, 640), f"Jammed: {NAMES[c.jammed]}. It now sits in bay {c.repair_bay}.", font=font(19, True), fill=GREEN)
                d.text((x, 668), "Cart sent there: latch repaired (turns green)." if o["repaired"] else "", font=font(17), fill=GREEN)
        reps = 3 if t < layout.view - 1 else 4
        for _ in range(reps):
            img.save(out_dir / f"{n:04d}.png"); n += 1
        if t == layout.photo + 1 or t == layout.reveal:
            d.rectangle([30, 690, 1250, 748], fill="#fff4d6")
            msg = ("Pause: both histories now share the flash and this photograph. Is the jammed door the same?"
                   if t == layout.photo + 1 else "Your turn: which bay must the cart go to in each history?")
            d.text((46, 704), msg, font=font(21, True), fill=INK)
            for _ in range(24):
                img.save(out_dir / f"{n:04d}.png"); n += 1
    return n, eps


def opening_figure(layout, cases, path):
    eps = [build(layout, c, f"repair_{c.repair_bay}") for c in cases]
    s = 4
    cols = [("reference board: A, B, C", 1), ("carousel view", layout.view), ("flash at bay 2", layout.flash), ("fault photograph", layout.photo),
            ("shutters open", layout.reveal), ("repair", layout.outcome)]
    W = 230 + len(cols) * (64 * s + 12) + 20
    img = Image.new("RGB", (W, 2 * (48 * s + 70) + 120), "white")
    d = ImageDraw.Draw(img)
    d.text((20, 14), "Two histories, identical odds and the identical photograph, but different doors to repair",
           font=font(24, True), fill=INK)
    d.text((20, 50), "Only the carousel view differs in pixels. Before the photograph each door has probability 1/3 in both rows.",
           font=font(17), fill=MUTED)
    for row, (c, e) in enumerate(zip(cases, eps)):
        y = 100 + row * (48 * s + 70)
        d.text((20, y + 40), f"Order {'A->B->C' if c.order > 0 else 'A->C->B'}", font=font(20, True), fill=INK)
        d.text((20, y + 72), "P(jammed) before photo:", font=font(14), fill=MUTED)
        d.text((20, y + 92), "A 1/3  B 1/3  C 1/3", font=font(15, True), fill=INK)
        d.text((20, y + 122), f"jammed: {NAMES[c.jammed]}", font=font(18, True), fill=GREEN)
        d.text((20, y + 148), f"repair bay {c.repair_bay}", font=font(18, True), fill=GREEN)
        for k, (label, t) in enumerate(cols):
            x = 230 + k * (64 * s + 12)
            img.paste(Image.fromarray(e.targets[t]).resize((64 * s, 48 * s), Image.NEAREST), (x, y))
            if row == 0:
                d.text((x, y - 26), label, font=font(16), fill=MUTED)
            if row == 1 and k != 1 and k < len(cols) - 1:
                same = np.array_equal(eps[0].targets[t], eps[1].targets[t])
                if True:
                    d.text((x, y + 48 * s + 6), "identical to history 1" if same else "differs", font=font(14),
                           fill=MUTED if same else RED)
    img.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _, library = libraries()
    layout = layout_range(7_300_000, 1, library)[0]
    cases = pair(layout)
    assert cases[0].jammed != cases[1].jammed and cases[0].clue == cases[1].clue and cases[0].now == cases[1].now
    tmp = Path(tempfile.mkdtemp())
    n, eps = frames_for(layout, cases, tmp)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "6", "-i", str(tmp / "%04d.png"), "-c:v", "libx264",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", str(args.out / "carousel_pair_replay.mp4")], check=True)
    opening_figure(layout, cases, args.out / "carousel_opening.png")
    trace = dict(layout=layout.seed, selection=__doc__.strip().splitlines()[-2:], seconds=n / 6,
                 histories=[dict(id=f"{layout.seed}-{c.id}", order=c.order, before=[NAMES[i] for i in c.before],
                                 at_fault=[NAMES[i] for i in c.at_fault], photo=dict(bay=c.clue[0], door=NAMES[c.clue[1]]),
                                 now=[NAMES[i] for i in c.now], jammed=NAMES[c.jammed], repair_bay=c.repair_bay,
                                 actions=e.actions.tolist(), visible=e.visible.astype(int).tolist())
                            for c, e in zip(cases, eps)],
                 differing_frames=[int(t) for t in np.where(np.any(eps[0].inputs != eps[1].inputs, axis=(1, 2, 3)))[0]])
    (args.out / "carousel_pair_trace.json").write_text(json.dumps(trace, indent=1))
    print(json.dumps({k: v for k, v in trace.items() if k != "histories"}, indent=1))


if __name__ == "__main__":
    main()
