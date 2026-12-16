"""2.5D Tabletop Workbench Renderer for Afterimage-VE (Verifiable Execution).

Renders crisp 96x96x3 RGB frames (and optional upscaled showcase frames) using pure NumPy + PIL.
Enforces exact physical occlusion by construction:
  - When a bay is hidden beneath a closed opaque cover (or a closed notched cover with `seat_fast`),
    the renderer NEVER reads `bay_status[bay]`, guaranteeing 100.0% byte-for-byte pixel equality
    between `SEATED` and `JAMMED` hidden states!
  - Visually encodes socket risk (warm brass tight-tolerance vs. cool brushed-steel wide-guide),
    cover topology (open covers parked in upper tray with guide rails & optional inspection notch),
    and realistic visual distinguishability:
      * `seat_fast` jammed   : subtle 1-px offset + thin dark seam (ambiguous under noise/dimness)
      * `seat_witness` jammed: high-contrast orange witness tab misaligned / red warning exposed
      * `tug_test` popped    : module visibly kicked askew with bright red exposed pins (unmistakable)
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from verifiable_exec.env import (
    AssemblyState, KitSpec,
    EMPTY, SEATED, JAMMED, POPPED,
    MODE_FAST, MODE_WITNESS,
    SOCKET_BRASS,
    bay_is_covered, bay_witness_visible_through_cover,
)

# Color palettes for the 4 procedural module styles
MODULE_PALETTES = (
    ((46, 114, 158), (74, 148, 194), (28, 72, 102)),   # steel blue
    ((42, 134, 120), (70, 168, 152), (24, 86, 76)),    # industrial teal
    ((102, 92, 148), (134, 124, 182), (64, 56, 98)),   # slate violet
    ((84, 122, 86),  (116, 156, 118), (52, 78, 54)),   # pcb olive
)

# Socket palettes: steel (low risk) vs. brass (high risk)
STEEL_OUTER = (132, 142, 154)
STEEL_INNER = (74, 82, 92)
STEEL_HI = (176, 186, 198)

BRASS_OUTER = (188, 148, 68)
BRASS_INNER = (118, 86, 34)
BRASS_HI = (228, 194, 112)


def _clamp_rgb(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return (max(0, min(255, rgb[0])), max(0, min(255, rgb[1])), max(0, min(255, rgb[2])))


def _draw_socket(draw: ImageDraw.ImageDraw, cx: int, cy: int, is_brass: bool, is_top_deck: bool = False):
    """Draw a recessed mechanical bay socket."""
    r = 10 if not is_top_deck else 9
    outer = BRASS_OUTER if is_brass else STEEL_OUTER
    inner = BRASS_INNER if is_brass else STEEL_INNER
    hi = BRASS_HI if is_brass else STEEL_HI

    # Drop shadow
    draw.rectangle([cx - r - 1, cy - r, cx + r + 2, cy + r + 2], fill=(28, 34, 42))
    # Beveled frame
    draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=outer, outline=hi)
    # Recessed cavity
    draw.rectangle([cx - r + 2, cy - r + 2, cx + r - 2, cy + r - 2], fill=inner, outline=(36, 42, 50))
    # Tight tolerance key-notches on brass vs wide guide rail on steel
    if is_brass:
        draw.rectangle([cx - r, cy - 2, cx - r + 2, cy + 2], fill=hi)
        draw.rectangle([cx + r - 2, cy - 2, cx + r, cy + 2], fill=hi)
        # Fine brass contact pins
        for px in (-4, 0, 4):
            draw.rectangle([cx + px - 1, cy - 3, cx + px + 1, cy + 3], fill=(214, 178, 92))
    else:
        draw.line([cx - r + 3, cy, cx + r - 3, cy], fill=(108, 118, 130), width=1)
        for px in (-3, 3):
            draw.rectangle([cx + px - 1, cy - 2, cx + px + 1, cy + 2], fill=(150, 160, 172))


def _draw_module(draw: ImageDraw.ImageDraw, cx: int, cy: int, status: int, mode: int,
                 pal_idx: int, is_top_deck: bool = False):
    """Draw an installed module in `SEATED`, `JAMMED`, or `POPPED` state."""
    base, hi, dark = MODULE_PALETTES[pal_idx % len(MODULE_PALETTES)]
    r = 8 if not is_top_deck else 7

    if status == SEATED:
        dx, dy = 0, 0
    elif status == JAMMED:
        # Subtle physical misalignment: only 1 px offset in fast mode!
        dx, dy = (1, 1) if mode == MODE_FAST else (1, 2)
    elif status == POPPED:
        # Unmistakable mechanical pop-out after tug_test!
        dx, dy = 3, -3
    else:
        return

    x0, y0, x1, y1 = cx - r + dx, cy - r + dy, cx + r + dx, cy + r + dy

    # Exposed red fault seam under POPPED (and faint dark hairline under fast JAMMED)
    if status == POPPED:
        draw.rectangle([cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1], fill=(208, 48, 42))
    elif status == JAMMED and mode == MODE_FAST:
        # Subtle 1-px shadow edge (genuinely ambiguous under sigma=12 sensor noise!)
        draw.line([cx - r, cy - r, cx + r, cy - r], fill=(22, 24, 28), width=1)
        draw.line([cx - r, cy - r, cx - r, cy + r], fill=(22, 24, 28), width=1)

    # Module drop shadow + body
    draw.rectangle([x0 + 1, y0 + 1, x1 + 1, y1 + 1], fill=(24, 28, 34))
    draw.rectangle([x0, y0, x1, y1], fill=base, outline=dark)
    draw.line([x0 + 1, y0 + 1, x1 - 1, y0 + 1], fill=hi, width=1)
    # Center microchip detail
    draw.rectangle([cx - 3 + dx, cy - 3 + dy, cx + 3 + dx, cy + 3 + dy], fill=dark, outline=hi)

    # Witness orientation: high-contrast protruding orange alignment tab at bottom edge!
    if mode == MODE_WITNESS:
        if status == SEATED:
            # Tab seated flush inside green-framed alignment notch -> unmistakable OK!
            draw.rectangle([cx - 4, cy + r - 1, cx + 4, cy + r + 3], fill=(242, 152, 28), outline=(44, 178, 108))
            draw.rectangle([cx - 2, cy + r, cx + 2, cy + r + 2], fill=(255, 212, 92))
        else:
            # Misaligned witness tab exposes bright crimson warning strip -> unmistakable JAM!
            draw.rectangle([cx - 5, cy + r - 1, cx + 5, cy + r + 3], fill=(220, 44, 40), outline=(255, 220, 120))
            draw.rectangle([cx + 1, cy + r, cx + 5, cy + r + 3], fill=(242, 152, 28))


def _cover_bbox(kit: KitSpec, c: int) -> tuple[int, int, int, int]:
    cbays = kit.cover0_bays if c == 0 else kit.cover1_bays
    xs = [kit.bay_centers[b][0] for b in cbays]
    ys = [kit.bay_centers[b][1] for b in cbays]
    return (min(xs) - 13, min(ys) - 13, max(xs) + 13, max(ys) + 13)


def _draw_cover_closed(draw: ImageDraw.ImageDraw, kit: KitSpec, st: AssemblyState, c: int):
    """Draw a closed opaque metallic shroud over `cbays`.

    CRITICAL OCCLUSION GUARANTEE:
      - Reads `st.bay_status` ONLY if `bay_witness_visible_through_cover(kit, st, b)` is True!
      - Otherwise NEVER inspects `st.bay_status`, guaranteeing 100% byte-identical pixels
        between SEATED and JAMMED hidden states!
    """
    x0, y0, x1, y1 = _cover_bbox(kit, c)
    has_notch = kit.cover0_has_notch if c == 0 else kit.cover1_has_notch

    # Heavy drop shadow + beveled metallic shroud
    draw.rectangle([x0 + 2, y0 + 2, x1 + 2, y1 + 2], fill=(22, 26, 32))
    shroud_col = (112, 124, 138) if c == 0 else (102, 116, 130)
    draw.rectangle([x0, y0, x1, y1], fill=shroud_col, outline=(176, 188, 200))
    draw.rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], fill=(94, 106, 120), outline=(66, 76, 88))
    # Four corner hex screws
    for sx in (x0 + 3, x1 - 3):
        for sy in (y0 + 3, y1 - 3):
            draw.rectangle([sx - 1, sy - 1, sx + 1, sy + 1], fill=(196, 204, 212))

    # Inspection notch along the bottom shroud lip (ONLY on notched covers!)
    if has_notch:
        b = kit.cover0_bays[0] if c == 0 else kit.cover1_bays[0]
        cx, cy = kit.bay_centers[b]
        # Cutout window on bottom rim
        draw.rectangle([cx - 5, y1 - 4, cx + 5, y1], fill=(32, 38, 46), outline=(196, 206, 216))
        if bay_witness_visible_through_cover(kit, st, b):
            # ONLY here is the witness tab physically visible through the window!
            if st.bay_status[b] == SEATED:
                draw.rectangle([cx - 3, y1 - 3, cx + 3, y1 - 1], fill=(246, 168, 36))
                draw.rectangle([cx - 1, y1 - 3, cx + 1, y1 - 1], fill=(80, 218, 134))
            else:
                draw.rectangle([cx - 4, y1 - 3, cx + 4, y1 - 1], fill=(226, 46, 42))
                draw.rectangle([cx + 1, y1 - 3, cx + 4, y1 - 1], fill=(246, 168, 36))


def _draw_cover_parked(draw: ImageDraw.ImageDraw, kit: KitSpec, c: int):
    """Draw an open cover parked neatly in the upper tray with a faint dashed guide to its bay(s)."""
    cbays = kit.cover0_bays if c == 0 else kit.cover1_bays
    if not cbays:
        return
    has_notch = kit.cover0_has_notch if c == 0 else kit.cover1_has_notch
    bx0, by0, bx1, by1 = _cover_bbox(kit, c)
    cx = (bx0 + bx1) // 2
    pw = min(14, (bx1 - bx0) // 2)
    px0, py0, px1, py1 = max(4, cx - pw), 6, min(91, cx + pw), 17

    # Subtle alignment rail from parked cover to target bay(s)
    for y_dot in range(py1 + 2, by0 - 1, 4):
        draw.line([cx, y_dot, cx, min(by0 - 1, y_dot + 1)], fill=(96, 110, 126), width=1)
    # Parked shroud icon
    draw.rectangle([px0, py0, px1, py1], fill=(102, 114, 128), outline=(172, 184, 198))
    if has_notch:
        # Visible amber notch marker on parked cover so vision sees Cover 0 has an inspection window!
        draw.rectangle([cx - 4, py1 - 3, cx + 4, py1], fill=(32, 38, 46), outline=(232, 178, 72))
    if c == 0 and kit.bay2_stacked_on_c0:
        # Top-deck mounting ring icon on Cover 0 so vision sees Bay 2 stacks on Cover 0!
        draw.rectangle([cx - 3, py0 + 2, cx + 3, py0 + 6], fill=(144, 156, 170), outline=(218, 224, 232))


def render_state_rgb(kit: KitSpec, st: AssemblyState, size: int = 96) -> np.ndarray:
    """Render clean noiseless RGB frame `(size, size, 3)` uint8 of `(kit, st)`.

    Renders natively at 96x96 and uses crisp nearest-neighbor scaling if `size != 96`
    so showcase renders match exact model pixels with zero blur.
    """
    bg = _clamp_rgb((52 + kit.bench_tint[0], 60 + kit.bench_tint[1], 70 + kit.bench_tint[2]))
    img = Image.new("RGB", (96, 96), bg)
    draw = ImageDraw.Draw(img)

    # Workbench surface border & subtle mat grid
    grid_c = _clamp_rgb((bg[0] + 8, bg[1] + 8, bg[2] + 9))
    for g in range(12, 96, 12):
        draw.line([0, g, 95, g], fill=grid_c, width=1)
        draw.line([g, 22, g, 95], fill=grid_c, width=1)
    # Upper cover tray separator
    draw.rectangle([0, 0, 95, 21], fill=_clamp_rgb((bg[0] - 10, bg[1] - 10, bg[2] - 10)))
    draw.line([0, 21, 95, 21], fill=(92, 104, 118), width=1)

    # Bottom status bar showing bay-2 stacked dependency indicator if stacked & C0 still open
    # Layer 1: Draw base bays (bays 0 & 1, plus bay 2 if NOT stacked on C0)
    base_bays = (0, 1) if kit.bay2_stacked_on_c0 else (0, 1, 2)
    for b in base_bays:
        if bay_is_covered(kit, st, b):
            # Do NOT even draw bay b beneath a closed cover (strict occlusion guarantee!)
            continue
        cx, cy = kit.bay_centers[b]
        _draw_socket(draw, cx, cy, is_brass=(kit.sockets[b] == SOCKET_BRASS), is_top_deck=False)
        if st.bay_status[b] != EMPTY:
            _draw_module(draw, cx, cy, st.bay_status[b], st.bay_mode[b], kit.module_colors[b], is_top_deck=False)

    # Layer 2: Draw covers (either parked in upper tray or closed over bays)
    for c in (0, 1):
        cbays = kit.cover0_bays if c == 0 else kit.cover1_bays
        if not cbays:
            continue
        if st.cover_closed[c]:
            _draw_cover_closed(draw, kit, st, c)
        else:
            _draw_cover_parked(draw, kit, c)

    # Layer 3: If stacked kit, draw Bay 2 socket & module ON TOP OF closed Cover 0!
    if kit.bay2_stacked_on_c0:
        cx2, cy2 = kit.bay_centers[2]
        if st.cover_closed[0]:
            _draw_socket(draw, cx2, cy2, is_brass=(kit.sockets[2] == SOCKET_BRASS), is_top_deck=True)
            if st.bay_status[2] != EMPTY:
                _draw_module(draw, cx2, cy2, st.bay_status[2], st.bay_mode[2], kit.module_colors[2], is_top_deck=True)
        else:
            # Show parked Bay 2 waiting socket indicator in lower-left staging area
            sx, sy = cx2, 75
            _draw_socket(draw, sx, sy, is_brass=(kit.sockets[2] == SOCKET_BRASS), is_top_deck=True)

    # Subtle robot arm indicator arrow at bottom edge aligned to current station
    if st.arm_station >= 0:
        ax = kit.bay_centers[st.arm_station][0]
        draw.polygon([(ax, 88), (ax - 4, 94), (ax + 4, 94)], fill=(214, 222, 232), outline=(44, 52, 64))

    arr = np.asarray(img, dtype=np.uint8)
    if size != 96:
        arr = np.asarray(img.resize((size, size), resample=Image.NEAREST), dtype=np.uint8)
    return arr


def corrupt_camera_rgb(rgb_u8: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic camera noise / illumination shift to `(..., 96, 96, 3)` uint8 frames.

    Modes:
      - `clean`           : exact noiseless render
      - `noisy_dim`       : standard deployment camera (sigma=12 noise + +-18 brightness + 0.90 contrast)
      - `dim_ood`         : unseen shift #1 (-34 darkening + 1-px shift + sigma=13)
      - `bright_blur_ood` : unseen shift #2 (+40 overexposure + 3x3 box blur + 1-px shift + sigma=12)
      - `local_stain_ood` : honest negative control (normal exposure + 18x22 dark grease smear over Bay 0)
    """
    if mode == "clean":
        return rgb_u8.copy()
    x = rgb_u8.astype(np.float32)
    single = (x.ndim == 3)
    if single:
        x = x[None]
    n = x.shape[0]

    if mode == "noisy_dim":
        bright = rng.uniform(-18.0, 18.0, size=(n, 1, 1, 1)).astype(np.float32)
        x = (x - 128.0) * 0.90 + 128.0 + bright
        x += rng.normal(0.0, 12.0, size=x.shape).astype(np.float32)
    elif mode == "dim_ood":
        out = np.empty_like(x)
        dy = rng.integers(-1, 2, size=n)
        dx = rng.integers(-1, 2, size=n)
        for i in range(n):
            out[i] = np.roll(np.roll(x[i], int(dy[i]), axis=0), int(dx[i]), axis=1)
        x = (out - 128.0) * 0.82 + 128.0 - 34.0
        x += rng.normal(0.0, 13.0, size=x.shape).astype(np.float32)
    elif mode == "bright_blur_ood":
        out = np.empty_like(x)
        dy = rng.integers(-1, 2, size=n)
        dx = rng.integers(-1, 2, size=n)
        for i in range(n):
            out[i] = np.roll(np.roll(x[i], int(dy[i]), axis=0), int(dx[i]), axis=1)
        pad = np.pad(out, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        blur = np.zeros_like(out)
        for ry in range(3):
            for rx in range(3):
                blur += pad[:, ry:ry + 96, rx:rx + 96, :]
        x = (blur / 9.0 - 128.0) * 0.85 + 128.0 + 40.0
        x += rng.normal(0.0, 12.0, size=x.shape).astype(np.float32)
    elif mode == "local_stain_ood":
        bright = rng.uniform(-18.0, 18.0, size=(n, 1, 1, 1)).astype(np.float32)
        x = (x - 128.0) * 0.90 + 128.0 + bright
        x += rng.normal(0.0, 12.0, size=x.shape).astype(np.float32)
        x[:, 38:56, 14:36, :] = 28.0 + rng.normal(0.0, 8.0, size=(n, 18, 22, 3)).astype(np.float32)
    else:
        raise ValueError(f"Unknown camera mode: {mode}")

    res = np.clip(np.rint(x), 0, 255).astype(np.uint8)
    return res[0] if single else res
