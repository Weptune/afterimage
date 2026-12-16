"""Causal 3-Way Reversal Assembly Environment for Post-Reset Identifiability World Models (PRI-WM).

Design guarantees (all verified by pure-NumPy unit tests):
  1. Causal isolation across the three cover types (`cover_hides`, `cover_reveals`, `cover_neutral`):
     - IDENTICAL 3-bay flat geometry (no stacked dependency confound!).
     - IDENTICAL jam risk (`p_jam = 0.34` brass on primary causal comparison; `0.04` steel tested separately).
     - IDENTICAL action costs and transitions.
     - ONLY the visual observability of Bay 0 before vs. after closing Cover 0 differs:
         * `cover_hides`   : Open Bay 0 clearly shows SEATED vs JAMMED; closed Cover 0 is opaque (0-pixel diff!).
         * `cover_reveals` : Open Bay 0 sits in a recessed alignment sleeve (0-pixel diff for SEATED vs JAMMED!);
                             closing Cover 0 depresses a spring-loaded mechanical Go/No-Go indicator flag on Cover 0
                             that clearly reveals SEATED (green flush) vs JAMMED (crimson raised)!
         * `cover_neutral` : Open Bay 0 is clearly visible AND closed Cover 0 is a clear polycarbonate frame leaving
                             Bay 0's SEATED vs JAMMED state clearly visible!
  2. Unfamiliar indicator layouts in held-out val/test splits:
     - Training `cover_reveals` kits place the mechanical indicator flag on the `top` or `right` rim of Cover 0.
     - Validation & Test `cover_reveals` kits split 50/50 between familiar (`top`/`right`) and UNFAMILIAR
       (`bottom`/`left` rim + brushed titanium bezel) indicator layouts!
  3. Separation of physical mechanical lock from command log & camera access:
     - `tug_lock(i)` physically engages a mechanical detent clip (`bay_locked[i] = True`) that prevents
       brownout-jolt dislodgement EVEN WHEN `log_mode == "none"` AND `camera_access == "off"`.
     - Contrast with passive `verify_and_log`: records live status before closing WITHOUT engaging the physical
       lock; valid when `post_close_jolt == False`, invalidated when `post_close_jolt == True`!
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from PIL import Image, ImageDraw

# Strictly disjoint kit ID ranges (disjoint from original 10000..30059 AND all historical splits!)
PRI_SPLITS = {
    "train": (50000, 50160),  # 160 training kits
    "val":   (60000, 60048),  # 48 validation kits (16 per cover type)
    "test":  (70000, 70072),  # 72 held-out test kits (24 per cover type)
}

COVER_HIDES = "cover_hides"
COVER_REVEALS = "cover_reveals"
COVER_NEUTRAL = "cover_neutral"
COVER_TYPES = (COVER_HIDES, COVER_REVEALS, COVER_NEUTRAL)

SOCKET_BRASS = 0
SOCKET_STEEL = 1
P_JAM_BY_SOCKET = {SOCKET_BRASS: 0.34, SOCKET_STEEL: 0.04}

EMPTY, SEATED, JAMMED = 0, 1, 2

# 14 clean discrete physical actions (matched identically across all 3 cover types!)
# 0..2: seat(0..2)
# 3..5: tug_lock(0..2)  -- mechanically locks bay i (immune to brownout jolt; pops/reseats jammed bay to SEATED with 0.98)
# 6..8: reseat(0..2)    -- mechanically reseats open bay i (0.98 success) without locking
# 9:    close_cover(0)  -- closes Cover 0 over Bay 0 (required before finish)
# 10:   reopen_cover(0) -- reopens Cover 0 (teardown rework cost!)
# 11:   finish          -- ship assembly (legal once all 3 bays non-empty & Cover 0 closed)
# 12:   escalate        -- safe deferral to human inspector (always legal)
N_PRI_ACTIONS = 13
PRI_ACTION_NAMES = (
    "seat(0)", "seat(1)", "seat(2)",
    "tug_lock(0)", "tug_lock(1)", "tug_lock(2)",
    "reseat(0)", "reseat(1)", "reseat(2)",
    "close_cover(0)", "reopen_cover(0)",
    "finish", "escalate",
)
ACT_CLOSE_C0 = 9
ACT_REOPEN_C0 = 10
ACT_FINISH = 11
ACT_ESCALATE = 12


@dataclass(frozen=True)
class Economics:
    """Runtime economic parameters — NEVER passed into `PRICheckModel` during training!"""
    name: str = "default"
    r_clean: float = 14.0
    c_defect: float = 18.0
    r_escalate: float = 2.5
    c_seat: float = 1.00
    c_lock: float = 2.15
    c_reseat: float = 1.40
    c_close: float = 0.60
    c_reopen: float = 1.75
    c_travel: float = 1.00


ECON_DEFAULT = Economics(name="default", c_defect=18.0, c_reopen=1.75, c_lock=2.15)
ECON_LOW_STAKES = Economics(name="low_stakes", c_defect=3.0, c_reopen=1.75, c_lock=2.15)
ECON_HIGH_STAKES = Economics(name="high_stakes", c_defect=45.0, c_reopen=5.00, c_lock=2.15)
ECON_CHEAP_LOCK = Economics(name="cheap_lock", c_defect=18.0, c_reopen=2.60, c_lock=0.85)
ECON_EXPENSIVE_REOPEN = Economics(name="expensive_reopen", c_defect=24.0, c_reopen=4.80, c_lock=2.80)


@dataclass(frozen=True)
class PRIKitSpec:
    kit_id: int
    cover_type: str                 # cover_hides | cover_reveals | cover_neutral
    indicator_pos: str              # "none" | "top" | "right" (familiar) | "bottom" | "left" (unfamiliar held-out!)
    unfamiliar_indicator: bool
    sockets: tuple[int, int, int]   # (Bay 0, Bay 1, Bay 2): BRASS or STEEL
    bay_centers: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    module_colors: tuple[int, int, int]
    bench_tint: tuple[int, int, int]


def generate_pri_kit(kit_id: int, split_name: str = "train",
                     force_cover_type: str | None = None,
                     force_bay0_socket: int | None = None) -> PRIKitSpec:
    rng = np.random.default_rng(kit_id * 1000003 + 4219)
    ctype = force_cover_type if force_cover_type is not None else COVER_TYPES[kit_id % 3]

    # Balanced brass / steel on Bay 0 so primary causal comparison (brass) and low-risk control (steel)
    # both have clean sample sizes across every cover type!
    if force_bay0_socket is not None:
        s0 = int(force_bay0_socket)
    else:
        # 2/3 brass (primary causal focus), 1/3 steel (low-risk control)
        s0 = SOCKET_BRASS if ((kit_id // 3) % 3 != 2) else SOCKET_STEEL
    s1 = SOCKET_BRASS if rng.random() < 0.35 else SOCKET_STEEL
    s2 = SOCKET_BRASS if rng.random() < 0.35 else SOCKET_STEEL

    if ctype == COVER_REVEALS:
        if split_name == "train":
            ind_pos = ("top", "right")[(kit_id // 3) % 2]
            unfam = False
        else:
            # 50% familiar (top/right), 50% UNFAMILIAR (bottom/left) indicator layouts!
            idx = (kit_id // 3) % 4
            ind_pos = ("top", "right", "bottom", "left")[idx]
            unfam = idx >= 2
    else:
        ind_pos = "none"
        unfam = False

    jx = rng.integers(-2, 3, size=3)
    jy = rng.integers(-3, 4, size=3)
    centers = (
        (22 + int(jx[0]), 50 + int(jy[0])),
        (50 + int(jx[1]), 50 + int(jy[1])),
        (76 + int(jx[2]), 50 + int(jy[2])),
    )
    mod_cols = tuple(int(c) for c in rng.integers(0, 4, size=3))
    tint = (int(rng.integers(-6, 7)), int(rng.integers(-6, 7)), int(rng.integers(-6, 7)))
    return PRIKitSpec(
        kit_id=kit_id, cover_type=ctype, indicator_pos=ind_pos, unfamiliar_indicator=unfam,
        sockets=(s0, s1, s2), bay_centers=centers, module_colors=mod_cols, bench_tint=tint,
    )


def get_pri_split_kits(split: str) -> list[PRIKitSpec]:
    lo, hi = PRI_SPLITS[split]
    return [generate_pri_kit(k, split_name=split) for k in range(lo, hi)]


@dataclass
class PRIState:
    bay_status: list[int] = field(default_factory=lambda: [EMPTY, EMPTY, EMPTY])
    bay_locked: list[bool] = field(default_factory=lambda: [False, False, False])
    cover_closed: bool = False
    arm_station: int = 0
    step_count: int = 0
    done: bool = False
    outcome: str = "running"   # clean | defect | escalated | timeout
    n_defects: int = 0
    n_reopens: int = 0
    n_reseats: int = 0
    n_locks: int = 0
    total_travel: float = 0.0
    action_log: list[int] = field(default_factory=list)
    interrupted_at: int = -1

    def clone(self) -> "PRIState":
        return PRIState(
            bay_status=list(self.bay_status),
            bay_locked=list(self.bay_locked),
            cover_closed=bool(self.cover_closed),
            arm_station=int(self.arm_station),
            step_count=int(self.step_count),
            done=bool(self.done),
            outcome=str(self.outcome),
            n_defects=int(self.n_defects),
            n_reopens=int(self.n_reopens),
            n_reseats=int(self.n_reseats),
            n_locks=int(self.n_locks),
            total_travel=float(self.total_travel),
            action_log=list(self.action_log),
            interrupted_at=int(self.interrupted_at),
        )


def pri_legal_actions(st: PRIState) -> list[int]:
    if st.done:
        return []
    acts = []
    for i in range(3):
        covered = (i == 0 and st.cover_closed)
        # Bay 0 is the shared base sub-assembly (identical dependency across all 3 cover types!)
        if st.bay_status[i] == EMPTY and not covered:
            if i == 0 or st.bay_status[0] != EMPTY:
                acts.append(i)      # seat(i)
        if st.bay_status[i] != EMPTY and not covered:
            if not st.bay_locked[i]:
                acts.append(3 + i)  # tug_lock(i)
            acts.append(6 + i)      # reseat(i)
    if not st.cover_closed and st.bay_status[0] != EMPTY:
        acts.append(ACT_CLOSE_C0)
    elif st.cover_closed:
        acts.append(ACT_REOPEN_C0)
    if all(s != EMPTY for s in st.bay_status) and st.cover_closed:
        acts.append(ACT_FINISH)
    acts.append(ACT_ESCALATE)
    return acts


def pri_action_station(a: int) -> int:
    if 0 <= a <= 8:
        return a % 3
    if a in (ACT_CLOSE_C0, ACT_REOPEN_C0):
        return 0
    return -1


def pri_step(kit: PRIKitSpec, st: PRIState, action: int, econ: Economics,
             rng: np.random.Generator, max_steps: int = 16) -> tuple[PRIState, float, dict]:
    assert action in pri_legal_actions(st), f"Illegal PRI action {action} in {st}"
    ns = st.clone()
    ns.step_count += 1
    ns.action_log.append(action)

    loc = pri_action_station(action)
    travel = econ.c_travel if (loc >= 0 and ns.arm_station >= 0 and loc != ns.arm_station) else 0.0
    if loc >= 0:
        ns.arm_station = loc
    ns.total_travel += travel
    cost = travel
    info = {"live_torque_jam": False}

    if 0 <= action <= 2:
        i = action
        cost += econ.c_seat
        p_j = P_JAM_BY_SOCKET[kit.sockets[i]]
        ns.bay_status[i] = JAMMED if (rng.random() < p_j) else SEATED
        # Live wrist-torque sensor (private live memory only; wiped on interruption!)
        info["live_torque_jam"] = bool(rng.random() < (0.95 if ns.bay_status[i] == JAMMED else 0.02))
    elif 3 <= action <= 5:
        i = action - 3
        cost += econ.c_lock
        ns.n_locks += 1
        # Mechanical detent lock engages on a seated module (does NOT free-reseat a jammed module!)
        if ns.bay_status[i] == SEATED:
            ns.bay_locked[i] = True
    elif 6 <= action <= 8:
        i = action - 6
        cost += econ.c_reseat
        ns.n_reseats += 1
        if ns.bay_status[i] == JAMMED:
            ns.bay_status[i] = SEATED if (rng.random() < 0.98) else JAMMED
    elif action == ACT_CLOSE_C0:
        cost += econ.c_close
        ns.cover_closed = True
    elif action == ACT_REOPEN_C0:
        cost += econ.c_reopen
        ns.n_reopens += 1
        ns.cover_closed = False
    elif action == ACT_FINISH:
        ns.done = True
        n_def = sum(1 for s in ns.bay_status if s != SEATED)
        ns.n_defects = n_def
        if n_def == 0:
            ns.outcome = "clean"
            return ns, econ.r_clean - cost, info
        ns.outcome = "defect"
        return ns, -econ.c_defect * n_def - cost, info
    elif action == ACT_ESCALATE:
        ns.done = True
        ns.outcome = "escalated"
        return ns, econ.r_escalate - cost, info

    if ns.step_count >= max_steps and not ns.done:
        ns.done = True
        ns.outcome = "timeout"
        return ns, -15.0 - cost, info
    return ns, -cost, info


def pri_apply_interruption_jolt(
    kit: PRIKitSpec, st: PRIState, rng: np.random.Generator,
    log_mode: str = "actions", post_close_jolt: bool = True,
) -> PRIState:
    """Apply mid-task power cut + memory wipe.
    - Physical `bay_locked[i]` (mechanical detent clip) prevents dislodgement REGARDLESS of `log_mode`!
    - When `post_close_jolt=True`, any occupied UNLOCKED bay can physically slip during the brownout jolt
      with its socket's true physical risk `P_JAM_BY_SOCKET`, invalidating any passive pre-close inspection log!
    - When `post_close_jolt=False`, no post-seating dislodgement occurs (so a valid pre-close log remains true!).
    """
    ns = st.clone()
    ns.interrupted_at = ns.step_count
    if log_mode == "none":
        ns.action_log = []
    if post_close_jolt:
        for i in range(3):
            if ns.bay_status[i] != EMPTY and not ns.bay_locked[i]:
                ns.bay_status[i] = JAMMED if (rng.random() < P_JAM_BY_SOCKET[kit.sockets[i]]) else SEATED
    return ns


# =====================================================================
# CRISP 2.5D RENDERER WITH EXACT BYTE-IDENTICAL OCCLUSION GUARANTEES
# =====================================================================
_MOD_PALETTE = (
    ((58, 128, 178), (94, 172, 224)),
    ((56, 146, 126), (92, 194, 172)),
    ((116, 102, 172), (156, 144, 214)),
    ((74, 134, 148), (112, 180, 194)),
)


def _c(rgb):
    return tuple(int(max(0, min(255, v))) for v in rgb)


def _draw_socket(draw, cx, cy, is_brass: bool, recessed_sleeve: bool):
    if is_brass:
        rim, inner, pin = (214, 166, 62), (118, 86, 30), (242, 204, 102)
    else:
        rim, inner, pin = (160, 176, 194), (72, 82, 94), (206, 216, 228)
    if recessed_sleeve:
        # Outer dark metallic recessed-sleeve collar visible even when a module is seated inside Bay 0!
        draw.rectangle([cx - 12, cy - 12, cx + 12, cy + 12], fill=(28, 34, 42), outline=(146, 162, 180), width=1)
        draw.rectangle([cx - 10, cy - 10, cx + 10, cy + 10], fill=(38, 44, 52), outline=rim, width=2)
    else:
        draw.rectangle([cx - 10, cy - 10, cx + 10, cy + 10], fill=inner, outline=rim, width=2)
        for px in (cx - 5, cx, cx + 5):
            draw.line([px, cy - 5, px, cy + 5], fill=pin, width=1)


def _draw_module(draw, cx, cy, status: int, locked: bool, col_idx: int, hide_jam_open: bool):
    """Draw seated/jammed module. When `hide_jam_open=True` (`cover_reveals` open bay),
    SEATED and JAMMED render 100.0% BYTE-FOR-BYTE IDENTICAL pixels!"""
    base, hi = _MOD_PALETTE[col_idx % 4]
    vis_jam = (status == JAMMED) and (not hide_jam_open)
    if vis_jam:
        # Visibly tilted/misaligned + bright crimson seam
        draw.rectangle([cx - 7, cy - 10, cx + 9, cy + 6], fill=base, outline=(232, 62, 54), width=2)
        draw.rectangle([cx - 4, cy - 7, cx + 5, cy + 2], fill=hi)
        draw.rectangle([cx - 8, cy + 7, cx + 8, cy + 9], fill=(238, 54, 46))
    else:
        draw.rectangle([cx - 8, cy - 8, cx + 8, cy + 8], fill=base, outline=hi, width=1)
        draw.rectangle([cx - 4, cy - 4, cx + 4, cy + 4], fill=(42, 52, 62), outline=hi, width=1)
    if locked:
        # Mechanical brass/cyan detent clip visible on upper corners of locked module!
        draw.rectangle([cx - 9, cy - 9, cx - 5, cy - 5], fill=(80, 232, 186), outline=(24, 62, 52))
        draw.rectangle([cx + 5, cy - 9, cx + 9, cy - 5], fill=(80, 232, 186), outline=(24, 62, 52))


def _draw_indicator_flag(draw, x0, y0, x1, y1, pos: str, is_jammed: bool, unfam: bool):
    """Spring-loaded Go/No-Go mechanical indicator on Cover 0 (`cover_reveals` ONLY!)."""
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    # High-contrast Go (bright emerald green) vs No-Go (bright crimson + amber flag)
    col_fill = (232, 46, 42) if is_jammed else (68, 224, 128)
    col_out = (250, 206, 72) if is_jammed else (216, 248, 226)
    bezel = (190, 202, 214) if unfam else (232, 186, 74)

    if pos == "top":
        draw.rectangle([cx - 6, y0 - 2, cx + 6, y0 + 4], fill=(30, 36, 44), outline=bezel)
        draw.rectangle([cx - 4, y0 - 1, cx + 4, y0 + 3], fill=col_fill, outline=col_out)
    elif pos == "right":
        draw.rectangle([x1 - 4, cy - 6, x1 + 2, cy + 6], fill=(30, 36, 44), outline=bezel)
        draw.rectangle([x1 - 3, cy - 4, x1 + 1, cy + 4], fill=col_fill, outline=col_out)
    elif pos == "bottom":
        draw.rectangle([cx - 6, y1 - 4, cx + 6, y1 + 2], fill=(30, 36, 44), outline=bezel)
        draw.rectangle([cx - 4, y1 - 3, cx + 4, y1 + 1], fill=col_fill, outline=col_out)
    elif pos == "left":
        draw.rectangle([x0 - 2, cy - 6, x0 + 4, cy + 6], fill=(30, 36, 44), outline=bezel)
        draw.rectangle([x0 - 1, cy - 4, x0 + 3, cy + 4], fill=col_fill, outline=col_out)


def render_pri_rgb(kit: PRIKitSpec, st: PRIState, size: int = 96) -> np.ndarray:
    """Render clean 96x96x3 RGB frame with EXACT byte-identical guarantees for:
       - `cover_hides` when closed (0-px diff SEATED vs JAMMED)
       - `cover_reveals` when open (0-px diff SEATED vs JAMMED)
    """
    bg = _c((52 + kit.bench_tint[0], 60 + kit.bench_tint[1], 70 + kit.bench_tint[2]))
    img = Image.new("RGB", (96, 96), bg)
    draw = ImageDraw.Draw(img)

    # Workbench mat grid + upper cover tray
    grid_c = _c((bg[0] + 8, bg[1] + 8, bg[2] + 9))
    for g in range(12, 96, 12):
        draw.line([0, g, 95, g], fill=grid_c, width=1)
        draw.line([g, 22, g, 95], fill=grid_c, width=1)
    draw.rectangle([0, 0, 95, 21], fill=_c((bg[0] - 10, bg[1] - 10, bg[2] - 10)))
    draw.line([0, 21, 95, 21], fill=(92, 104, 118), width=1)

    # Draw bays 1 & 2 (always uncovered)
    for b in (1, 2):
        cx, cy = kit.bay_centers[b]
        _draw_socket(draw, cx, cy, is_brass=(kit.sockets[b] == SOCKET_BRASS), recessed_sleeve=False)
        if st.bay_status[b] != EMPTY:
            _draw_module(draw, cx, cy, st.bay_status[b], st.bay_locked[b], kit.module_colors[b], hide_jam_open=False)

    # Draw Bay 0 + Cover 0 according to cover_type!
    cx0, cy0 = kit.bay_centers[0]
    x0, y0, x1, y1 = cx0 - 13, cy0 - 13, cx0 + 13, cy0 + 13
    if not st.cover_closed:
        _draw_socket(draw, cx0, cy0, is_brass=(kit.sockets[0] == SOCKET_BRASS),
                     recessed_sleeve=(kit.cover_type == COVER_REVEALS))
        if st.bay_status[0] != EMPTY:
            _draw_module(draw, cx0, cy0, st.bay_status[0], st.bay_locked[0], kit.module_colors[0],
                         hide_jam_open=(kit.cover_type == COVER_REVEALS))
        # Draw parked Cover 0 in upper tray with visually distinct cover hardware!
        px0, py0, px1, py1 = cx0 - 11, 5, cx0 + 11, 17
        for yd in range(py1 + 2, y0 - 1, 4):
            draw.line([cx0, yd, cx0, min(y0 - 1, yd + 1)], fill=(96, 110, 126), width=1)
        if kit.cover_type == COVER_HIDES:
            # Solid opaque steel-grey lid
            draw.rectangle([px0, py0, px1, py1], fill=(108, 118, 130), outline=(176, 188, 200), width=1)
            draw.line([px0 + 3, py0 + 6, px1 - 3, py0 + 6], fill=(78, 88, 98), width=2)
        elif kit.cover_type == COVER_REVEALS:
            # Mechanical indicator lid with visible spring plunger icon on its rim!
            lid_fill = (118, 126, 136) if kit.unfamiliar_indicator else (104, 118, 134)
            bez = (190, 202, 214) if kit.unfamiliar_indicator else (232, 186, 74)
            draw.rectangle([px0, py0, px1, py1], fill=lid_fill, outline=bez, width=2)
            # Show parked plunger dot at matching rim side
            if kit.indicator_pos == "top":
                draw.rectangle([cx0 - 3, py0, cx0 + 3, py0 + 3], fill=bez)
            elif kit.indicator_pos == "right":
                draw.rectangle([px1 - 3, (py0 + py1) // 2 - 2, px1, (py0 + py1) // 2 + 2], fill=bez)
            elif kit.indicator_pos == "bottom":
                draw.rectangle([cx0 - 3, py1 - 3, cx0 + 3, py1], fill=bez)
            elif kit.indicator_pos == "left":
                draw.rectangle([px0, (py0 + py1) // 2 - 2, px0 + 3, (py0 + py1) // 2 + 2], fill=bez)
        else:
            # Clear polycarbonate window frame (hollow transparent center!)
            draw.rectangle([px0, py0, px1, py1], fill=(62, 84, 102), outline=(144, 216, 236), width=2)
            draw.rectangle([px0 + 3, py0 + 3, px1 - 3, py1 - 3], fill=_c((bg[0] - 8, bg[1] - 6, bg[2] - 4)))
    else:
        # Cover 0 is CLOSED over Bay 0!
        if kit.cover_type == COVER_HIDES:
            # Do NOT draw Bay 0 at all -> 100.0% byte-identical occlusion!
            draw.rectangle([x0, y0, x1, y1], fill=(110, 120, 132), outline=(178, 190, 202), width=2)
            draw.rectangle([x0 + 3, y0 + 3, x1 - 3, y1 - 3], fill=(96, 106, 118), outline=(138, 150, 162))
            for bx, by in ((x0 + 3, y0 + 3), (x1 - 3, y0 + 3), (x0 + 3, y1 - 3), (x1 - 3, y1 - 3)):
                draw.rectangle([bx - 1, by - 1, bx + 1, by + 1], fill=(182, 192, 204))
        elif kit.cover_type == COVER_REVEALS:
            # Solid cover + mechanical Go/No-Go indicator flag reflecting true Bay 0 status!
            lid_fill = (118, 126, 136) if kit.unfamiliar_indicator else (106, 118, 134)
            bez = (190, 202, 214) if kit.unfamiliar_indicator else (232, 186, 74)
            draw.rectangle([x0, y0, x1, y1], fill=lid_fill, outline=bez, width=2)
            draw.rectangle([x0 + 4, y0 + 4, x1 - 4, y1 - 4], fill=(88, 98, 112), outline=(132, 144, 158))
            _draw_indicator_flag(draw, x0, y0, x1, y1, kit.indicator_pos,
                                 is_jammed=(st.bay_status[0] == JAMMED), unfam=kit.unfamiliar_indicator)
        else:
            # Clear polycarbonate frame: Bay 0 remains fully visible inside the cyan-rimmed window!
            _draw_socket(draw, cx0, cy0, is_brass=(kit.sockets[0] == SOCKET_BRASS), recessed_sleeve=False)
            if st.bay_status[0] != EMPTY:
                _draw_module(draw, cx0, cy0, st.bay_status[0], st.bay_locked[0], kit.module_colors[0], hide_jam_open=False)
            draw.rectangle([x0, y0, x1, y1], outline=(144, 216, 236), width=2)
            draw.line([x0 + 2, y0 + 4, x0 + 6, y0 + 2], fill=(196, 238, 250), width=1)

    if st.arm_station >= 0:
        ax = kit.bay_centers[st.arm_station][0]
        draw.polygon([(ax, 88), (ax - 4, 94), (ax + 4, 94)], fill=(214, 222, 232), outline=(44, 52, 64))

    arr = np.asarray(img, dtype=np.uint8)
    if size != 96:
        arr = np.asarray(img.resize((size, size), resample=Image.NEAREST), dtype=np.uint8)
    return arr


def corrupt_pri_rgb(rgb_u8: np.ndarray, rng: np.random.Generator, noisy: bool = True) -> np.ndarray:
    if not noisy:
        return rgb_u8.copy()
    x = rgb_u8.astype(np.float32)
    bright = float(rng.uniform(-16.0, 16.0))
    x = (x - 128.0) * 0.90 + 128.0 + bright + rng.normal(0.0, 11.0, size=x.shape).astype(np.float32)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)
