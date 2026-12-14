"""Four doors behind shutters: the simulator shared by the passive, parity and active experiments.

One episode, in camera order (frame indices come from :class:`Timeline`):

1. Reference board. The camera faces an inspection board with four door signs in reading order.
   The first is A, then B, C, D. This is the only definition of the names. Each layout draws
   fresh sign colours and stripe patterns, so a door is recognised by matching it to the board.
2. Early view. The camera turns right to four doors side by side in bays 0..3 (left to right)
   and sees which door stands in each bay. (Some conditions hide this view.)
3. Shutters close and the lights go out. Behind the shutters the doors are moved by a hidden
   sequence of physical operations (carousel steps or two-bay exchanges), padded to a fixed
   number of dark frames, so neither timing nor sensor flags reveal the operation.
4. A latch flashes red at bay f while the shutters are closed: the door in bay f has jammed.
5. In darkness the camera turns back to the board, which shows one or two photographs. Each
   photograph marks a bay on a four-slot strip and shows the sign that bay held at the flash.
6. In darkness the camera turns back to the bays. The doors have been rearranged once more,
   unseen. The shutters open (reveal) and show where every door stands now.
7. The agent sends the repair cart to one bay. Only the jammed door can be repaired; its latch
   turns green.

Learner inputs are the camera frames where the sensor is on, the action tokens and the sensor
flag. Everything else (identities, bays, operations, the answer) is scorer-side truth.

Renderer. Backgrounds come from the vendored raycaster; the board, door signs, latches and cart
are world-space quads projected column by column exactly as in the three-door simulator. The
projection of every quad is computed once per camera pose and cached, so a frame is drawn by
array indexing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations, permutations

import numpy as np

from ._vendor import world_gen

H, W = world_gen.IMG_H, world_gen.IMG_W
N = 4
NAMES = "ABCD"

# ----------------------------------------------------------------------------- actions

WAIT, LEFT, RIGHT = 0, 1, 2
REPAIR = (3, 4, 5, 6)                 # send the cart to bay 0..3
INSPECT = (7, 8)                      # active task: buy photograph option 0 or 1
COMMIT = 9                            # active task: decline to inspect
N_ACTIONS = 10
_RAYCAST_ACTION = {LEFT: 2, RIGHT: 3}

# ----------------------------------------------------------------------------- geometry

CAMERA = (1.6, 6.0)
FACING_BAYS = 0.0
FACING_BOARD = -math.pi / 3
LANES = (4, 5, 6, 7)
ENTRANCE_X = 5.0
DOOR = dict(half=0.42, rows=(0.55, -0.05))
LATCH = dict(half=0.18, rows=(-0.12, -0.40))
_BOARD_DIST = 2.4
BOARD = dict(center=(CAMERA[0] + _BOARD_DIST * math.cos(FACING_BOARD), CAMERA[1] + _BOARD_DIST * math.sin(FACING_BOARD)),
             normal=(math.cos(FACING_BOARD), math.sin(FACING_BOARD)), half=1.22, rows=(0.42, -0.30))
SHUTTER_RGB = (150, 150, 150)
BOARD_RGB, SLOT_RGB, SLOT_MARK_RGB = (46, 46, 54), (92, 92, 100), (245, 245, 245)
LATCH_OFF, LATCH_RED, SPARK, REPAIRED = (60, 60, 64), (235, 30, 30), (255, 230, 90), (40, 220, 90)
CART_RGB = (240, 130, 20)
TEX = 128                              # texture samples across a quad

# Sign appearance. A layout draws four distinct hues and four distinct stripe patterns.
HUES = ((230, 60, 60), (240, 150, 40), (235, 220, 60), (70, 200, 80),
        (60, 210, 215), (70, 110, 240), (160, 80, 230), (240, 110, 190))
PATTERNS = tuple(tuple(int(i in c) for i in range(4)) for c in combinations(range(4), 2))   # 6 patterns


def grid():
    g = np.ones((world_gen.MAP_SIZE, world_gen.MAP_SIZE), dtype=np.uint8)
    g[2:10, 1:5] = 0
    for row in LANES:
        g[row, 5:10] = 0
        g[row, 7] = 1
    return g


GRID = grid()


# ----------------------------------------------------------------------------- layouts

@dataclass(frozen=True)
class Layout:
    seed: int
    palette: int                       # wall colour index
    hues: tuple                        # hue index per identity
    patterns: tuple                    # pattern index per identity
    wait: int = 0                      # extra early-view frames, 0..1
    dark: int = 1                      # extra dark frames after the flash, 1..2
    custom_rgb: tuple | None = None    # shift tests: explicit sign colours per identity (overrides hues)
    cover: float = 0.0                 # shift tests: fraction of every sign hidden by a grey strip (left side)
    yaw: float = 0.0                   # shift tests: camera yaw offset in radians, applied to every pose

    @classmethod
    def from_seed(cls, seed, *, timing=(0, 1), hue_set=None):
        """Appearance draws are independent of ``timing`` (it never touches the generator)."""
        rng = np.random.default_rng([seed, 4004])
        hue_set = tuple(range(len(HUES))) if hue_set is None else tuple(hue_set)
        hues = tuple(int(hue_set[i]) for i in rng.permutation(len(hue_set))[:N])
        patterns = tuple(int(i) for i in rng.permutation(len(PATTERNS))[:N])
        palette = int(rng.integers(len(world_gen.WALL_COLORS)))
        return cls(seed, palette, hues, patterns, int(timing[0]), int(timing[1]))

    def sign(self, ident):
        """Texture (TEX, 3) uint8 of the sign of identity ``ident``."""
        rgb = self.custom_rgb[ident] if self.custom_rgb is not None else HUES[self.hues[ident]]
        return _sign_tex(tuple(rgb), self.patterns[ident], self.cover)


@lru_cache(maxsize=None)
def _sign_tex(color, pattern, cover=0.0):
    u = (np.arange(TEX) + 0.5) / TEX
    bars = np.asarray(PATTERNS[pattern])[np.minimum(3, (u * 4).astype(int))]
    rgb = np.tile(np.asarray(color, float), (TEX, 1))
    rgb[bars == 1] *= 0.38
    edge = (u < 0.06) | (u > 0.94)
    rgb[edge] = 30
    if cover > 0:
        rgb[u < cover] = 205
    return rgb.astype(np.uint8)


# ----------------------------------------------------------------------------- projection cache

def _quad_map(pose, center, normal, half, rows):
    """Per-pixel texture coordinate of a vertical world quad, -1 where it is not visible."""
    x, y, a = pose
    cx, cy = center
    nx, ny = normal
    rx, ry = -ny, nx
    half_h = H // 2
    out = np.full((H, W), -1, np.int16)
    for col in range(W):
        ang = a - world_gen.HALF_FOV + col * world_gen.FOV / W
        dx, dy = math.cos(ang), math.sin(ang)
        denom = dx * nx + dy * ny
        if denom <= 1e-9:
            continue
        t = ((cx - x) * nx + (cy - y) * ny) / denom
        if t <= 0:
            continue
        s = (x + t * dx - cx) * rx + (y + t * dy - cy) * ry
        if abs(s) > half:
            continue
        distance, _ = world_gen.cast_ray(GRID, x, y, ang)
        if distance < t - 1e-6:
            continue
        depth = t * math.cos(ang - a)
        top = math.ceil(half_h - H * rows[0] / depth)
        bottom = math.ceil(half_h - H * rows[1] / depth)
        u = int(min(TEX - 1, (s + half) / (2 * half) * TEX))
        out[max(0, top):max(0, min(H, bottom)), col] = u
    return out


def _key(pose):
    return (round(pose[0], 6), round(pose[1], 6), round(pose[2] % math.tau, 6))


@lru_cache(maxsize=None)
def projection(pose_key):
    pose = pose_key
    maps = dict(board=_quad_map(pose, BOARD["center"], BOARD["normal"], BOARD["half"], BOARD["rows"]))
    for b, row in enumerate(LANES):
        c = (ENTRANCE_X, row + 0.5)
        maps[f"door{b}"] = _quad_map(pose, c, (1.0, 0.0), DOOR["half"], DOOR["rows"])
        maps[f"latch{b}"] = _quad_map(pose, c, (1.0, 0.0), LATCH["half"], LATCH["rows"])
        p = (ENTRANCE_X - 0.35, row + 0.5)
        d = (p[0] - pose[0], p[1] - pose[1])
        n = math.hypot(*d)
        maps[f"cart{b}"] = _quad_map(pose, p, (d[0] / n, d[1] / n), 0.16, (-0.18, -0.5))
    return maps


@lru_cache(maxsize=None)
def background(pose_key, palette):
    return world_gen.render(GRID, palette, *pose_key)


# ----------------------------------------------------------------------------- scenes

@dataclass(frozen=True)
class Scene:
    facing: str                                  # "board" or "bays" (for readers; the pose decides)
    doors: tuple | None = None                   # identity per bay
    shutters: bool = True
    latch: tuple = (LATCH_OFF,) * N
    spark: int | None = None
    board: str = "reference"                     # reference, photo, offer, off
    photo: tuple | None = None                   # (bay, identity)
    offer: tuple | None = None                   # active task: two marked bays and a price tick count
    cart: int | None = None
    route: tuple | None = None                   # active task: wheel slot feeding each bay
    lamp: float | None = None                    # noisy task: reliability gauge (0..1) on the board


def _board_tex(layout, scene):
    t = np.empty((TEX, 3), np.uint8)
    t[:] = BOARD_RGB
    u = (np.arange(TEX) + 0.5) / TEX
    if scene.board == "reference":
        for ident in range(N):
            lo, hi = ident / N + 0.025, (ident + 1) / N - 0.025
            m = (u >= lo) & (u < hi)
            t[m] = layout.sign(ident)[((u[m] - lo) / (hi - lo) * TEX).astype(int)]
    elif scene.board == "photo":
        j, k = scene.photo
        for b in range(N):
            lo, hi = 0.02 + b * 0.085, 0.02 + b * 0.085 + 0.065
            t[(u >= lo) & (u < hi)] = SLOT_MARK_RGB if b == j else SLOT_RGB
        lo, hi = 0.40, 0.98
        m = (u >= lo) & (u < hi)
        t[m] = layout.sign(k)[((u[m] - lo) / (hi - lo) * TEX).astype(int)]
    elif scene.board == "route":
        # One column per bay; the number of bright ticks in a column is (wheel slot + 1).
        for b, slot in enumerate(scene.route):
            base = b / N + 0.03
            for i in range(slot + 1):
                lo = base + 0.02 + i * 0.05
                t[(u >= lo) & (u < lo + 0.03)] = (235, 235, 235)
            t[(u >= (b + 1) / N - 0.02) & (u < (b + 1) / N)] = (20, 20, 24)
    elif scene.board == "cue":
        # Noisy task: an inspection image of an arrangement (four small signs) and a reliability lamp.
        arr, lamp = scene.photo, scene.lamp
        for b, ident in enumerate(arr):
            lo, hi = 0.02 + b * 0.19, 0.02 + b * 0.19 + 0.16
            m = (u >= lo) & (u < hi)
            t[m] = layout.sign(ident)[((u[m] - lo) / (hi - lo) * TEX).astype(int)]
        # Reliability gauge: a white bar whose length is the cue's reliability (fraction of the slot).
        t[(u >= 0.80) & (u < 0.98)] = (70, 70, 76)
        t[(u >= 0.80) & (u < 0.80 + 0.18 * lamp)] = (240, 240, 240)
    elif scene.board == "offer":
        # Two price-tagged options: a slot strip per option with its bay marked, plus price ticks.
        bays, ticks = scene.offer
        for o, bay in enumerate(bays):
            base = 0.03 + o * 0.5
            for b in range(N):
                lo = base + b * 0.085
                t[(u >= lo) & (u < lo + 0.065)] = SLOT_MARK_RGB if b == bay else SLOT_RGB
            for i in range(ticks):
                lo = base + 0.36 + i * 0.03
                t[(u >= lo) & (u < lo + 0.018)] = (250, 200, 40)
    return t


def render(layout, scene, pose):
    key = _key(pose)
    frame = background(key, layout.palette).copy()
    maps = projection(key)

    def paint(name, tex):
        m = maps[name]
        sel = m >= 0
        if sel.any():
            frame[sel] = tex[m[sel]]
    if scene.board != "off":
        paint("board", _board_tex(layout, scene))
    else:
        paint("board", np.tile(np.asarray(BOARD_RGB, np.uint8), (TEX, 1)))
    shutter = np.tile(np.asarray(SHUTTER_RGB, np.uint8), (TEX, 1))
    u = (np.arange(TEX) + 0.5) / TEX
    for b in range(N):
        if scene.doors is None or scene.shutters:
            paint(f"door{b}", shutter)
        else:
            paint(f"door{b}", layout.sign(scene.doors[b]))
        lt = np.tile(np.asarray(scene.latch[b], np.uint8), (TEX, 1))
        if scene.spark == b:
            lt[(u > 0.3) & (u < 0.7)] = SPARK
        paint(f"latch{b}", lt)
    if scene.cart is not None:
        paint(f"cart{scene.cart}", np.tile(np.asarray(CART_RGB, np.uint8), (TEX, 1)))
    return frame


# ----------------------------------------------------------------------------- permutations and moves

def parity(p):
    return sum(p[i] > p[j] for i, j in combinations(range(len(p)), 2)) % 2


ALL = tuple(permutations(range(N)))
EVEN = tuple(p for p in ALL if parity(p) == 0)
ROTATIONS = tuple(tuple((i + r) % N for i in range(N)) for r in range(N))


def apply_move(doors, move):
    """One physical operation behind the shutters. ``("rot",)`` turns the carousel one step
    (bay i receives the door from bay i+1); ``("swap", a, b)`` exchanges two bays; ``("noop",)``."""
    d = list(doors)
    if move[0] == "rot":
        return tuple(d[(i + 1) % N] for i in range(N))
    if move[0] == "swap":
        a, b = move[1], move[2]
        d[a], d[b] = d[b], d[a]
        return tuple(d)
    if move[0] == "noop":
        return tuple(d)
    raise ValueError(move)


def compose(doors, g):
    """Arrangement after hidden permutation g: bay i receives the door from bay g[i]."""
    return tuple(doors[g[i]] for i in range(N))


def moves_for(g, kind, length):
    """Physical operation sequence realising permutation g, padded with no-ops to ``length``."""
    if kind == "rot":
        r = g[0]
        assert g == tuple((i + r) % N for i in range(N)), "not a rotation"
        ops = [("rot",)] * r
    else:
        # Selection sort into transpositions: target[i] = g[i]; swap positions to build it.
        cur = list(range(N))
        ops = []
        for i in range(N):
            if cur[i] != g[i]:
                k = cur.index(g[i])
                ops.append(("swap", i, k))
                cur[i], cur[k] = cur[k], cur[i]
    if len(ops) > length:
        raise ValueError("hidden interval too short")
    return tuple(ops) + (("noop",),) * (length - len(ops))


# ----------------------------------------------------------------------------- cases and timeline

HIDDEN = 4                       # dark frames during which hidden operations happen


@dataclass(frozen=True)
class Case:
    early: tuple                     # identity per bay at the early view
    moves: tuple                     # hidden physical operations (length HIDDEN)
    fault: int                       # bay f that flashes
    photo_bays: tuple                # bays photographed, in display order
    now: tuple                       # identity per bay at the reveal
    early_visible: bool = True
    task: str = "parity"

    @property
    def at_fault(self):
        d = self.early
        for m in self.moves:
            d = apply_move(d, m)
        return d

    @property
    def photos(self):
        a = self.at_fault
        return tuple((b, a[b]) for b in self.photo_bays)

    @property
    def jammed(self):
        return self.at_fault[self.fault]

    @property
    def repair_bay(self):
        return self.now.index(self.jammed)

    @property
    def hidden_perm(self):
        """g with at_fault = compose(early, g)."""
        a = self.at_fault
        return tuple(self.early.index(a[i]) for i in range(N))

    @property
    def id(self):
        e = "".join(NAMES[i] for i in self.early)
        n = "".join(NAMES[i] for i in self.now)
        ph = "".join(f"{b}{NAMES[k]}" for b, k in self.photos)
        return f"{self.task}-e{e}{'' if self.early_visible else 'h'}-g{''.join(map(str, self.hidden_perm))}-f{self.fault}-p{ph or 'none'}-n{n}"


@dataclass(frozen=True)
class Timeline:
    """Frame indices for one layout timing and number of photographs."""
    wait: int
    dark: int
    n_photos: int

    @property
    def view(self):        # first frame facing the doors
        return 5

    @property
    def shutter(self):
        return self.view + 2 + self.wait

    @property
    def flash(self):
        return self.shutter + 1 + HIDDEN

    @property
    def board_turn(self):
        return self.flash + 2 + self.dark

    @property
    def photo(self):       # first photograph frame
        return self.board_turn + 4

    @property
    def reveal(self):
        return self.photo + 2 * self.n_photos + 4

    @property
    def decision(self):
        return self.reveal + 1

    @property
    def length(self):      # number of actions; frames are length + 1
        return self.decision + 3


def timeline(layout, case):
    return Timeline(layout.wait, layout.dark, len(case.photo_bays))


def schedule(tl, repair):
    """Actions and sensor flags shared by every case with this timeline and repair choice."""
    a = [WAIT] + [RIGHT] * 4
    a += [WAIT] * (tl.shutter - len(a))
    a += [WAIT] * (tl.flash - len(a))
    a += [WAIT] * (tl.board_turn - len(a))
    a += [LEFT] * 4
    a += [WAIT] * (tl.reveal - 4 - len(a))
    a += [RIGHT] * 4
    assert len(a) == tl.reveal
    a += [REPAIR[repair]]
    a += [WAIT] * (tl.length - len(a))
    seen = np.zeros(tl.length + 1, bool)
    seen[:tl.shutter] = True
    seen[tl.flash:tl.flash + 2] = True
    seen[tl.photo:tl.photo + 2 * tl.n_photos] = True
    seen[tl.reveal] = True
    seen[tl.decision + 1:] = True                   # executed consequence
    return np.asarray(a, np.uint8), seen


def scene_at(tl, case, t, repair):
    if t < tl.view - 1:
        return Scene("board", case.early, True, board="reference")
    if t < tl.shutter:
        return Scene("bays", case.early, not case.early_visible, board="reference")
    if t < tl.flash:
        k = t - tl.shutter            # hidden operations happen at frames shutter+1 .. shutter+HIDDEN
        d = case.early
        for m in case.moves[:max(0, k)]:
            d = apply_move(d, m)
        return Scene("bays", d, True, board="off")
    a = case.at_fault
    if t < tl.flash + 2:
        latch = [LATCH_OFF] * N
        latch[case.fault] = LATCH_RED
        return Scene("bays", a, True, tuple(latch), case.fault, board="off")
    if t < tl.photo:
        return Scene("board", a, True, board="off")
    if t < tl.photo + 2 * tl.n_photos:
        return Scene("board", case.now, True, board="photo", photo=case.photos[(t - tl.photo) // 2])
    if t <= tl.reveal:
        return Scene("bays", case.now, t < tl.reveal, board="off")
    k = t - tl.decision
    latch = [LATCH_OFF] * N
    if k >= 1 and case.now[repair] == case.jammed:
        latch[repair] = REPAIRED
    return Scene("bays", case.now, False, tuple(latch), board="off", cart=repair)


@dataclass
class Episode:
    layout: Layout
    case: Case
    repair: int
    actions: np.ndarray
    visible: np.ndarray
    targets: np.ndarray            # rendered frames (scorer and prediction targets)
    inputs: np.ndarray             # frames with the sensor off zeroed
    poses: list
    scenes: list = field(repr=False)
    timeline: Timeline = None

    @property
    def id(self):
        return f"{self.layout.seed}-w{self.layout.wait}d{self.layout.dark}-{self.case.id}-r{self.repair}"

    @property
    def success(self):
        return self.case.now[self.repair] == self.case.jammed


def build(layout, case, repair=0):
    tl = timeline(layout, case)
    actions, seen = schedule(tl, repair)
    pose = (*CAMERA, (FACING_BOARD + layout.yaw) % math.tau)
    poses = [pose]
    for act in actions:
        if act in _RAYCAST_ACTION:
            pose = world_gen.apply_action(GRID, *pose, _RAYCAST_ACTION[int(act)])
        poses.append(pose)
    scenes = [scene_at(tl, case, t, repair) for t in range(tl.length + 1)]
    targets = np.stack([render(layout, s, p) for s, p in zip(scenes, poses)])
    inputs = np.where(seen[:, None, None, None], targets, 0).astype(np.uint8)
    return Episode(layout, case, repair, actions, seen, targets, inputs, poses, scenes, tl)
