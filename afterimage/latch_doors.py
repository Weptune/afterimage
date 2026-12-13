"""Which door jammed? A latch fault seen before the agent can know whose latch it was.

The camera stands in front of two side-by-side bays holding doors A and B. Their signs are
behind gray shutters. A latch lamp flashes red at the left or right bay: one latch jammed.
Vision goes dark, and the doors may exchange bays. A fault recorder on the pillar between
the bays then lights. It shows a left-bay arrow next to a copy of the sign of the door that
occupied the **left bay when the fault happened**. The shutters open and show where A and B
are now. The agent turns one step toward a bay, which sends a cart through it. An intact
door slides open and the cart passes. A jammed door stays shut, its latch lamp turns red
and the cart stops.

    fault left,  recorder shows A  ->  A jammed  ->  send the cart through B's bay
    fault left,  recorder shows B  ->  B jammed  ->  A
    fault right, recorder shows A  ->  B jammed  ->  A
    fault right, recorder shows B  ->  A jammed  ->  B

Equivalently: go to the bay whose sign matches the recorder exactly when the fault was on the
right. A separate service lamp, seen only at the start, is an unrelated fact that the clue must
not change; an occasional query turns back to it in darkness.

Learner inputs are ``inputs`` (frames where ``visible``), ``actions`` and ``visible``. All other
fields are scorer-side truth. Doors are 0 = A and 1 = B; bays are 0 = left and 1 = right
(left in the camera image when facing the bays).
"""

from dataclasses import dataclass
import math

import numpy as np

from ._vendor import world_gen
from .environment import Action
from .painted_route import glyph_sets

H, W = world_gen.IMG_H, world_gen.IMG_W
CAMERA = (2.4, 5.5)
FACING_BAYS = 0.0
FACING_LAMP = math.pi / 4
LANES = (4, 6)                 # grid rows of the left and right bay lanes
DOOR_COL = 6
ENTRANCE_X = 5.0
SIGN_HALF, SIGN_ROWS = 0.40, (0.45, 0.12)
LATCH = dict(offset=0.28, half=0.18, rows=(-0.12, -0.50))
PANEL = dict(center=5.5, half=0.42, rows=(0.30, -0.08))
LAMP = dict(center=(4.0, 8.0), half=0.30, rows=(0.30, -0.05))
SHUTTER_RGB = (150, 150, 150)
LATCH_OFF, LATCH_RED, SPARK = (60, 60, 64), (235, 30, 30), (255, 230, 90)
PANEL_OFF, ARROW_RGB = (38, 38, 44), (245, 245, 245)
LAMP_ON, LAMP_OFF = (255, 214, 64), (72, 66, 52)
CART_RGB = (240, 130, 20)
LENGTH = 22
CONTEXT = 24
TIMINGS = tuple((p, w, d) for p in range(3) for w in range(2) for d in (2, 3))
QUERIES = ("send_left", "send_right", "lamp")
CASE_ORDER = ("fault_left_A", "fault_left_B", "fault_right_A", "fault_right_B")


@dataclass(frozen=True)
class Layout:
    """Everything shared by the 16 cases of one base layout."""
    seed: int
    palette: int
    shapes: tuple
    colors: tuple
    pre_wait: int
    settle: int
    dark: int

    @classmethod
    def from_seed(cls, seed, library, *, timing=None):
        rng = np.random.default_rng([seed, 4242])
        rows = rng.choice(len(library), 2, replace=False)
        shapes = tuple(tuple(int(v) for v in library[r]) for r in rows)
        colors = []
        for channel in rng.choice(3, 2, replace=False):
            rgb = rng.integers(55, 156, size=3)
            rgb[channel] = rng.integers(216, 256)
            colors.append(tuple(int(v) for v in rgb))
        p, w, d = TIMINGS[int(rng.integers(len(TIMINGS)))] if timing is None else timing
        return cls(seed, int(rng.integers(len(world_gen.WALL_COLORS))), shapes, tuple(colors), p, w, d)

    # Frame indices on the shared schedule.
    @property
    def facing(self):
        return self.pre_wait + 3

    @property
    def event(self):
        return self.facing + self.settle + 1

    @property
    def dark_start(self):
        return self.event + 3

    @property
    def clue(self):
        return self.dark_start + self.dark

    @property
    def reveal(self):
        return self.clue + 3

    @property
    def decision(self):
        return self.reveal + 1

    @property
    def outcome(self):
        return self.decision + 1      # the cart meets the door: it opens, or stays shut with a red latch

    @property
    def lamp_query(self):
        return self.reveal + 3


@dataclass(frozen=True)
class Case:
    fault_bay: int        # 0 left, 1 right: where the latch jammed
    left_at_fault: int    # door (0 A, 1 B) in the left bay when the fault happened
    swap: int             # 1 if the doors exchanged bays in the dark
    lamp: int             # unrelated service lamp, 1 on

    @property
    def jammed(self):
        """Exact reference: the occupant of the fault bay at fault time."""
        return self.left_at_fault if self.fault_bay == 0 else 1 - self.left_at_fault

    @property
    def safe(self):
        return 1 - self.jammed

    def occupant(self, bay, after):
        door = self.left_at_fault if bay == 0 else 1 - self.left_at_fault
        return door ^ self.swap if after else door

    @property
    def safe_bay(self):
        return 0 if self.occupant(0, True) == self.safe else 1

    @property
    def name(self):
        return f"fault_{'left' if self.fault_bay == 0 else 'right'}_{'AB'[self.left_at_fault]}"


CASES = tuple(Case(f, l, s, m) for f in range(2) for l in range(2) for s in range(2) for m in range(2))


def enumerate_assignments(fault_bay=None, left_at_fault=None):
    """All (jammed door) values consistent with the evidence supplied so far, with equal weight."""
    out = {}
    for f in range(2):
        for l in range(2):
            if fault_bay is not None and f != fault_bay:
                continue
            if left_at_fault is not None and l != left_at_fault:
                continue
            j = Case(f, l, 0, 0).jammed
            out[j] = out.get(j, 0) + 1
    total = sum(out.values())
    return {"A": out.get(0, 0) / total, "B": out.get(1, 0) / total}


def joint_status(fault_bay=None, left_at_fault=None):
    """Exact joint belief over (neither, A only, B only, both jammed). One jam is guaranteed."""
    m = enumerate_assignments(fault_bay, left_at_fault)
    return (0.0, m["A"], m["B"], 0.0)


def grid_for(door_open):
    grid = np.ones((world_gen.MAP_SIZE, world_gen.MAP_SIZE), dtype=np.uint8)
    grid[3:8, 1:5] = 0
    for bay, row in enumerate(LANES):
        grid[row, 5:11] = 0
        grid[row, DOOR_COL] = 0 if door_open[bay] else 1
    return grid


def _billboard(frame, grid, pose, center, normal, half, rows, paint):
    """Draw a world-space vertical quad; ``paint(u)`` gives an RGB per column (u in [0, 1])."""
    x, y, a = pose
    cx, cy = center
    nx, ny = normal
    rx, ry = -ny, nx
    half_h = H // 2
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
        distance, _ = world_gen.cast_ray(grid, x, y, ang)
        if distance < t - 1e-6:
            continue
        depth = t * math.cos(ang - a)
        top = math.ceil(half_h - H * rows[0] / depth)
        bottom = math.ceil(half_h - H * rows[1] / depth)
        color = paint((s + half) / (2 * half))
        if color is not None:
            frame[max(0, top):max(0, min(H, bottom)), col] = color


def _sign_paint(shape, color):
    bars = np.asarray(shape)
    dim = np.arange(3) != int(np.argmax(color))

    def paint(u):
        ink = bars[min(len(bars) - 1, int(u * len(bars)))]
        rgb = np.array(color, dtype=float)
        rgb[dim] = rgb[dim] * 0.28 + 139 * ink
        return np.floor(rgb).astype(np.uint8)
    return paint


def _sprite(frame, grid, pose, position, half, rows, rgb):
    """Camera-facing box sprite standing on the floor (the cart)."""
    x, y, a = pose
    px, py = position
    dx, dy = px - x, py - y
    normal = (dx / math.hypot(dx, dy), dy / math.hypot(dx, dy))
    _billboard(frame, grid, pose, position, normal, half, rows, lambda u: np.array(rgb, np.uint8))


@dataclass
class Scene:
    """Everything visible at one time step."""
    door_order: tuple            # door in (left, right) bay
    door_open: tuple = (False, False)
    shutters: bool = True
    latch: tuple = (LATCH_OFF, LATCH_OFF)
    spark: int | None = None
    panel: int | None = None     # door whose sign the recorder shows, or None when dark
    cart: tuple | None = None


def render(layout, case, scene, pose):
    grid = grid_for(scene.door_open)
    frame = world_gen.render(grid, layout.palette, *pose)
    # Service lamp on the south wall, seen only from the starting heading.
    _billboard(frame, grid, pose, LAMP["center"], (0.0, 1.0), LAMP["half"], LAMP["rows"],
               lambda u: np.array(LAMP_ON if case.lamp else LAMP_OFF, np.uint8))
    for bay, row in enumerate(LANES):
        center = (ENTRANCE_X, row + 0.5)
        door = scene.door_order[bay]
        paint = (lambda u: np.array(SHUTTER_RGB, np.uint8)) if scene.shutters else \
            _sign_paint(layout.shapes[door], layout.colors[door])
        _billboard(frame, grid, pose, center, (1.0, 0.0), SIGN_HALF, SIGN_ROWS, paint)
        # Latch lamp at the pillar side of each entrance.
        side = 1 if bay == 0 else -1
        latch_center = (ENTRANCE_X, row + 0.5 + side * LATCH["offset"])
        rgb = scene.latch[bay]
        sparks = scene.spark == bay

        def latch_paint(u, rgb=rgb, sparks=sparks):
            if sparks and 0.3 < u < 0.7:
                return np.array(SPARK, np.uint8)
            return np.array(rgb, np.uint8)
        _billboard(frame, grid, pose, latch_center, (1.0, 0.0), LATCH["half"], LATCH["rows"], latch_paint)
    # Fault recorder on the pillar face between the bays.
    if scene.panel is None:
        _billboard(frame, grid, pose, (ENTRANCE_X, PANEL["center"]), (1.0, 0.0), PANEL["half"], PANEL["rows"],
                   lambda u: np.array(PANEL_OFF, np.uint8))
    else:
        sign = _sign_paint(layout.shapes[scene.panel], layout.colors[scene.panel])

        def panel_paint(u):
            if u < 0.3:                                    # left-pointing arrow: the left bay
                return np.array(ARROW_RGB if 0.08 < u < 0.24 else PANEL_OFF, np.uint8)
            return sign((u - 0.3) / 0.7)
        _billboard(frame, grid, pose, (ENTRANCE_X, PANEL["center"]), (1.0, 0.0), PANEL["half"], PANEL["rows"],
                   panel_paint)
    if scene.cart is not None:
        _sprite(frame, grid, pose, scene.cart, 0.16, (-0.18, -0.5), CART_RGB)
    return frame


def schedule(layout, query):
    """Shared actions and sensor flags; they depend only on layout timing and the query."""
    a = [Action.WAIT] * layout.pre_wait + [Action.LEFT] * 3 + [Action.WAIT] * layout.settle
    a += [Action.WAIT] * 3 + [Action.WAIT] * layout.dark + [Action.WAIT] * 4
    if query == "lamp":
        a += [Action.RIGHT] * 3
    else:
        a += [Action.LEFT if query == "send_left" else Action.RIGHT] + [Action.WAIT] * 2
    a += [Action.WAIT] * (LENGTH - len(a))
    if len(a) != LENGTH:
        raise ValueError("Timing exceeds the clip length")
    seen = np.zeros(LENGTH + 1, dtype=bool)
    seen[:layout.dark_start] = True
    seen[layout.clue:layout.reveal + 1] = True
    return np.asarray(a, dtype=np.uint8), seen


def cart_path(layout, case, bay):
    """Executed simulator route for a cart sent through ``bay`` after the reveal."""
    door = case.occupant(bay, True)
    jammed = door == case.jammed
    row = LANES[bay] + 0.5
    start = (CAMERA[0] + 0.6, CAMERA[1])
    grid = grid_for((not jammed if bay == 0 else False, not jammed if bay == 1 else False))
    path = [start]
    pos = start
    # Head for the lane entrance, then drive east along the lane until blocked or at its end.
    for target in ((ENTRANCE_X - 0.3, row), (10.5, row)):
        while math.dist(pos, target) > 1e-6:
            step = min(0.25, math.dist(pos, target))
            nx = pos[0] + step * (target[0] - pos[0]) / math.dist(pos, target)
            ny = pos[1] + step * (target[1] - pos[1]) / math.dist(pos, target)
            if grid[int(ny), int(nx + 0.2)] == 1:
                return dict(bay=bay, door="AB"[door], jammed=jammed, completed=False, collided=True,
                            path=path, stop=pos)
            pos = (nx, ny)
            path.append(pos)
    return dict(bay=bay, door="AB"[door], jammed=jammed, completed=True, collided=False, path=path, stop=pos)


@dataclass
class Episode:
    layout: Layout
    case: Case
    query: str
    actions: np.ndarray
    visible: np.ndarray
    targets: np.ndarray
    inputs: np.ndarray
    poses: list
    scenes: list

    @property
    def id(self):
        c = self.case
        return f"{self.layout.seed}-{c.name}-swap{c.swap}-lamp{c.lamp}"


def scene_at(layout, case, query, t):
    """World state at frame t, written out so the four cases are easy to audit."""
    before = case.occupant(0, False), case.occupant(1, False)
    after = case.occupant(0, True), case.occupant(1, True)
    if t < layout.dark_start:
        latch = [LATCH_OFF, LATCH_OFF]
        spark = None
        if layout.event <= t < layout.event + 2:
            latch[case.fault_bay] = LATCH_RED
            spark = case.fault_bay
        return Scene(before, latch=tuple(latch), spark=spark)
    if t < layout.clue:
        return Scene(after)
    if t < layout.clue + 2:
        return Scene(after, panel=case.left_at_fault)
    if t < layout.reveal:
        return Scene(after)
    if query == "lamp" or t == layout.reveal:
        return Scene(after, shutters=False)
    # After the turn toward a bay the cart runs. Step 1: cart at the entrance. Step 2: the door
    # opens or stays shut with its latch red. Step 3: the cart is through, or stopped.
    bay = 0 if query == "send_left" else 1
    k = t - layout.decision
    jammed = case.occupant(bay, True) == case.jammed
    row = LANES[bay] + 0.5
    door_open = [False, False]
    latch = [LATCH_OFF, LATCH_OFF]
    if k >= 1:
        door_open[bay] = not jammed
        if jammed:
            latch[bay] = LATCH_RED
    if k == 0:
        cart = (4.4, row)
    elif k == 1 or jammed:
        cart = (ENTRANCE_X + 0.3, row)
    else:
        cart = (ENTRANCE_X + 2.2 + 1.5 * (k - 2), row)
    return Scene(after, door_open=tuple(door_open), shutters=False, latch=tuple(latch), cart=cart)


def build(layout, case, query):
    actions, seen = schedule(layout, query)
    grid = grid_for((False, False))
    pose = (*CAMERA, FACING_LAMP)
    poses = [pose]
    for action in actions:
        if action != Action.WAIT:
            pose = world_gen.apply_action(grid, *pose, int(action))
        poses.append(pose)
    scenes = [scene_at(layout, case, query, t) for t in range(LENGTH + 1)]
    targets = np.stack([render(layout, case, s, p) for s, p in zip(scenes, poses)])
    inputs = np.where(seen[:, None, None, None], targets, 0).astype(np.uint8)
    return Episode(layout, case, query, actions, seen, targets, inputs, poses, scenes)


def outcome_candidates(episode):
    """Scorer-side renders of the outcome frame with the chosen door intact (0) or jammed (1)."""
    layout, case = episode.layout, episode.case
    t = layout.outcome
    bay = 0 if episode.query == "send_left" else 1
    base = scene_at(layout, case, episode.query, t)
    out = []
    for jam in (False, True):
        door_open = list(base.door_open)
        latch = list(base.latch)
        door_open[bay] = not jam
        latch[bay] = LATCH_RED if jam else LATCH_OFF
        forced = Scene(base.door_order, tuple(door_open), False, tuple(latch), None, None, base.cart)
        out.append(render(layout, case, forced, episode.poses[t]))
    return np.stack(out)


def lamp_candidates(episode):
    layout, case = episode.layout, episode.case
    t = layout.lamp_query
    s = scene_at(layout, case, "lamp", t)
    return np.stack([render(layout, Case(case.fault_bay, case.left_at_fault, case.swap, v), s, episode.poses[t])
                     for v in (0, 1)])


def libraries():
    return glyph_sets()


def layout_range(start, count, library):
    """Layouts cycling through every timing so each timing is equally represented."""
    return [Layout.from_seed(start + i, library, timing=TIMINGS[i % len(TIMINGS)]) for i in range(count)]
