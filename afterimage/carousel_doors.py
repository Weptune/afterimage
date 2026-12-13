"""Same odds, same clue, different answer: three doors on a carousel.

Story of one episode, in camera order:

1. Reference board. The camera first faces an inspection board that shows the three door
   signs in a fixed reading order. The first sign is A, the second B, the third C. This is the
   only definition of the names. Colours and stripe patterns are drawn afresh for every layout.
2. Carousel view. The camera turns to three doors standing side by side in bays 0, 1, 2 (left
   to right). They sit on a carousel, so only their cyclic order is fixed. It is either
   A -> B -> C or A -> C -> B, read left to right with wrap-around, from a random start.
3. Shutters close and the lights go out. The carousel turns by a uniformly random offset that
   the camera never sees.
4. A latch flashes red at bay f. The signs are still shuttered, so any of the three doors
   could be the one that jammed.
5. The camera turns back to the board. It now shows a fault photograph: bay j, marked on a
   three-slot strip, held this sign at the moment of the flash.
6. The camera turns back to the bays. The doors have been rearranged once more by an
   independent, unseen permutation. The shutters open and show where every door is now.
7. A repair cart is sent toward one bay. Only the jammed door can be repaired; its latch turns
   green.

With identities 0, 1, 2 (A, B, C), the earlier view fixes a direction s in {+1, -1}. After
the unseen turn, bay i holds identity (r + s i) mod 3 for an unknown r. A photograph showing
identity k at bay j fixes r. The jammed door is then (k + s (f - j)) mod 3. Two histories
with opposite earlier orders give every door a one-in-three chance of being jammed before
the photograph, yet the same photograph names different doors.

Learner inputs are camera frames where the sensor is on, the actions and the sensor flag.
Everything else is scorer-side truth. The exact reference below enumerates compatible worlds
directly and never uses the closed-form formula, so the formula can be checked against it.
"""

from dataclasses import dataclass, field
from itertools import permutations, product
import math

import numpy as np

from ._vendor import world_gen
from .environment import Action
from .latch_doors import _billboard, _sign_paint, _sprite, LATCH_OFF, LATCH_RED, SPARK
from .painted_route import glyph_sets

H, W = world_gen.IMG_H, world_gen.IMG_W
NAMES = "ABC"
CAMERA = (2.0, 5.5)
FACING_BAYS = 0.0
FACING_BOARD = -math.pi / 3
LANES = (4, 5, 6)                 # grid rows of bays 0, 1, 2 (left to right when facing east)
DOOR_COL = 6
ENTRANCE_X = 5.0
SIGN_HALF, SIGN_ROWS = 0.40, (0.46, 0.14)
LATCH = dict(half=0.16, rows=(-0.16, -0.48))
BOARD = dict(center=(3.95, 2.0), normal=(0.0, -1.0), half=0.88, rows=(0.36, -0.26))
SHUTTER_RGB = (150, 150, 150)
BOARD_RGB, SLOT_RGB, SLOT_MARK_RGB = (46, 46, 54), (90, 90, 98), (245, 245, 245)
REPAIRED = (40, 220, 90)
CART_RGB = (240, 130, 20)
LENGTH = 30
CONTEXT = 32
ORDERS = (+1, -1)


# ----------------------------------------------------------------------------- exact reference

def arrangement(r, s):
    """Identity at each bay for offset r and direction s."""
    return tuple((r + s * i) % 3 for i in range(3))


def compatible_worlds(order=None, fault_bay=None, clue=None):
    """All (direction, offset at fault time) pairs consistent with the evidence, equally likely.

    ``order`` is the direction s seen earlier (None if the earlier view was missing),
    ``fault_bay`` is f, ``clue`` is (bay j, identity k) seen in the photograph.
    """
    worlds = []
    for s, r in product(ORDERS, range(3)):
        if order is not None and s != order:
            continue
        a = arrangement(r, s)
        if clue is not None and a[clue[0]] != clue[1]:
            continue
        worlds.append((s, r))
    return worlds


def jammed_posterior(order=None, fault_bay=None, clue=None):
    """Exact probability that each identity is the jammed door, by enumeration."""
    worlds = compatible_worlds(order, fault_bay, clue)
    p = np.zeros(3)
    for s, r in worlds:
        if fault_bay is None:
            p += 1.0 / 3                       # unknown fault bay: uniform over bays
        else:
            p[arrangement(r, s)[fault_bay]] += 1.0
    return p / p.sum()


def cyclic_rule(order, fault_bay, clue):
    """The cheap relational algorithm: remember one orientation bit, then count around the cycle."""
    j, k = clue
    return (k + order * (fault_bay - j)) % 3


def marginal_updater(fault_bay, clue):
    """A restricted updater that carries only per-bay identity probabilities (uniform after the
    unseen turn), then conditions bay j on the photograph and renormalizes the other bays as a
    doubly stochastic table. It cannot represent which joint arrangements are possible."""
    table = np.full((3, 3), 1.0 / 3)          # table[bay, identity]
    j, k = clue
    table[j] = 0.0
    table[j, k] = 1.0
    for _ in range(50):                        # Sinkhorn: keep rows and columns summing to 1
        table[:, k] = np.where(np.arange(3) == j, 1.0, 0.0)
        table /= table.sum(1, keepdims=True)
        table /= table.sum(0, keepdims=True)
    return table[fault_bay]


# ----------------------------------------------------------------------------- episodes

@dataclass(frozen=True)
class Layout:
    seed: int
    palette: int
    shapes: tuple
    colors: tuple
    wait: int                  # extra frames on the carousel view, 0..1
    dark: int                  # dark frames between the flash and the turn to the board, 1..2

    @classmethod
    def from_seed(cls, seed, library, *, timing=None, identity="matched"):
        """identity="matched": each door's dominant colour channel is drawn per layout, so a door is
        recognised only by matching it to the reference board. identity="fixed": A is always
        red-dominant, B green, C blue (same random draws otherwise), which makes door identity a
        first-order visual feature and isolates the memory question."""
        rng = np.random.default_rng([seed, 31337])
        rows = rng.choice(len(library), 3, replace=False)
        shapes = tuple(tuple(int(v) for v in library[r]) for r in rows)
        colors = []
        channels = rng.permutation(3)
        if identity == "fixed":
            channels = np.arange(3)
        elif identity != "matched":
            raise ValueError(identity)
        for channel in channels:
            rgb = rng.integers(55, 156, size=3)
            rgb[channel] = rng.integers(216, 256)
            colors.append(tuple(int(v) for v in rgb))
        wait, dark = (int(rng.integers(2)), int(rng.integers(1, 3))) if timing is None else timing
        return cls(seed, int(rng.integers(len(world_gen.WALL_COLORS))), shapes, tuple(colors), wait, dark)

    # Shared schedule (frame indices).
    @property
    def view(self):           # first frame facing the doors
        return 5

    @property
    def shutter(self):        # shutters close, lights out
        return self.view + 2 + self.wait

    @property
    def flash(self):
        return self.shutter + 2

    @property
    def board_turn(self):     # first dark turning frame back to the board
        return self.flash + 2 + self.dark

    @property
    def photo(self):
        return self.board_turn + 4

    @property
    def query(self):          # identity query board (read-only branch)
        return self.photo + 2

    @property
    def reveal(self):
        return self.photo + 2 + 4

    @property
    def decision(self):
        return self.reveal + 1

    @property
    def outcome(self):
        return self.decision + 1


@dataclass(frozen=True)
class Case:
    order: int                 # +1: A->B->C, -1: A->C->B, as seen on the carousel
    start: int                 # identity at bay 0 on the carousel view
    turn: int                  # unseen carousel offset during darkness (0, 1, 2)
    fault_bay: int             # f
    clue_bay: int              # j
    final: tuple               # permutation: final[i] = bay at fault time whose door now sits in bay i
    lamp: int = 0

    @property
    def before(self):
        return arrangement(self.start, self.order)

    @property
    def at_fault(self):
        return tuple(self.before[(i + self.turn) % 3] for i in range(3))

    @property
    def clue(self):
        return self.clue_bay, self.at_fault[self.clue_bay]

    @property
    def jammed(self):
        return self.at_fault[self.fault_bay]

    @property
    def now(self):
        return tuple(self.at_fault[self.final[i]] for i in range(3))

    @property
    def repair_bay(self):
        return self.now.index(self.jammed)

    @property
    def id(self):
        return (f"o{'+' if self.order > 0 else '-'}s{self.start}t{self.turn}f{self.fault_bay}"
                f"j{self.clue_bay}p{''.join(map(str, self.final))}")


@dataclass
class Scene:
    facing: str                                    # "board" or "bays"
    doors: tuple | None = None                     # identity per bay
    shutters: bool = True
    latch: tuple = (LATCH_OFF, LATCH_OFF, LATCH_OFF)
    spark: int | None = None
    board: str = "reference"                       # reference, photo, query or off
    query_order: tuple = (0, 1, 2)
    photo: tuple | None = None                     # (bay j, identity k)
    cart: tuple | None = None


def grid():
    g = np.ones((world_gen.MAP_SIZE, world_gen.MAP_SIZE), dtype=np.uint8)
    g[2:9, 1:5] = 0
    for row in LANES:
        g[row, 5:11] = 0
        g[row, DOOR_COL] = 1
    return g


GRID = grid()


def render(layout, scene, pose):
    frame = world_gen.render(GRID, layout.palette, *pose)
    # Inspection board on the north wall.
    cx, cy = BOARD["center"]

    def board_paint(u):
        if scene.board == "off":
            return np.array(BOARD_RGB, np.uint8)
        if scene.board in ("reference", "query"):
            slot = min(2, int(u * 3))
            v = u * 3 - slot
            if v < 0.1 or v > 0.9:
                return np.array(BOARD_RGB, np.uint8)
            ident = slot if scene.board == "reference" else scene.query_order[slot]
            return _sign_paint(layout.shapes[ident], layout.colors[ident])((v - 0.1) / 0.8)
        # Photograph: left third is a three-slot bay strip with bay j marked, the rest is sign k.
        j, k = scene.photo
        if u < 0.3:
            slot = min(2, int(u / 0.1))
            v = u / 0.1 - slot
            if v < 0.15 or v > 0.85:
                return np.array(BOARD_RGB, np.uint8)
            return np.array(SLOT_MARK_RGB if slot == j else SLOT_RGB, np.uint8)
        if u < 0.34:
            return np.array(BOARD_RGB, np.uint8)
        return _sign_paint(layout.shapes[k], layout.colors[k])((u - 0.34) / 0.66)
    _billboard(frame, GRID, pose, (cx, cy), BOARD["normal"], BOARD["half"], BOARD["rows"], board_paint)
    for bay, row in enumerate(LANES):
        center = (ENTRANCE_X, row + 0.5)
        if scene.doors is None or scene.shutters:
            paint = lambda u: np.array(SHUTTER_RGB, np.uint8)
        else:
            ident = scene.doors[bay]
            paint = _sign_paint(layout.shapes[ident], layout.colors[ident])
        _billboard(frame, GRID, pose, center, (1.0, 0.0), SIGN_HALF, SIGN_ROWS, paint)
        rgb, sparks = scene.latch[bay], scene.spark == bay

        def latch_paint(u, rgb=rgb, sparks=sparks):
            if sparks and 0.3 < u < 0.7:
                return np.array(SPARK, np.uint8)
            return np.array(rgb, np.uint8)
        _billboard(frame, GRID, pose, center, (1.0, 0.0), LATCH["half"], LATCH["rows"], latch_paint)
    if scene.cart is not None:
        _sprite(frame, GRID, pose, scene.cart, 0.16, (-0.18, -0.5), CART_RGB)
    return frame


def schedule(layout, query):
    """Shared actions and sensor flags. They depend only on timing and the query branch."""
    a = [Action.WAIT] + [Action.RIGHT] * 4                                 # frames 1-5: board -> bays
    a += [Action.WAIT] * (1 + layout.wait)                                 # carousel view
    a += [Action.WAIT] * 2                                                 # shutters close, dark
    a += [Action.WAIT] * 2                                                 # flash frames
    a += [Action.WAIT] * layout.dark
    a += [Action.LEFT] * 4                                                 # dark turn to the board
    a += [Action.WAIT] * 2                                                 # photograph frames
    if query == "identity":
        a += [Action.WAIT] * 2                                             # board shows the query
    else:
        a += [Action.RIGHT] * 4                                            # dark turn back to bays
        a += [Action.WAIT]                                                 # reveal
        a += {"repair_0": [Action.LEFT], "repair_1": [Action.WAIT], "repair_2": [Action.RIGHT]}[query]
        a += [Action.WAIT] * 2
    a += [Action.WAIT] * (LENGTH - len(a))
    if len(a) != LENGTH:
        raise ValueError("Schedule exceeds the clip length")
    seen = np.zeros(LENGTH + 1, dtype=bool)
    seen[:layout.shutter] = True
    seen[layout.flash:layout.flash + 2] = True
    seen[layout.photo:layout.photo + 2] = True
    if query == "identity":
        seen[layout.query:layout.query + 2] = True
    else:
        seen[layout.reveal] = True
    return np.asarray(a, dtype=np.uint8), seen


def scene_at(layout, case, query, t, query_order=(0, 1, 2)):
    if t < layout.view - 1:
        return Scene("board", case.before, True, board="reference")
    if t < layout.shutter:
        return Scene("bays", case.before, False, board="reference")
    if t < layout.flash:
        return Scene("bays", case.at_fault, True, board="off")
    if t < layout.flash + 2:
        latch = [LATCH_OFF] * 3
        latch[case.fault_bay] = LATCH_RED
        return Scene("bays", case.at_fault, True, tuple(latch), case.fault_bay, board="off")
    if t < layout.photo:
        return Scene("board", case.at_fault, True, board="off")
    if t < layout.photo + 2:
        return Scene("board", case.now, True, board="photo", photo=case.clue)
    if query == "identity":
        return Scene("board", case.now, True, board="query", query_order=query_order)
    if t <= layout.reveal:
        return Scene("bays", case.now, t < layout.reveal, board="off")
    bay = int(query[-1])
    k = t - layout.decision
    latch = [LATCH_OFF] * 3
    if k >= 1 and case.now[bay] == case.jammed:
        latch[bay] = REPAIRED
    cart = (4.2, LANES[bay] + 0.5) if k == 0 else (ENTRANCE_X - 0.35, LANES[bay] + 0.5)
    return Scene("bays", case.now, False, tuple(latch), board="off", cart=cart)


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
    scenes: list = field(repr=False)

    @property
    def id(self):
        return f"{self.layout.seed}-{self.case.id}"


def build(layout, case, query, *, query_order=(0, 1, 2)):
    actions, seen = schedule(layout, query)
    pose = (*CAMERA, FACING_BOARD % math.tau)
    poses = [pose]
    for action in actions:
        if action != Action.WAIT:
            pose = world_gen.apply_action(GRID, *pose, int(action))
        poses.append(pose)
    scenes = [scene_at(layout, case, query, t, query_order) for t in range(LENGTH + 1)]
    targets = np.stack([render(layout, s, p) for s, p in zip(scenes, poses)])
    inputs = np.where(seen[:, None, None, None], targets, 0).astype(np.uint8)
    return Episode(layout, case, query, actions, seen, targets, inputs, poses, scenes)


def repair_outcome(layout, case, bay):
    """Executed consequence of sending the cart to ``bay``: repaired only at the jammed door."""
    return dict(bay=bay, door=NAMES[case.now[bay]], repaired=case.now[bay] == case.jammed)


def elementary_cases():
    """The 36 decisive cases (f != j) and 18 easy controls (f == j) per carousel start and turn."""
    out = []
    for s, f, j, k in product(ORDERS, range(3), range(3), range(3)):
        r = (k - s * j) % 3                     # offset at fault time that puts k at bay j
        out.append(dict(order=s, fault_bay=f, clue_bay=j, clue_id=k, offset=r, decisive=f != j))
    return out


def case_for(order, offset, fault_bay, clue_bay, start, final):
    """Build a Case whose at-fault offset is ``offset`` given the carousel ``start``."""
    turn = None
    for d in range(3):
        if arrangement(start, order)[d] == arrangement(offset, order)[0]:
            turn = d
    return Case(order, start, turn, fault_bay, clue_bay, tuple(final))


def libraries():
    return glyph_sets()


def layout_range(start, count, library, identity="matched"):
    timings = [(w, d) for w in range(2) for d in (1, 2)]
    return [Layout.from_seed(start + i, library, timing=timings[i % len(timings)], identity=identity) for i in range(count)]


PERMUTATIONS = tuple(permutations(range(3)))
