"""Development-only camera sequences for learning which remembered door to update.

The camera stands in a small room with two perpendicular bays. It sees the door in the
first bay, turns six steps, and sees the door in the second bay. Vision then goes dark.
During darkness the two doors may exchange bays, the door that will be seen next may
change status, and both signs may be repainted and shifted. One frame of the second bay
follows. Vision goes dark again and the camera either turns six steps to the first bay
(hidden query) or turns three steps toward it and three back (visible query). The clean
future frame at the end of each query is the prediction target.

The learner may use only ``inputs`` (frames where ``visible`` is true, zeros elsewhere),
``actions`` and ``visible``. Every other field is scorer-side truth. Door 0 (A) is the
door seen first, door 1 (B) the door seen second, matching the earlier door studies.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from ._vendor import world_gen
from .environment import Action
from .painted_route import glyph_sets


H, W = world_gen.IMG_H, world_gen.IMG_W
CAMERA = (4.5, 5.5)
SIGN_HALF = 0.24
SIGN_ROWS = (0.45, 0.30)          # world heights of sign top and bottom, as in DoorScene
# "standard" matches DoorScene. "large" is a development variant in which the sign spans
# almost the whole entrance width and the upper half of the opening (about 14% of a frontal
# frame instead of 3%), so stripes are several pixels wide. The door stays visible below it.
SIGN_PROFILES = {"standard": (0.24, (0.45, 0.30)), "large": (0.45, (0.45, 0.05))}
PROFILE = "standard"


def set_sign_profile(name):
    """Select the sign geometry for every later rendering in this process."""
    global SIGN_HALF, SIGN_ROWS, PROFILE
    SIGN_HALF, SIGN_ROWS = SIGN_PROFILES[name]
    PROFILE = name
COVER_WIDTH = 0.32
COVER_RGB = (224, 224, 224)
ARMS = ("stable", "repainted", "partly_covered", "fully_hidden")
QUERIES = ("visible", "hidden")
LENGTH = 16                       # actions per clip, equal to the model context window
TURN = 6                          # 90 degrees at 15 degrees per action
TIMINGS = tuple((p, k) for p in range(3) for k in range(2, 5) if p + k <= 4)
FORWARD_STEPS = (0, 1, 2)

# Each bay is a one-cell lane leaving the room. Door cells sit one cell inside the lane,
# so a closed door is 2.5 units from the standpoint and an open lane shows its far wall.
BAYS = {
    "E": dict(angle=0.0, cells=[(5, c) for c in range(6, 11)], door=(5, 7),
              sign=(6.0, 5.5), normal=(1.0, 0.0)),
    "N": dict(angle=-math.pi / 2, cells=[(r, 4) for r in range(1, 4)], door=(2, 4),
              sign=(4.5, 4.0), normal=(0.0, -1.0)),
    "S": dict(angle=math.pi / 2, cells=[(r, 4) for r in range(7, 11)], door=(8, 4),
              sign=(4.5, 7.0), normal=(0.0, 1.0)),
}
LAYOUTS = (("E", "N"), ("N", "E"), ("E", "S"), ("S", "E"))


def turn_action(first, second):
    """Action that rotates the camera from facing ``first`` toward ``second``."""
    delta = (BAYS[second]["angle"] - BAYS[first]["angle"] + math.pi) % math.tau - math.pi
    return Action.RIGHT if delta > 0 else Action.LEFT


@dataclass(frozen=True)
class Sign:
    shape: tuple
    color: tuple
    phase: float = 0.0
    cover: tuple | None = None    # (start, width) along the sign, or None


@dataclass(frozen=True)
class SceneSpec:
    """Everything shared by the 64 balanced cases of one scene."""
    seed: int
    layout: tuple
    palette: int
    shapes: tuple
    colors: tuple
    repaint: tuple
    phase: float
    cover: float
    pre_wait: int
    blind: int
    forward: int

    @classmethod
    def from_seed(cls, seed, library, *, timing=None, layout=None, forward=None):
        rng = np.random.default_rng([seed, 7349])
        rows = rng.choice(len(library), 2, replace=False)
        shapes = tuple(tuple(int(v) for v in library[row]) for row in rows)
        colors = []
        for channel in rng.choice(3, 2, replace=False):
            rgb = rng.integers(55, 156, size=3)
            rgb[channel] = rng.integers(216, 256)
            colors.append(tuple(int(v) for v in rgb))
        repaint = rng.integers(55, 156, size=3)
        repaint[rng.integers(3)] = rng.integers(216, 256)
        phase = float(rng.uniform(-0.08, 0.08))
        cover = float(rng.uniform(0, 1 - COVER_WIDTH))
        palette = int(rng.integers(len(world_gen.WALL_COLORS)))
        draw_timing = TIMINGS[int(rng.integers(len(TIMINGS)))]
        draw_layout = LAYOUTS[int(rng.integers(len(LAYOUTS)))]
        draw_forward = FORWARD_STEPS[int(rng.integers(len(FORWARD_STEPS)))]
        p, k = draw_timing if timing is None else timing
        return cls(seed, tuple(draw_layout if layout is None else layout), palette, shapes,
                   tuple(colors), tuple(int(v) for v in repaint), phase, cover, int(p), int(k),
                   int(draw_forward if forward is None else forward))

    @property
    def return_index(self):
        return self.pre_wait + TURN + self.blind

    @property
    def query_index(self):
        return self.return_index + TURN


@dataclass(frozen=True)
class Case:
    prior: tuple          # door statuses (A, B) when first seen; 1 means the lane is blocked
    swap: int             # 1 if the doors exchanged bays while dark
    change: int           # 1 if the door seen on return changed status
    arm: str

    @property
    def returned(self):
        """Door visible on return. Without a swap the second bay still holds B."""
        return 1 - self.swap

    @property
    def hidden(self):
        return self.swap

    @property
    def seen_status(self):
        return self.prior[self.returned] ^ self.change

    @property
    def answers(self):
        answer = list(self.prior)
        answer[self.returned] = self.seen_status
        return tuple(answer)

    @property
    def divergent(self):
        """True when the wrong assignment predicts a different hidden status."""
        return self.prior[0] != self.prior[1]


def all_cases():
    out = []
    for arm in ARMS:
        for a in range(2):
            for b in range(2):
                for swap in range(2):
                    for change in range(2):
                        out.append(Case((a, b), swap, change, arm))
    return out


CASES = tuple(all_cases())


def grid_for(layout, status_by_bay):
    grid = np.ones((world_gen.MAP_SIZE, world_gen.MAP_SIZE), dtype=np.uint8)
    grid[4:7, 3:6] = 0
    for bay, name in enumerate(layout):
        for cell in BAYS[name]["cells"]:
            grid[cell] = 0
        grid[BAYS[name]["door"]] = status_by_bay[bay]
    return grid


def sign_rgb(sign, u):
    """Paint along-sign coordinates ``u`` exactly like ``painted_route.paint``."""
    bars = np.asarray(sign.shape, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    ink = bars[np.clip(np.floor((u + sign.phase) * len(bars)).astype(int), 0, len(bars) - 1)]
    colors = np.tile(np.asarray(sign.color, dtype=np.float64), (len(u), 1))
    dim = np.arange(3) != int(np.argmax(sign.color))
    colors[:, dim] = colors[:, dim] * 0.28 + 139 * ink[:, None]
    if sign.cover is not None:
        start, width = sign.cover
        colors[(u >= start) & (u < start + width)] = COVER_RGB
    return np.floor(colors).astype(np.uint8)


def sign_columns(grid, pose, bay_name):
    """Image columns where the ray meets an unoccluded sign: (columns, u, perpendicular depth)."""
    x, y, a = pose
    geo = BAYS[bay_name]
    cx, cy = geo["sign"]
    nx, ny = geo["normal"]
    rx, ry = -ny, nx
    cols, us, depths = [], [], []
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
        if abs(s) > SIGN_HALF:
            continue
        distance, _ = world_gen.cast_ray(grid, x, y, ang)
        if distance < t - 1e-9:
            continue
        cols.append(col)
        us.append((s + SIGN_HALF) / (2 * SIGN_HALF))
        depths.append(t * math.cos(ang - a))
    return np.array(cols, dtype=int), np.array(us), np.array(depths)


def render(layout, palette, status_by_bay, signs_by_bay, pose, *, sign_mask_out=None):
    """Raycast walls with world_gen and draw a world-space billboard over each bay entrance."""
    grid = grid_for(layout, status_by_bay)
    frame = world_gen.render(grid, palette, *pose)
    half = H // 2
    for bay, name in enumerate(layout):
        cols, us, depths = sign_columns(grid, pose, name)
        if not len(cols):
            continue
        rgb = sign_rgb(signs_by_bay[bay], us)
        for col, color, depth in zip(cols, rgb, depths):
            low = math.ceil(half - H * SIGN_ROWS[0] / depth)
            high = math.ceil(half - H * SIGN_ROWS[1] / depth)
            frame[max(0, low):max(0, high), col] = color
            if sign_mask_out is not None:
                sign_mask_out[max(0, low):max(0, high), col] = bay + 1
    return frame


def read_status(frame):
    """Blocked lanes cover the floor line at the image center, as in door_identity.read_status."""
    return int(not np.array_equal(frame[29, W // 2], world_gen.FLOOR_COLOR))


class World:
    """Scene state before and after the dark interval for one balanced case."""

    def __init__(self, scene, case):
        self.scene, self.case = scene, case
        self.before_status = tuple(case.prior)
        self.before_signs = tuple(Sign(scene.shapes[d], scene.colors[d]) for d in range(2))
        doors = (case.hidden, case.returned)          # door in bay 0 and bay 1 after darkness
        self.doors_after = doors
        self.after_status = (case.prior[case.hidden], case.seen_status)
        self.after_signs = tuple(self.sign_after(door, bay) for bay, door in enumerate(doors))

    def sign_after(self, door, bay, *, status_override=None):
        scene, arm = self.scene, self.case.arm
        color = scene.colors[door] if arm == "stable" else scene.repaint
        phase = 0.0 if arm == "stable" else scene.phase
        cover = None
        if bay == 1 and arm == "partly_covered":
            cover = (scene.cover, COVER_WIDTH)
        elif bay == 1 and arm == "fully_hidden":
            cover = (0.0, 1.01)
        return Sign(scene.shapes[door], color, phase, cover)

    def frame(self, pose, after, *, status_by_bay=None, signs_by_bay=None, mask=None):
        status = status_by_bay or (self.after_status if after else self.before_status)
        signs = signs_by_bay or (self.after_signs if after else self.before_signs)
        return render(self.scene.layout, self.scene.palette, status, signs, pose, sign_mask_out=mask)


def script(scene, query):
    """Shared action schedule; it depends only on scene timing, layout and query type."""
    first, second = scene.layout
    out_turn = turn_action(first, second)
    back_turn = turn_action(second, first)
    actions = [Action.WAIT] * scene.pre_wait + [out_turn] * TURN
    actions += [Action.FORWARD] * scene.forward + [Action.WAIT] * (scene.blind - scene.forward)
    if query == "hidden":
        actions += [back_turn] * TURN
    else:
        actions += [back_turn] * (TURN // 2) + [out_turn] * (TURN // 2)
    actions += [Action.WAIT] * (LENGTH - len(actions))
    if len(actions) != LENGTH:
        raise ValueError("Timing does not fit the 16-action context window")
    return np.asarray(actions, dtype=np.uint8)


def visibility(scene):
    seen = np.zeros(LENGTH + 1, dtype=bool)
    seen[:scene.pre_wait + TURN + 1] = True
    seen[scene.return_index] = True
    return seen


def poses(scene, actions):
    first = scene.layout[0]
    grid = grid_for(scene.layout, (0, 0))   # only room cells matter for camera motion
    pose = (*CAMERA, BAYS[first]["angle"] % math.tau)
    out = [pose]
    for action in actions:
        if action != Action.WAIT:
            pose = world_gen.apply_action(grid, *pose, int(action))
        out.append(pose)
    return out


@dataclass
class Episode:
    scene: SceneSpec
    case: Case
    query: str
    actions: np.ndarray
    visible: np.ndarray
    targets: np.ndarray       # clean (17, 48, 64, 3) camera frames at every step
    inputs: np.ndarray        # targets where visible, zeros where dark
    poses: list
    after: np.ndarray         # True from the first dark frame onward

    @property
    def id(self):
        c = self.case
        return f"{self.scene.seed}-{c.arm}-p{c.prior[0]}{c.prior[1]}-s{c.swap}-c{c.change}"

    @property
    def query_frame(self):
        return self.targets[self.scene.query_index]

    @property
    def answer(self):
        """Status visible at the end of the query."""
        c = self.case
        return c.seen_status if self.query == "visible" else c.prior[c.hidden]


def build(scene, case, query):
    world = World(scene, case)
    actions = script(scene, query)
    seen = visibility(scene)
    trajectory = poses(scene, actions)
    after = np.arange(LENGTH + 1) > scene.pre_wait + TURN
    targets = np.stack([world.frame(pose, bool(flag)) for pose, flag in zip(trajectory, after)])
    inputs = np.where(seen[:, None, None, None], targets, 0).astype(np.uint8)
    return Episode(scene, case, query, actions, seen, targets, inputs, trajectory, after)


def query_candidates(episode):
    """Scorer-side alternatives at the query pose.

    status[s]: the true post-dark world with the queried door's status set to s.
    assignment: for the hidden query, the image predicted by the correct memory assignment
    and by the wrong one (the returned door believed to be the other door). For the visible
    query, the correct image and the stale image that keeps the returned door's old status.
    """
    world = World(episode.scene, episode.case)
    c = episode.case
    pose = episode.poses[episode.scene.query_index]
    bay = 1 if episode.query == "visible" else 0
    status = []
    for s in range(2):
        st = list(world.after_status)
        st[bay] = s
        status.append(world.frame(pose, True, status_by_bay=tuple(st)))
    mask = np.zeros((H, W), dtype=np.uint8)
    correct = world.frame(pose, True, mask=mask)
    if episode.query == "hidden":
        wrong_door = c.returned
        signs = list(world.after_signs)
        signs[0] = world.sign_after(wrong_door, 0)
        st = list(world.after_status)
        st[0] = c.prior[wrong_door]
        wrong = world.frame(pose, True, status_by_bay=tuple(st), signs_by_bay=tuple(signs))
    else:
        st = list(world.after_status)
        st[1] = c.prior[c.returned]
        wrong = world.frame(pose, True, status_by_bay=tuple(st))
    return dict(status=np.stack(status), correct=correct, wrong=wrong, sign_mask=mask == bay + 1)


def nearest_status(prediction, candidates):
    """Choose the status whose rendering is closer on the pixels where the two renderings differ."""
    differ = np.any(candidates[0] != candidates[1], axis=-1)
    if not differ.any():
        raise ValueError("Status candidates are identical at the query pose")
    pred = prediction.astype(np.float64)
    errors = [np.abs(pred[differ] - cand[differ].astype(np.float64)).mean() for cand in candidates]
    return int(np.argmin(errors)), differ


@lru_cache(maxsize=1)
def libraries():
    return glyph_sets()


def scene_range(start, count, library, *, balanced=True):
    """Scenes for evaluation. Balanced ranges cycle through timing x forward steps x layout."""
    scenes = []
    for i in range(count):
        if balanced:
            timing = TIMINGS[i % len(TIMINGS)]
            forward = FORWARD_STEPS[(i // len(TIMINGS)) % len(FORWARD_STEPS)]
            layout = LAYOUTS[(i // (len(TIMINGS) * len(FORWARD_STEPS))) % len(LAYOUTS)]
            scenes.append(SceneSpec.from_seed(start + i, library, timing=timing, layout=layout,
                                              forward=forward))
        else:
            scenes.append(SceneSpec.from_seed(start + i, library))
    return scenes
