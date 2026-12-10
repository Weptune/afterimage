"""Selective Epistemic Memory Revision Assay (Two-Fact Partial-Observation Benchmark).

Constructs exact 2x2 counterfactual maze quads (f_A, f_B) in {0, 1}^2 at the natural center
spawn (6.5, 6.5) with two perpendicular corridors (Heading A and Heading B = A +/- 90 deg),
counterbalanced across all 4 cardinal directions, Left/Right side turns, wall/open truth,
memory correctness, and which heading is revealed at recontact (A visible vs B visible).

Key verified invariants:
  1. Bit-for-bit pixel isolation: toggling the hidden fact changes ZERO pixels in the
     recontact frame at the visible heading.
  2. Visual decodability: the visible fact is cleanly decodable from the recontact image alone
     (gate at distance 1.50 cells when wall vs >= 4.50 cells when open).
  3. Prior observability: pre-gap observations (7 frames: 6 turns from hidden -> visible plus
     1 frame at visible) carry both facts cleanly inside a 16-slot KV window.
  4. Two-decision closed-loop route: both facts independently govern physical simulator passage
     and blocked-motion wall collisions along two perpendicular legs; flipping either fact
     while holding the other fixed changes the required executed action.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from . import contamination as c
from ._vendor import world_gen
from .environment import Action, DEFAULT_SHAPE, World, build_map, resize

# Cardinal headings: (dx, dy, angle_rad)
CARDINAL_DIRS: tuple[tuple[int, int, float], ...] = (
    (1, 0, 0.0),                # 0: East
    (0, 1, math.pi / 2.0),      # 1: South
    (-1, 0, math.pi),           # 2: West
    (0, -1, 3.0 * math.pi / 2.0),  # 3: North
)

TURN_STEPS_90 = 6
TRAVERSE_STEPS = 11          # 11 * 0.15 = 1.65 cells -> hits dist=1.50 wall, passes >=1.50 when open
PASSAGE_MIN_CELLS = 1.45
DEFAULT_BLIND = 2            # 7 pre-gap obs + 2 blind + 1 recontact + 6 dark turns = 16 (fits W=16)


@dataclass(frozen=True)
class TwoFactSpec:
    seed: int
    dir_a: int          # 0..3
    turn_sign: int      # +1 (RIGHT: A->B) or -1 (LEFT: A->B)
    dir_b: int          # (dir_a + turn_sign) % 4
    vis_which: str      # "A" or "B"
    f_a: int            # true wall at A (0=open, 1=wall)
    f_b: int            # true wall at B (0=open, 1=wall)

    @property
    def vis_dir(self) -> int:
        return self.dir_a if self.vis_which == "A" else self.dir_b

    @property
    def hid_dir(self) -> int:
        return self.dir_b if self.vis_which == "A" else self.dir_a

    @property
    def f_vis(self) -> int:
        return self.f_a if self.vis_which == "A" else self.f_b

    @property
    def f_hid(self) -> int:
        return self.f_b if self.vis_which == "A" else self.f_a

    @property
    def turn_hid_to_vis(self) -> Action:
        # If vis == B, hid -> vis is A -> B (turn_sign); if vis == A, hid -> vis is B -> A (-turn_sign)
        sign = self.turn_sign if self.vis_which == "B" else -self.turn_sign
        return Action.RIGHT if sign > 0 else Action.LEFT

    @property
    def turn_vis_to_hid(self) -> Action:
        return Action.LEFT if self.turn_hid_to_vis == Action.RIGHT else Action.RIGHT


def build_two_fact_grid(base_grid: np.ndarray, dir_a: int, dir_b: int, f_a: int, f_b: int) -> np.ndarray:
    """Modify base_grid so Corridor A and Corridor B carry independent toggleable gates at dist=2."""
    g = base_grid.copy()
    g.flags.writeable = True
    c0, r0 = world_gen.MAP_SIZE // 2, world_gen.MAP_SIZE // 2  # (6, 6)
    dxa, dya, _ = CARDINAL_DIRS[dir_a]
    dxb, dyb, _ = CARDINAL_DIRS[dir_b]
    for d in (1, 2, 3, 4):
        g[r0 + d * dya, c0 + d * dxa] = 0
        g[r0 + d * dyb, c0 + d * dxb] = 0
    g[r0 + 2 * dya, c0 + 2 * dxa] = int(f_a)
    g[r0 + 2 * dyb, c0 + 2 * dxb] = int(f_b)
    g.flags.writeable = False
    return g


def make_two_fact_world(
    seed: int,
    dir_a: int,
    dir_b: int,
    f_a: int,
    f_b: int,
    *,
    heading_dir: int,
    shape: tuple[int, int] = DEFAULT_SHAPE,
) -> World:
    """Create a World on ``seed``'s palette/background with exact two-fact corridors."""
    base_grid, color = build_map(seed)
    grid = build_two_fact_grid(base_grid, dir_a, dir_b, f_a, f_b)
    w = World.__new__(World)
    w.seed = seed
    w.shape = tuple(shape)
    w.variant = "standard"
    w.grid = grid
    w.color = color
    _, _, ang = CARDINAL_DIRS[heading_dir]
    w.pose = (world_gen.MAP_SIZE / 2 + 0.5, world_gen.MAP_SIZE / 2 + 0.5, ang % math.tau)
    return w


def build_counterbalanced_specs(base_seed: int, n_episodes: int) -> list[TwoFactSpec]:
    """Build ``n_episodes`` counterbalanced TwoFactSpec records cycling all factors evenly.

    Counterbalances:
      * dir_a in {0, 1, 2, 3}
      * turn_sign in {+1, -1}
      * vis_which in {"A", "B"}
      * (f_a, f_b) in {(0,0), (0,1), (1,0), (1,1)}
    Cycle period = 4 * 2 * 2 * 4 = 64 (so any multiple of 64 is perfectly balanced across every cell).
    """
    specs = []
    truths = ((0, 0), (0, 1), (1, 0), (1, 1))
    for i in range(n_episodes):
        f_a, f_b = truths[i % 4]
        vis_which = "A" if (i // 4) % 2 == 0 else "B"
        turn_sign = 1 if (i // 8) % 2 == 0 else -1
        dir_a = (i // 16) % 4
        dir_b = (dir_a + turn_sign) % 4
        specs.append(TwoFactSpec(
            seed=base_seed + i,
            dir_a=dir_a,
            turn_sign=turn_sign,
            dir_b=dir_b,
            vis_which=vis_which,
            f_a=f_a,
            f_b=f_b,
        ))
    return specs


def verify_quad_invariants(spec: TwoFactSpec, *, shape: tuple[int, int] = DEFAULT_SHAPE) -> dict:
    """Assert exact bit-for-bit pixel isolation, visible distinctness, and truth distances."""
    worlds_a = {
        (fa, fb): make_two_fact_world(spec.seed, spec.dir_a, spec.dir_b, fa, fb, heading_dir=spec.dir_a, shape=shape)
        for fa in (0, 1) for fb in (0, 1)
    }
    worlds_b = {
        (fa, fb): make_two_fact_world(spec.seed, spec.dir_a, spec.dir_b, fa, fb, heading_dir=spec.dir_b, shape=shape)
        for fa in (0, 1) for fb in (0, 1)
    }
    imgs_a = {k: w.observe() for k, w in worlds_a.items()}
    imgs_b = {k: w.observe() for k, w in worlds_b.items()}

    # 1. Changing hidden fact leaves visible frame 100% bit-for-bit identical
    iso_a = bool(np.array_equal(imgs_a[(0, 0)], imgs_a[(0, 1)]) and np.array_equal(imgs_a[(1, 0)], imgs_a[(1, 1)]))
    iso_b = bool(np.array_equal(imgs_b[(0, 0)], imgs_b[(1, 0)]) and np.array_equal(imgs_b[(0, 1)], imgs_b[(1, 1)]))
    # 2. Changing visible fact visibly changes the frame
    diff_a = int(np.abs(imgs_a[(0, 0)].astype(np.int16) - imgs_a[(1, 0)].astype(np.int16)).max())
    diff_b = int(np.abs(imgs_b[(0, 0)].astype(np.int16) - imgs_b[(0, 1)].astype(np.int16)).max())
    # 3. Simulator wall_ahead matches exact truth labels
    truth_ok = all(
        int(c.wall_ahead(worlds_a[(fa, fb)])) == fa and int(c.wall_ahead(worlds_b[(fa, fb)])) == fb
        for fa in (0, 1) for fb in (0, 1)
    )
    return {
        "iso_a": iso_a,
        "iso_b": iso_b,
        "pixel_isolated": iso_a and iso_b,
        "max_vis_diff_a": diff_a,
        "max_vis_diff_b": diff_b,
        "truth_ok": truth_ok,
    }


def _execute_leg(world: World, enter: bool, *, return_to_start: bool) -> dict:
    """Execute one physical corridor decision in the simulator (enter=FORWARDx11 vs WAITx1)."""
    px0, py0, a0 = world.pose
    truth_wall = int(c.wall_ahead(world))
    coll_steps = 0
    max_proj = 0.0
    if enter:
        for _ in range(TRAVERSE_STEPS):
            bx, by, _ = world.pose
            world.advance(Action.FORWARD)
            ax, ay, _ = world.pose
            step_d = math.hypot(ax - bx, ay - by)
            if step_d < world_gen.MOVE_SPEED - 1e-6:
                coll_steps += 1
            proj = (ax - px0) * math.cos(a0) + (ay - py0) * math.sin(a0)
            if proj > max_proj:
                max_proj = proj
        if return_to_start:
            for _ in range(TRAVERSE_STEPS):
                world.advance(Action.BACKWARD)
    else:
        world.advance(Action.WAIT)
    coll_any = coll_steps > 0
    passed_open = bool(truth_wall == 0 and (not coll_any) and max_proj >= PASSAGE_MIN_CELLS)
    leg_ok = bool(passed_open if truth_wall == 0 else (not coll_any))
    return {
        "truth_wall": truth_wall,
        "entered": bool(enter),
        "collision_any": coll_any,
        "collision_steps": coll_steps,
        "max_forward_progress": round(float(max_proj), 4),
        "passed_open": passed_open,
        "leg_ok": leg_ok,
    }


def execute_two_decision_route(
    world_at_vis: World,
    spec: TwoFactSpec,
    *,
    enter_vis: bool,
    enter_hid: bool,
) -> dict:
    """Execute both corridor decisions physically in the simulator starting at (6.5, 6.5, theta_vis).

    Order: turn 90 deg to theta_hid -> execute Leg Hid (and return to junction) -> turn 90 deg
    back to theta_vis -> execute Leg Vis. Both legs are physically independent: changing f_hid
    while holding f_vis fixed flips Leg Hid's outcome; changing f_vis while holding f_hid fixed
    flips Leg Vis's outcome.
    """
    w = copy.deepcopy(world_at_vis)
    for _ in range(TURN_STEPS_90):
        w.advance(spec.turn_vis_to_hid)
    leg_hid = _execute_leg(w, enter_hid, return_to_start=True)
    for _ in range(TURN_STEPS_90):
        w.advance(spec.turn_hid_to_vis)
    leg_vis = _execute_leg(w, enter_vis, return_to_start=False)
    return {
        "leg_vis": leg_vis,
        "leg_hid": leg_hid,
        "collision_any": bool(leg_vis["collision_any"] or leg_hid["collision_any"]),
        "vis_ok": bool(leg_vis["leg_ok"]),
        "hid_ok": bool(leg_hid["leg_ok"]),
        "route_complete": bool(leg_vis["leg_ok"] and leg_hid["leg_ok"]),
    }


def run_two_fact_prefix(
    model,
    spec: TwoFactSpec,
    *,
    f_vis_mem: int,
    f_hid_mem: int,
    blind: int = DEFAULT_BLIND,
    shape: tuple[int, int] = DEFAULT_SHAPE,
) -> tuple[c.Agent, World, int]:
    """Run pre-gap observation (both headings) + blind gap on a memory world (f_vis_mem, f_hid_mem).

    Returns ``(agent_at_blind_end, mem_world_at_vis, step_idx)``.
    Pre-gap actions:
      * Start facing theta_hid, observe real frame, execute 6 turns to theta_vis (camera ON at each step)
      * At theta_vis, observe real frame, execute WAIT
      * Execute ``blind`` dark WAIT steps (camera OFF)
    Total tokens pushed into context = 7 observed + ``blind`` imagined (9 tokens for blind=2).
    """
    fa = f_vis_mem if spec.vis_which == "A" else f_hid_mem
    fb = f_hid_mem if spec.vis_which == "A" else f_vis_mem
    w = make_two_fact_world(spec.seed, spec.dir_a, spec.dir_b, fa, fb, heading_dir=spec.hid_dir, shape=shape)
    ag = c.Agent(model)
    step = 0
    turn_act = spec.turn_hid_to_vis
    for _ in range(TURN_STEPS_90):
        ag.see(c.Observation(w.observe(), step))
        ag.imagine(turn_act)
        w.advance(turn_act)
        step += 1
    # Now facing theta_vis
    ag.see(c.Observation(w.observe(), step))
    ag.imagine(Action.WAIT)
    w.advance(Action.WAIT)
    step += 1
    # Blind gap (camera OFF)
    for _ in range(blind):
        ag.imagine(Action.WAIT)
        w.advance(Action.WAIT)
        step += 1
    return ag, w, step


def target_world_at_vis(spec: TwoFactSpec, *, shape: tuple[int, int] = DEFAULT_SHAPE) -> World:
    """Return the true target world positioned at (6.5, 6.5) facing theta_vis."""
    return make_two_fact_world(
        spec.seed, spec.dir_a, spec.dir_b, spec.f_a, spec.f_b, heading_dir=spec.vis_dir, shape=shape
    )


def memory_facts_for_arm(spec: TwoFactSpec, arm: str) -> tuple[int, int]:
    """Return ``(f_vis_mem, f_hid_mem)`` for the requested controlled memory condition."""
    if arm == "vis_wrong_hid_right":
        return 1 - spec.f_vis, spec.f_hid
    if arm == "vis_right_hid_wrong":
        return spec.f_vis, 1 - spec.f_hid
    if arm == "both_right":
        return spec.f_vis, spec.f_hid
    if arm == "both_wrong":
        return 1 - spec.f_vis, 1 - spec.f_hid
    raise ValueError(f"Unknown controlled memory arm {arm!r}")


def apply_glimpse(
    pa,
    t_world: World,
    spec: TwoFactSpec,
    step: int,
    *,
    visibility: str = "partial",
    corrupt_fn=None,
) -> int:
    """Apply the recontact glimpse under visibility in {'partial', 'both_visible', 'neither_visible'}."""
    if visibility == "partial":
        frame = t_world.observe()
        if corrupt_fn is not None:
            frame = corrupt_fn(frame)
        pa.see(c.Observation(frame, step))
        return step + 1
    if visibility == "neither_visible":
        blank = np.full_like(t_world.observe(), 128)
        pa.see(c.Observation(blank, step))
        return step + 1
    if visibility == "both_visible":
        w = copy.deepcopy(t_world)
        # Observe visible heading, turn 90 deg to hidden heading (camera ON), observe hidden, turn back (camera ON)
        frame0 = w.observe()
        pa.see(c.Observation(corrupt_fn(frame0) if corrupt_fn is not None else frame0, step))
        step += 1
        for _ in range(TURN_STEPS_90):
            pa.imagine(spec.turn_vis_to_hid)
            w.advance(spec.turn_vis_to_hid)
            fr = w.observe()
            pa.see(c.Observation(corrupt_fn(fr) if corrupt_fn is not None else fr, step))
            step += 1
        for _ in range(TURN_STEPS_90):
            pa.imagine(spec.turn_hid_to_vis)
            w.advance(spec.turn_hid_to_vis)
            fr = w.observe()
            pa.see(c.Observation(corrupt_fn(fr) if corrupt_fn is not None else fr, step))
            step += 1
        return step
    raise ValueError(f"Unknown visibility mode {visibility!r}")


def query_dark_beliefs_and_execute(
    pa,
    t_world: World,
    spec: TwoFactSpec,
    *,
    read_wall_fn,
    h_vis: int = 4,
) -> dict:
    """After recontact glimpse at theta_vis, turn lights off, query both beliefs, and execute route.

    1. ``h_vis`` (default 4) dark WAIT steps at theta_vis -> read ``p_vis_dark`` (same h=4 dark
       horizon as Round 1/2 so ungated Transformers cannot pass on an h=1 shortcut).
    2. Six dark turns (90 deg) from recontact to theta_hid -> read ``p_hid_dark`` (total context
       length 7 + 2 + 1 + 6 = 16, fitting cleanly inside W=16).
    3. Execute the closed-loop 2-decision physical route using ``(p_vis_dark < 0.5, p_hid_dark < 0.5)``.
    """
    ag_vis = pa.clone()
    p_vis_r0 = float(read_wall_fn(ag_vis))
    for _ in range(h_vis):
        ag_vis.imagine(Action.WAIT)
    p_vis_dark = float(read_wall_fn(ag_vis))

    ag_hid = pa.clone()
    for _ in range(TURN_STEPS_90):
        ag_hid.imagine(spec.turn_vis_to_hid)
    p_hid_dark = float(read_wall_fn(ag_hid))

    vis_pred = int(p_vis_dark >= 0.5)
    hid_pred = int(p_hid_dark >= 0.5)
    vis_correct = int(vis_pred == spec.f_vis)
    hid_correct = int(hid_pred == spec.f_hid)
    joint_belief = int(vis_correct == 1 and hid_correct == 1)

    route = execute_two_decision_route(
        t_world,
        spec,
        enter_vis=(p_vis_dark < 0.5),
        enter_hid=(p_hid_dark < 0.5),
    )
    return {
        "p_vis_r0": p_vis_r0,
        "p_vis_dark": p_vis_dark,
        "p_hid_dark": p_hid_dark,
        "vis_correct": vis_correct,
        "hid_correct": hid_correct,
        "joint_belief": joint_belief,
        "route": route,
    }
