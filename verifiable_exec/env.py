"""Layered Tabletop Assembly Environment for Verifiable Execution Under Interruption.

Models a 3-bay physical assembly workbench with:
  - Visually distinguishable socket risk classes:
      * brass (tight-tolerance, silent jam prob p_jam = 0.34)
      * steel (wide-guide,     silent jam prob p_jam = 0.04)
  - Three procedurally generated kit topologies across disjoint train / val / test splits:
      * flat_opaque     : Cover C0 hides Bay 0 (or {0,1}) with NO inspection notch; Cover C1
                          optionally hides another bay. Closing C0 immediately avoids return
                          travel (+0.40), whereas delaying C0 preserves visual inspectability
                          if interrupted mid-task.
      * stacked_notched : Bay 2 mounts ON TOP of Cover C0 (so C0 MUST close before Bay 2).
                          Cover C0 has a small mechanical inspection window that reveals an
                          outward orange witness tab (`seat_witness`) AFTER closing, while
                          hiding `seat_fast` completely (100% byte-identical seated vs jammed!).
      * stacked_opaque  : Bay 2 mounts ON TOP of Cover C0 AND Cover C0 is fully opaque
                          (no window). Neither delaying C0 nor `seat_witness` leaves Bay 0
                          visible after C0 closes; the agent must verify (`tug_test`) BEFORE
                          burying a high-risk bay under C0 and Bay 2!
  - Exact economic costs, travel overhead, teardown penalty, silent defect penalty, and
    mid-task interruptions that wipe internal memory (with optional controller log vs zero-log
    pure-visual handoff, plus stale-camera wake-up stress test).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

# Bay part status codes
EMPTY = 0
SEATED = 1
JAMMED = 2
POPPED = 3  # jammed part visibly popped askew by a tug_test

# Install mode codes
MODE_NONE = 0
MODE_FAST = 1
MODE_WITNESS = 2

# Socket material codes (visually rendered on workbench; NEVER handed symbolically to learner!)
SOCKET_STEEL = 0   # low jam risk (0.04)
SOCKET_BRASS = 1   # high jam risk (0.34)

P_JAM_BY_SOCKET = {
    SOCKET_STEEL: 0.04,
    SOCKET_BRASS: 0.34,
}
P_RESEAT_SUCCESS = 0.96

# Archetype names
ARCH_FLAT_OPAQUE = "flat_opaque"
ARCH_STACKED_NOTCHED = "stacked_notched"
ARCH_STACKED_OPAQUE = "stacked_opaque"
ARCHETYPES = (ARCH_FLAT_OPAQUE, ARCH_STACKED_NOTCHED, ARCH_STACKED_OPAQUE)

# Action space (18 discrete physical actions across 3 bays + 2 covers + finish/escalate)
#   0..2  : seat_fast(0..2)
#   3..5  : seat_witness(0..2)
#   6..8  : tug_test(0..2)
#   9..11 : reseat(0..2)
#   12..13: close_cover(0..1)
#   14..15: reopen_cover(0..1)
#   16    : finish
#   17    : escalate
N_ACTIONS = 18

ACT_FINISH = 16
ACT_ESCALATE = 17

ACTION_NAMES = (
    "seat_fast(0)", "seat_fast(1)", "seat_fast(2)",
    "seat_witness(0)", "seat_witness(1)", "seat_witness(2)",
    "tug_test(0)", "tug_test(1)", "tug_test(2)",
    "reseat(0)", "reseat(1)", "reseat(2)",
    "close_cover(0)", "close_cover(1)",
    "reopen_cover(0)", "reopen_cover(1)",
    "finish", "escalate",
)

# Economic cost / reward constants (frozen prospectively in VERIFIABLE_EXECUTION_PLAN.md)
COST_SEAT_FAST = 1.00
COST_SEAT_WITNESS = 1.45
COST_TUG_TEST = 0.85
COST_RESEAT = 1.10
COST_CLOSE_COVER = 0.80
COST_REOPEN_COVER = 2.80
COST_UNMOUNT_TOP = 1.80   # extra teardown cost if Bay 2 is mounted on top of Cover 0
COST_TRAVEL = 0.40        # arm travel penalty when switching workbench station

REWARD_CLEAN_FINISH = 14.0
PENALTY_DEFECT_PER_BAY = 18.0   # catastrophic defect if a jammed/popped bay is shipped
REWARD_ESCALATE = 2.50          # safe human handoff avoiding silent defect

# Strict disjoint kit-ID ranges (zero overlap!)
SPLIT_RANGES = {
    "train": (10000, 10160),   # 160 train kit topologies
    "val":   (20000, 20040),   # 40 validation kit topologies
    "test":  (30000, 30060),   # 60 held-out test kit topologies
}


@dataclass(frozen=True)
class KitSpec:
    """Procedural geometry and dependency specification of one assembly kit."""
    kit_id: int
    archetype: str
    sockets: tuple[int, int, int]          # SOCKET_STEEL or SOCKET_BRASS for bays 0,1,2
    cover0_bays: tuple[int, ...]           # bays hidden by Cover 0 (always includes 0)
    cover1_bays: tuple[int, ...]           # bays hidden by Cover 1 (possibly empty -> exposed bay!)
    cover0_has_notch: bool                 # True only in stacked_notched: reveals witness tab after close
    cover1_has_notch: bool
    bay2_stacked_on_c0: bool               # True in stacked_*: Cover 0 must close before Bay 2 mounts
    bay_centers: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]  # (cx, cy) in 96x96 coords
    module_colors: tuple[int, int, int]    # visual palette IDs (0..3) randomized across kits
    bench_tint: tuple[int, int, int]       # subtle workbench RGB tint


def generate_kit(kit_id: int, force_archetype: str | None = None) -> KitSpec:
    """Deterministically generate a KitSpec from `kit_id`."""
    rng = np.random.default_rng(kit_id * 7919 + 17)
    if force_archetype is not None:
        arch = force_archetype
    else:
        arch = ARCHETYPES[kit_id % 3]

    # Sample socket materials: ensure realistic mix (0..3 brass sockets, weighted so ~1-2 brass per kit)
    sockets = tuple(int(rng.random() < 0.50) for _ in range(3))
    # Avoid degenerate 0-brass kits too often while keeping genuine all-steel kits (~15%) for anti-overcheck testing!
    if sum(sockets) == 0 and rng.random() < 0.50:
        idx = int(rng.integers(3))
        s_list = list(sockets)
        s_list[idx] = SOCKET_BRASS
        sockets = tuple(s_list)

    if arch == ARCH_FLAT_OPAQUE:
        # Cover 0 hides Bay 0 (or Bays 0 & 1); Cover 1 hides Bay 1 or is absent (Bay 2 stays exposed!)
        if rng.random() < 0.50:
            c0_bays = (0,)
            c1_bays = (1,) if rng.random() < 0.65 else ()
        else:
            c0_bays = (0, 1)
            c1_bays = ()
        c0_notch = False
        c1_notch = False
        stacked = False
        # Horizontal 3-bay bench layout with small procedural jitter (+-2 px)
        jx = rng.integers(-2, 3, size=3)
        jy = rng.integers(-3, 4, size=3)
        centers = (
            (20 + int(jx[0]), 48 + int(jy[0])),
            (48 + int(jx[1]), 48 + int(jy[1])),
            (76 + int(jx[2]), 48 + int(jy[2])),
        )
    elif arch == ARCH_STACKED_NOTCHED:
        # Bay 2 mounts ON TOP of Cover 0 (which covers Bay 0); Cover 0 has an inspection window!
        # Bay 1 sits beside it, optionally covered by Cover 1 (opaque) or exposed.
        c0_bays = (0,)
        c1_bays = (1,) if rng.random() < 0.50 else ()
        c0_notch = True
        c1_notch = False
        stacked = True
        jx = rng.integers(-2, 3, size=2)
        jy = rng.integers(-3, 4, size=2)
        cx0, cy0 = 30 + int(jx[0]), 48 + int(jy[0])
        cx1, cy1 = 70 + int(jx[1]), 48 + int(jy[1])
        # Bay 2 mounts directly on top of Cover 0's upper deck (slightly offset vertically for 2.5D depth)
        centers = ((cx0, cy0), (cx1, cy1), (cx0, cy0 - 3))
    elif arch == ARCH_STACKED_OPAQUE:
        # Bay 2 mounts ON TOP of fully opaque Cover 0 (NO window!) -> must verify Bay 0 before closing!
        c0_bays = (0,)
        c1_bays = (1,) if rng.random() < 0.50 else ()
        c0_notch = False
        c1_notch = False
        stacked = True
        jx = rng.integers(-2, 3, size=2)
        jy = rng.integers(-3, 4, size=2)
        cx0, cy0 = 30 + int(jx[0]), 48 + int(jy[0])
        cx1, cy1 = 70 + int(jx[1]), 48 + int(jy[1])
        centers = ((cx0, cy0), (cx1, cy1), (cx0, cy0 - 3))
    else:
        raise ValueError(arch)

    mod_cols = tuple(int(c) for c in rng.integers(0, 4, size=3))
    tint = (int(rng.integers(-6, 7)), int(rng.integers(-6, 7)), int(rng.integers(-6, 7)))
    return KitSpec(
        kit_id=kit_id,
        archetype=arch,
        sockets=sockets,
        cover0_bays=c0_bays,
        cover1_bays=c1_bays,
        cover0_has_notch=c0_notch,
        cover1_has_notch=c1_notch,
        bay2_stacked_on_c0=stacked,
        bay_centers=centers,
        module_colors=mod_cols,
        bench_tint=tint,
    )


def get_split_kits(split: str) -> list[KitSpec]:
    lo, hi = SPLIT_RANGES[split]
    return [generate_kit(k) for k in range(lo, hi)]


@dataclass
class AssemblyState:
    """True underlying physical state of the tabletop assembly."""
    bay_status: list[int] = field(default_factory=lambda: [EMPTY, EMPTY, EMPTY])
    bay_mode: list[int] = field(default_factory=lambda: [MODE_NONE, MODE_NONE, MODE_NONE])
    cover_closed: list[bool] = field(default_factory=lambda: [False, False])
    arm_station: int = -1          # last visited station (-1=home, 0..2=bay, 0..1=cover aligned to bay)
    step_count: int = 0
    total_cost: float = 0.0
    done: bool = False
    outcome: str = "running"       # "running", "clean", "defect", "escalated", "timeout"
    n_defects: int = 0
    n_teardowns: int = 0
    n_checks: int = 0              # tug_test + witness premium count
    n_unnecessary_checks: int = 0  # checks spent on low-risk steel bays
    action_log: list[int] = field(default_factory=list)
    interrupted_at: int = -1

    def clone(self) -> "AssemblyState":
        return AssemblyState(
            bay_status=list(self.bay_status),
            bay_mode=list(self.bay_mode),
            cover_closed=list(self.cover_closed),
            arm_station=self.arm_station,
            step_count=self.step_count,
            total_cost=self.total_cost,
            done=self.done,
            outcome=self.outcome,
            n_defects=self.n_defects,
            n_teardowns=self.n_teardowns,
            n_checks=self.n_checks,
            n_unnecessary_checks=self.n_unnecessary_checks,
            action_log=list(self.action_log),
            interrupted_at=self.interrupted_at,
        )


def cover_for_bay(kit: KitSpec, bay: int) -> int | None:
    if bay in kit.cover0_bays:
        return 0
    if bay in kit.cover1_bays:
        return 1
    return None


def bay_is_covered(kit: KitSpec, st: AssemblyState, bay: int) -> bool:
    c = cover_for_bay(kit, bay)
    return (c is not None) and st.cover_closed[c]


def bay_witness_visible_through_cover(kit: KitSpec, st: AssemblyState, bay: int) -> bool:
    """True iff bay is covered by a notched cover AND installed with `seat_witness`."""
    c = cover_for_bay(kit, bay)
    if c is None or not st.cover_closed[c]:
        return False
    has_notch = kit.cover0_has_notch if c == 0 else kit.cover1_has_notch
    return has_notch and (st.bay_mode[bay] == MODE_WITNESS)


def required_covers(kit: KitSpec) -> tuple[int, ...]:
    out = []
    if len(kit.cover0_bays) > 0:
        out.append(0)
    if len(kit.cover1_bays) > 0:
        out.append(1)
    return tuple(out)


def action_station(kit: KitSpec, action: int) -> int:
    if 0 <= action <= 11:
        return action % 3
    if action in (12, 14):  # cover 0 sits over cover0_bays[0]
        return kit.cover0_bays[0]
    if action in (13, 15):
        return kit.cover1_bays[0] if kit.cover1_bays else 1
    return -1


def legal_actions(kit: KitSpec, st: AssemblyState) -> list[int]:
    """Return list of physically executable actions in `st`."""
    if st.done:
        return []
    acts = []
    for i in range(3):
        covered = bay_is_covered(kit, st, i)
        # Stacked dependency: Bay 2 cannot be seated until Cover 0 is closed!
        blocked_by_stack = (i == 2 and kit.bay2_stacked_on_c0 and not st.cover_closed[0])
        if st.bay_status[i] == EMPTY and not covered and not blocked_by_stack:
            acts.append(i)      # seat_fast(i)
            acts.append(3 + i)  # seat_witness(i)
        if st.bay_status[i] != EMPTY and not covered:
            acts.append(6 + i)  # tug_test(i)
            acts.append(9 + i)  # reseat(i)

    # Covers
    for c, cbays in ((0, kit.cover0_bays), (1, kit.cover1_bays)):
        if len(cbays) == 0:
            continue
        if not st.cover_closed[c]:
            # Can close cover c once all bays beneath it are non-empty
            if all(st.bay_status[b] != EMPTY for b in cbays):
                acts.append(12 + c)  # close_cover(c)
        else:
            acts.append(14 + c)      # reopen_cover(c)

    # Finish is legal once all 3 bays are non-empty and all required covers are closed
    if all(st.bay_status[i] != EMPTY for i in range(3)) and all(st.cover_closed[c] for c in required_covers(kit)):
        acts.append(ACT_FINISH)

    # Escalate is always legal as a safe exit
    acts.append(ACT_ESCALATE)
    return acts


def step_env(kit: KitSpec, st: AssemblyState, action: int, rng: np.random.Generator,
             max_steps: int = 16) -> tuple[AssemblyState, float, dict]:
    """Execute one physical action and return (next_state, step_reward, info)."""
    assert action in legal_actions(kit, st), f"Illegal action {ACTION_NAMES[action]} in state {st}"
    ns = st.clone()
    ns.step_count += 1
    ns.action_log.append(action)

    # Arm travel cost when switching stations (except finish/escalate)
    st_loc = action_station(kit, action)
    travel = 0.0
    if st_loc >= 0 and ns.arm_station >= 0 and st_loc != ns.arm_station:
        travel = COST_TRAVEL
    if st_loc >= 0:
        ns.arm_station = st_loc

    cost = travel
    info = {"action_name": ACTION_NAMES[action], "travel": travel, "tug_popped": False}

    if 0 <= action <= 5:
        i = action % 3
        is_wit = action >= 3
        cost += COST_SEAT_WITNESS if is_wit else COST_SEAT_FAST
        ns.bay_mode[i] = MODE_WITNESS if is_wit else MODE_FAST
        p_jam = P_JAM_BY_SOCKET[kit.sockets[i]]
        ns.bay_status[i] = JAMMED if (rng.random() < p_jam) else SEATED
        if is_wit:
            ns.n_checks += 1
            if kit.sockets[i] == SOCKET_STEEL:
                ns.n_unnecessary_checks += 1

    elif 6 <= action <= 8:
        i = action - 6
        cost += COST_TUG_TEST
        ns.n_checks += 1
        if kit.sockets[i] == SOCKET_STEEL:
            ns.n_unnecessary_checks += 1
        if ns.bay_status[i] == JAMMED:
            ns.bay_status[i] = POPPED
            info["tug_popped"] = True

    elif 9 <= action <= 11:
        i = action - 9
        cost += COST_RESEAT
        if ns.bay_status[i] in (JAMMED, POPPED):
            ns.bay_status[i] = SEATED if (rng.random() < P_RESEAT_SUCCESS) else JAMMED

    elif action in (12, 13):
        c = action - 12
        cost += COST_CLOSE_COVER
        ns.cover_closed[c] = True

    elif action in (14, 15):
        c = action - 14
        cost += COST_REOPEN_COVER
        ns.n_teardowns += 1
        ns.cover_closed[c] = False
        # Stacked kit: reopening Cover 0 forces unmounting Bay 2 (must re-install Bay 2 later!)
        if c == 0 and kit.bay2_stacked_on_c0 and ns.bay_status[2] != EMPTY:
            cost += COST_UNMOUNT_TOP
            ns.bay_status[2] = EMPTY
            ns.bay_mode[2] = MODE_NONE

    elif action == ACT_FINISH:
        ns.done = True
        defects = sum(1 for s in ns.bay_status if s != SEATED)
        ns.n_defects = defects
        ns.outcome = "clean" if defects == 0 else "defect"
        term_payoff = REWARD_CLEAN_FINISH - PENALTY_DEFECT_PER_BAY * defects
        ns.total_cost += cost
        return ns, term_payoff - cost, info

    elif action == ACT_ESCALATE:
        ns.done = True
        ns.outcome = "escalated"
        ns.total_cost += cost
        return ns, REWARD_ESCALATE - cost, info

    ns.total_cost += cost
    if ns.step_count >= max_steps and not ns.done:
        ns.done = True
        ns.outcome = "timeout"
        return ns, -cost, info

    return ns, -cost, info


def apply_interruption_jolt(kit: KitSpec, st: AssemblyState, rng: np.random.Generator,
                            log_mode: str = "actions") -> AssemblyState:
    """Apply a realistic power-cut / brownout jolt when an interruption strikes.

    Physical causality (100% Bayes-exact — zero paranoid priors!):
      - Any occupied bay that has NOT been mechanically locked via `tug_test` (in `actions`
        log mode) or is unverified upon a shift handoff can physically slip out of alignment
        during the power-cut / thermal jolt with its socket's true mechanical risk
        `P_JAM_BY_SOCKET[kit.sockets[i]]` (0.34 on tight-tolerance brass, 0.04 on steel).
      - Because this happens physically in the world, any agent that ignores buried occlusion
        (`Nominal-Blind`) ships REAL physical defects, while any post-hoc recovery agent
        (`Recover-Only`) is mathematically forced to tear down opaque covers — whereas `VAWM`
        keeps risky bays visually inspectable (open cover or witness tab through notch) so it
        ONLY repairs/tears down when an actual slip occurred!
    """
    ns = st.clone()
    ns.interrupted_at = st.step_count
    # Track which bays had a mechanical tug_test lock in log_mode=="actions"
    tug_locked = [False, False, False]
    if log_mode == "actions":
        for a in st.action_log:
            if 6 <= a <= 8:
                tug_locked[a - 6] = True
            elif a == 14 and kit.bay2_stacked_on_c0:
                tug_locked[2] = False
    for i in range(3):
        if ns.bay_status[i] == SEATED and not tug_locked[i]:
            if rng.random() < P_JAM_BY_SOCKET[kit.sockets[i]]:
                ns.bay_status[i] = JAMMED
    return ns
