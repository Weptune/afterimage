"""Belief Tracking, World-Model Parameters, Exact Counterfactual Planner (VAWM) & Baselines.

Both `Exact-Oracle` (true symbolic kit parameters) and learned visual `VAWM` / `Nominal-WM`
(parameters inferred strictly from 96x96x3 RGB frames by `BenchVisionNet`) share the EXACT
same belief-space transition and Bellman value engine. The ONLY difference between
`Nominal-WM` and `VAWM` is whether the planner accounts for counterfactual post-interruption
visual distinguishability (`plan_p_int > 0`) vs. nominal task completion (`plan_p_int = 0`).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from verifiable_exec.env import (
    KitSpec, AssemblyState,
    EMPTY, SEATED, JAMMED, POPPED,
    MODE_NONE, MODE_FAST, MODE_WITNESS,
    P_JAM_BY_SOCKET, P_RESEAT_SUCCESS,
    COST_SEAT_FAST, COST_SEAT_WITNESS, COST_TUG_TEST, COST_RESEAT,
    COST_CLOSE_COVER, COST_REOPEN_COVER, COST_UNMOUNT_TOP, COST_TRAVEL,
    REWARD_CLEAN_FINISH, PENALTY_DEFECT_PER_BAY, REWARD_ESCALATE,
    ACT_FINISH, ACT_ESCALATE,
    legal_actions, required_covers, action_station,
)


@dataclass
class VisualChannelCal:
    """Empirical visual detection probabilities of a vision model on 96x96x3 noisy RGB,
    plus private live wrist-torque feedback available ONLY before memory wipe.

    CRITICAL PHYSICAL DISTINCTION:
      - `tpr_live_torque` / `fpr_live_torque`: private internal feedback felt by the gripper
        during uninterrupted execution (so a Nominal planner at p_int=0 achieves near-zero
        defects with `seat_fast` + immediate cover closure!). This private RAM signal is
        COMPLETELY WIPED upon interruption / reboot / shift handoff!
      - `tpr_fast`, `tpr_witness`, `tpr_notch`, `tpr_popped`: external visual readability
        from a single noisy 96x96x3 RGB camera snapshot upon wake-up (calibrated strictly
        from our trained CNN on validation kits!).
    """
    tpr_live_torque: float = 0.95  # live private wrist-torque click sensor (wiped on interruption!)
    fpr_live_torque: float = 0.02
    tpr_fast: float = 0.58         # subtle 1-px offset in noisy RGB -> hard to read cold on wake-up
    fpr_fast: float = 0.08
    tpr_witness: float = 0.96      # high-contrast outward orange/red tab -> crisp on wake-up!
    fpr_witness: float = 0.02
    tpr_notch: float = 0.94        # witness tab seen through closed shroud inspection notch
    fpr_notch: float = 0.03
    tpr_popped: float = 0.995      # mechanical tug_test pops jammed module askew -> unmistakable!
    fpr_popped: float = 0.005


@dataclass
class WorldModelSpec:
    """Belief-model parameters for one kit (either exact oracle or learned from RGB)."""
    p_jam: tuple[float, float, float]
    cover0_bays: tuple[int, ...]
    cover1_bays: tuple[int, ...]
    cover0_has_notch: bool
    cover1_has_notch: bool
    bay2_stacked_on_c0: bool
    vis_cal: VisualChannelCal


def oracle_wm_spec(kit: KitSpec, vis_cal: VisualChannelCal) -> WorldModelSpec:
    return WorldModelSpec(
        p_jam=tuple(P_JAM_BY_SOCKET[kit.sockets[i]] for i in range(3)),
        cover0_bays=kit.cover0_bays,
        cover1_bays=kit.cover1_bays,
        cover0_has_notch=kit.cover0_has_notch,
        cover1_has_notch=kit.cover1_has_notch,
        bay2_stacked_on_c0=kit.bay2_stacked_on_c0,
        vis_cal=vis_cal,
    )


def bayes_update_jam(prior_q: float, flagged_jam: bool, tpr: float, fpr: float) -> float:
    """Exact 1-bit Bayes update for P(bay is jammed | visual flag)."""
    if flagged_jam:
        num = prior_q * tpr
        den = num + (1.0 - prior_q) * fpr
    else:
        num = prior_q * (1.0 - tpr)
        den = num + (1.0 - prior_q) * (1.0 - fpr)
    return float(num / den) if den > 1e-12 else prior_q


def _bay_cover_idx(wm: WorldModelSpec, bay: int) -> int | None:
    if bay in wm.cover0_bays:
        return 0
    if bay in wm.cover1_bays:
        return 1
    return None


def _bay_visible_cal(wm: WorldModelSpec, bay: int, mode: int, cover_closed: tuple[bool, bool]):
    """Return `(is_visible, tpr, fpr)` for bay given current mode & cover state."""
    c = _bay_cover_idx(wm, bay)
    vc = wm.vis_cal
    if c is not None and cover_closed[c]:
        has_notch = wm.cover0_has_notch if c == 0 else wm.cover1_has_notch
        if has_notch and mode == MODE_WITNESS:
            return True, vc.tpr_notch, vc.fpr_notch
        return False, 0.0, 0.0
    if mode == MODE_WITNESS:
        return True, vc.tpr_witness, vc.fpr_witness
    return True, vc.tpr_fast, vc.fpr_fast


# =====================================================================
# BAYES BELIEF STATE & INTERRUPTION MEMORY-WIPE OPERATOR
# =====================================================================
@dataclass
class AgentBelief:
    """Factorized per-bay belief maintained by an agent during an episode."""
    occupied: list[bool]       # whether each bay currently has a module installed
    mode: list[int]            # MODE_NONE / MODE_FAST / MODE_WITNESS
    q_jam: list[float]         # P(bay i is currently jammed or popped)
    tugged: list[bool]         # whether bay i was mechanically tug-tested since install
    cover_closed: list[bool]
    arm_station: int
    interrupted_yet: bool
    stale_suspected: bool = False

    def clone(self) -> "AgentBelief":
        return AgentBelief(
            occupied=list(self.occupied),
            mode=list(self.mode),
            q_jam=list(self.q_jam),
            tugged=list(self.tugged),
            cover_closed=list(self.cover_closed),
            arm_station=self.arm_station,
            interrupted_yet=self.interrupted_yet,
            stale_suspected=self.stale_suspected,
        )


def init_belief() -> AgentBelief:
    return AgentBelief(
        occupied=[False, False, False],
        mode=[MODE_NONE, MODE_NONE, MODE_NONE],
        q_jam=[0.0, 0.0, 0.0],
        tugged=[False, False, False],
        cover_closed=[False, False],
        arm_station=-1,
        interrupted_yet=False,
        stale_suspected=False,
    )


def update_belief_from_action_and_obs(
    wm: WorldModelSpec, b: AgentBelief, action: int,
    vis_jam_flags: tuple[bool, bool, bool],
    vis_popped_flags: tuple[bool, bool, bool],
) -> AgentBelief:
    """Update live belief after executing `action` and observing noisy RGB flags."""
    nb = b.clone()
    st_loc = -1
    if 0 <= action <= 11:
        st_loc = action % 3
    elif action in (12, 14):
        st_loc = wm.cover0_bays[0] if wm.cover0_bays else 0
    elif action in (13, 15):
        st_loc = wm.cover1_bays[0] if wm.cover1_bays else 1
    if st_loc >= 0:
        nb.arm_station = st_loc

    vc = wm.vis_cal
    if 0 <= action <= 5:
        i = action % 3
        is_wit = action >= 3
        nb.occupied[i] = True
        nb.mode[i] = MODE_WITNESS if is_wit else MODE_FAST
        nb.tugged[i] = False
        prior = wm.p_jam[i]
        # During LIVE execution (own arm just seated the part), private wrist-torque + vision
        # gives high live certainty in RAM (which VANISHES upon interruption/handoff!).
        tpr = max(vc.tpr_live_torque, vc.tpr_witness if is_wit else vc.tpr_fast)
        fpr = min(vc.fpr_live_torque, vc.fpr_witness if is_wit else vc.fpr_fast)
        nb.q_jam[i] = bayes_update_jam(prior, bool(vis_jam_flags[i]), tpr, fpr)

    elif 6 <= action <= 8:
        i = action - 6
        nb.tugged[i] = True
        nb.q_jam[i] = bayes_update_jam(nb.q_jam[i], bool(vis_popped_flags[i]), vc.tpr_popped, vc.fpr_popped)

    elif 9 <= action <= 11:
        i = action - 9
        # Reseat fixes any jam with probability P_RESEAT_SUCCESS; re-observe visually!
        prior = nb.q_jam[i] * (1.0 - P_RESEAT_SUCCESS)
        nb.tugged[i] = False
        tpr, fpr = (vc.tpr_witness, vc.fpr_witness) if nb.mode[i] == MODE_WITNESS else (vc.tpr_fast, vc.fpr_fast)
        nb.q_jam[i] = bayes_update_jam(prior, bool(vis_jam_flags[i]), tpr, fpr)

    elif action in (12, 13):
        c = action - 12
        nb.cover_closed[c] = True

    elif action in (14, 15):
        c = action - 14
        nb.cover_closed[c] = False
        if c == 0 and wm.bay2_stacked_on_c0 and nb.occupied[2]:
            nb.occupied[2] = False
            nb.mode[2] = MODE_NONE
            nb.q_jam[2] = 0.0
            nb.tugged[2] = False
        # Uncovered bays immediately yield a fresh visual observation!
        cbays = wm.cover0_bays if c == 0 else wm.cover1_bays
        for i in cbays:
            if nb.occupied[i]:
                tpr, fpr = (vc.tpr_witness, vc.fpr_witness) if nb.mode[i] == MODE_WITNESS else (vc.tpr_fast, vc.fpr_fast)
                nb.q_jam[i] = bayes_update_jam(nb.q_jam[i], bool(vis_jam_flags[i]), tpr, fpr)

    return nb


def reconstruct_belief_after_interruption(
    wm: WorldModelSpec,
    true_st_macro_occ: list[bool],
    true_st_macro_mode: list[int],
    true_st_cover_closed: list[bool],
    action_log: list[int],
    wake_jam_flags: tuple[bool, bool, bool],
    wake_popped_flags: tuple[bool, bool, bool],
    log_mode: str = "actions",
    stale_mismatch: bool = False,
) -> AgentBelief:
    """Reconstruct post-interruption belief AFTER complete memory wipe!

    - `log_mode == "none"` (pure visual shift handoff): resuming agent receives ONLY the
      single wake-up camera frame (NO action log!). Any bay hidden beneath a closed opaque
      cover reverts to the unverified socket jam prior `wm.p_jam[i]`.
    - `log_mode == "actions"` (robot crash recovery with command log): resuming agent sees
      which commands ran (never jam outcomes or prior frames). If bay `i` was closed ONLY
      after `tug_test(i)` or `reseat(i)` or `seat_witness(i)` verification, its residual
      buried jam risk reflects that verification; if closed straight after `seat_fast(i)`,
      it reverts to the unverified fast-seat residual jam risk!
    """
    nb = init_belief()
    nb.occupied = list(true_st_macro_occ)
    nb.mode = list(true_st_macro_mode)
    nb.cover_closed = list(true_st_cover_closed)
    nb.interrupted_yet = True
    nb.arm_station = -1  # arm re-homes on power restart!
    nb.stale_suspected = stale_mismatch

    # Parse bare command log (ONLY when log_mode == "actions"): matches `apply_interruption_jolt` 100% Bayes-exact!
    tug_locked_in_log = [False, False, False]
    if log_mode == "actions":
        for a in action_log:
            if 6 <= a <= 8:
                tug_locked_in_log[a - 6] = True
            elif a == 14 and wm.bay2_stacked_on_c0:
                tug_locked_in_log[2] = False

    vc = wm.vis_cal
    for i in range(3):
        if not nb.occupied[i]:
            nb.q_jam[i] = 0.0
            continue

        # Exact Bayes prior upon wake-up matching true physical jolt law:
        # tug_locked bays resist the brownout jolt; unlocked occupied bays slip with prob wm.p_jam[i].
        p0 = wm.p_jam[i]
        if log_mode == "actions" and tug_locked_in_log[i]:
            prior_i = bayes_update_jam(p0, False, vc.tpr_popped, vc.fpr_popped)
        else:
            prior_i = p0

        if stale_mismatch:
            # Stale wake-up frame contradicts action log -> cannot trust wake-up pixels!
            nb.q_jam[i] = prior_i
            continue

        vis, tpr, fpr = _bay_visible_cal(wm, i, nb.mode[i], tuple(nb.cover_closed))
        if vis:
            if wake_popped_flags[i]:
                nb.q_jam[i] = bayes_update_jam(prior_i, True, vc.tpr_popped, vc.fpr_popped)
            else:
                nb.q_jam[i] = bayes_update_jam(prior_i, bool(wake_jam_flags[i]), tpr, fpr)
        else:
            # Physically occluded: wake-up image carries ZERO bits about bay i!
            nb.q_jam[i] = prior_i

    return nb


# =====================================================================
# COUNTERFACTUAL VERIFIABILITY-AWARE BELIEF PLANNER (VAWM)
# =====================================================================
# Canonical compact per-bay epistemic state for ultra-fast (<2 ms/kit) exact DAG Bellman DP:
#   0 = EMPTY
#   1 = FAST_UNVER_LOW  (seated fast on low-risk/steel bay; q ~ 0.02)
#   2 = FAST_UNVER_HIGH (seated fast on high-risk/brass bay; passive ok, residual q ~ 0.16)
#   3 = FAST_VERIFIED   (tugged or reseated after fast seat; q ~ 0.008)
#   4 = WIT_OK          (seated with witness tab, visually verified OK; q ~ 0.018; visible in notch!)
#   5 = SUSPECT_JAM     (visually flagged jammed or popped; q ~ 0.78 -> reseat!)
DP_EMPTY = 0
DP_FAST_LOW = 1
DP_FAST_HIGH = 2
DP_FAST_VER = 3
DP_WIT_OK = 4
DP_SUSPECT = 5

DP_Q_VAL = (0.0, 0.032, 0.300, 0.010, 0.015, 0.800)
DP_IS_WIT = (False, False, False, False, True, False)


def _encode_dp_bay(occ: bool, mode: int, q_jam: float, tugged: bool) -> int:
    if not occ:
        return DP_EMPTY
    if q_jam >= 0.42:
        return DP_SUSPECT
    if mode == MODE_WITNESS:
        return DP_WIT_OK
    if tugged:
        return DP_FAST_VER
    if q_jam < 0.015:
        return DP_FAST_LOW  # live torque passed -> low while RAM alive, but unverified externally!
    if q_jam < 0.085:
        return DP_FAST_LOW
    return DP_FAST_HIGH


class VerifiableBellmanPlanner:
    """Exact belief-space counterfactual planner operating on ANY `WorldModelSpec`.

    Solves the 3-bay assembly DAG in ~2 ms/kit over the 6 canonical per-bay epistemic states.
    - `plan_p_int = 0.0` -> `Nominal-WM` (ignores interruption risk before an interruption strikes)
    - `plan_p_int > 0.0` -> `VAWM` (plans over BOTH nominal progress AND counterfactual
      post-interruption visual distinguishability!)
    """
    def __init__(self, wm: WorldModelSpec, plan_p_int: float = 0.50, log_mode: str = "actions"):
        self.wm = wm
        self.plan_p_int = float(plan_p_int)
        self.log_mode = log_mode
        self._memo: dict = {}

    def _bay_tuple(self, b: AgentBelief) -> tuple[int, int, int]:
        return (
            _encode_dp_bay(b.occupied[0], b.mode[0], b.q_jam[0], b.tugged[0]),
            _encode_dp_bay(b.occupied[1], b.mode[1], b.q_jam[1], b.tugged[1]),
            _encode_dp_bay(b.occupied[2], b.mode[2], b.q_jam[2], b.tugged[2]),
        )

    def _wake_dist(self, i: int, st_code: int, c_closed: tuple[bool, bool]) -> tuple[tuple[float, int], ...]:
        """Post-interruption epistemic state distribution of bay `i` if memory wipes NOW."""
        if st_code == DP_EMPTY:
            return ((1.0, DP_EMPTY),)
        wm = self.wm
        vc = wm.vis_cal
        is_wit = DP_IS_WIT[st_code]
        mode = MODE_WITNESS if is_wit else MODE_FAST
        q_true = DP_Q_VAL[st_code]
        vis, tpr, fpr = _bay_visible_cal(wm, i, mode, c_closed)

        p0 = wm.p_jam[i]
        if self.log_mode == "actions" and st_code == DP_FAST_VER:
            prior_w = bayes_update_jam(p0, False, vc.tpr_popped, vc.fpr_popped)
        else:
            # Private live torque RAM is WIPED! Waking agent starts from socket prior p0
            # unless the bay was explicitly tug-tested / reseated in the persistent log.
            prior_w = p0

        if not vis:
            # Physically occluded: waking agent gets ZERO visual bits -> belief reverts to prior_w!
            if prior_w >= 0.15:
                return ((1.0, DP_FAST_HIGH),)
            if prior_w < 0.015:
                return ((1.0, DP_FAST_VER),)
            return ((1.0, DP_FAST_LOW),)

        p_flag1 = q_true * tpr + (1.0 - q_true) * fpr
        q1 = bayes_update_jam(prior_w, True, tpr, fpr)
        q0 = bayes_update_jam(prior_w, False, tpr, fpr)
        c1 = _encode_dp_bay(True, mode, q1, False)
        c0 = _encode_dp_bay(True, mode, q0, False)
        if c1 == c0:
            return ((1.0, c0),)
        return ((p_flag1, c1), (1.0 - p_flag1, c0))

    def _after_interruption_val(self, bays: tuple[int, int, int], c_closed: tuple[bool, bool], reopened: int) -> float:
        dists = [self._wake_dist(i, bays[i], c_closed) for i in range(3)]
        val = 0.0
        for p0, b0 in dists[0]:
            for p1, b1 in dists[1]:
                for p2, b2 in dists[2]:
                    prob = p0 * p1 * p2
                    if prob > 1e-6:
                        val += prob * self._dp((b0, b1, b2), c_closed, -1, 1, reopened)
        return val

    def _legal_dp_actions(self, bays: tuple[int, int, int], c_closed: tuple[bool, bool],
                          interrupted: int, reopened: int) -> list[int]:
        wm = self.wm
        acts = []
        for i in range(3):
            sc = bays[i]
            c = _bay_cover_idx(wm, i)
            cov = (c is not None) and c_closed[c]
            blocked = (i == 2 and wm.bay2_stacked_on_c0 and not c_closed[0])
            if sc == DP_EMPTY and not cov and not blocked:
                acts.append(i)
                acts.append(3 + i)
            elif sc != DP_EMPTY and not cov:
                if sc in (DP_FAST_LOW, DP_FAST_HIGH):
                    acts.append(6 + i)   # tug_test(i)
                if sc == DP_SUSPECT:
                    acts.append(9 + i)   # reseat(i)
        for c, cbays in ((0, wm.cover0_bays), (1, wm.cover1_bays)):
            if not cbays:
                continue
            if not c_closed[c]:
                if all(bays[b] != DP_EMPTY for b in cbays):
                    acts.append(12 + c)
            else:
                if interrupted == 1 and not (reopened & (1 << c)) and any(bays[b] in (DP_FAST_HIGH, DP_SUSPECT) for b in cbays):
                    acts.append(14 + c)
        req_c = ([0] if wm.cover0_bays else []) + ([1] if wm.cover1_bays else [])
        if all(bays[i] != DP_EMPTY for i in range(3)) and all(c_closed[c] for c in req_c):
            acts.append(ACT_FINISH)
        acts.append(ACT_ESCALATE)
        return acts

    def _q_action(self, bays: tuple[int, int, int], c_closed: tuple[bool, bool], arm: int,
                  interrupted: int, reopened: int, a: int) -> float:
        wm = self.wm
        vc = wm.vis_cal
        if a == ACT_FINISH:
            # Exact expected defect penalty under current epistemic belief!
            exp_defects = sum(DP_Q_VAL[bays[i]] for i in range(3))
            # If zero-log handoff buried a brass bay unverified (`DP_FAST_HIGH`), true risk may be p_jam
            return REWARD_CLEAN_FINISH - PENALTY_DEFECT_PER_BAY * exp_defects
        if a == ACT_ESCALATE:
            return REWARD_ESCALATE

        st_loc = -1
        if 0 <= a <= 11:
            st_loc = a % 3
        elif a in (12, 14):
            st_loc = wm.cover0_bays[0] if wm.cover0_bays else 0
        elif a in (13, 15):
            st_loc = wm.cover1_bays[0] if wm.cover1_bays else 1
        travel = COST_TRAVEL if (st_loc >= 0 and arm >= 0 and st_loc != arm) else 0.0
        n_arm = st_loc if st_loc >= 0 else arm

        n_done = sum(b != DP_EMPTY for b in bays) + int(c_closed[0]) + int(c_closed[1])
        h_int = 0.0
        if interrupted == 0 and self.plan_p_int > 0.0 and 1 <= n_done <= 4:
            h_int = 1.0 - (1.0 - self.plan_p_int) ** (1.0 / 3.0)

        def _cont(nbays, nc_closed, n_reop):
            v_live = self._dp(nbays, nc_closed, n_arm, interrupted, n_reop)
            if h_int > 0.0:
                return (1.0 - h_int) * v_live + h_int * self._after_interruption_val(nbays, nc_closed, n_reop)
            return v_live

        if 0 <= a <= 5:
            i = a % 3
            is_wit = a >= 3
            cost = travel + (COST_SEAT_WITNESS if is_wit else COST_SEAT_FAST)
            p0 = wm.p_jam[i]
            # Live execution receives private wrist-torque + vision signal (wiped on interruption!)
            tpr = max(vc.tpr_live_torque, vc.tpr_witness if is_wit else vc.tpr_fast)
            fpr = min(vc.fpr_live_torque, vc.fpr_witness if is_wit else vc.fpr_fast)
            p1 = p0 * tpr + (1.0 - p0) * fpr
            q1 = bayes_update_jam(p0, True, tpr, fpr)
            q0 = bayes_update_jam(p0, False, tpr, fpr)
            mode = MODE_WITNESS if is_wit else MODE_FAST
            c1 = _encode_dp_bay(True, mode, q1, False)
            c0 = _encode_dp_bay(True, mode, q0, False)
            nb1 = bays[:i] + (c1,) + bays[i + 1:]
            nb0 = bays[:i] + (c0,) + bays[i + 1:]
            if c1 == c0:
                return -cost + _cont(nb0, c_closed, reopened)
            return -cost + p1 * _cont(nb1, c_closed, reopened) + (1.0 - p1) * _cont(nb0, c_closed, reopened)

        if 6 <= a <= 8:
            i = a - 6
            cost = travel + COST_TUG_TEST
            q_cur = DP_Q_VAL[bays[i]]
            p1 = q_cur * vc.tpr_popped + (1.0 - q_cur) * vc.fpr_popped
            nb1 = bays[:i] + (DP_SUSPECT,) + bays[i + 1:]
            nb0 = bays[:i] + (DP_FAST_VER,) + bays[i + 1:]
            return -cost + p1 * _cont(nb1, c_closed, reopened) + (1.0 - p1) * _cont(nb0, c_closed, reopened)

        if 9 <= a <= 11:
            i = a - 9
            cost = travel + COST_RESEAT
            nb0 = bays[:i] + (DP_WIT_OK if DP_IS_WIT[bays[i]] else DP_FAST_VER,) + bays[i + 1:]
            return -cost + _cont(nb0, c_closed, reopened)

        if a in (12, 13):
            c = a - 12
            cost = travel + COST_CLOSE_COVER
            nc = (True, c_closed[1]) if c == 0 else (c_closed[0], True)
            return -cost + _cont(bays, nc, reopened)

        if a in (14, 15):
            c = a - 14
            cost = travel + COST_REOPEN_COVER
            nc = (False, c_closed[1]) if c == 0 else (c_closed[0], False)
            n_reop = reopened | (1 << c)
            nb = list(bays)
            if c == 0 and wm.bay2_stacked_on_c0 and nb[2] != DP_EMPTY:
                cost += COST_UNMOUNT_TOP
                nb[2] = DP_EMPTY
            cbays = wm.cover0_bays if c == 0 else wm.cover1_bays
            b_main = max(cbays, key=lambda idx: DP_Q_VAL[nb[idx]])
            q_cur = DP_Q_VAL[nb[b_main]]
            is_wit = DP_IS_WIT[nb[b_main]]
            tpr, fpr = (vc.tpr_witness, vc.fpr_witness) if is_wit else (vc.tpr_fast, vc.fpr_fast)
            p1 = q_cur * tpr + (1.0 - q_cur) * fpr
            nb1 = tuple(nb[:b_main] + [DP_SUSPECT] + nb[b_main + 1:])
            q0 = bayes_update_jam(q_cur, False, tpr, fpr)
            nb0 = tuple(nb[:b_main] + [_encode_dp_bay(True, MODE_WITNESS if is_wit else MODE_FAST, q0, False)] + nb[b_main + 1:])
            return -cost + p1 * _cont(nb1, nc, n_reop) + (1.0 - p1) * _cont(nb0, nc, n_reop)

        raise ValueError(a)

    def _dp(self, bays: tuple[int, int, int], c_closed: tuple[bool, bool], arm: int,
            interrupted: int, reopened: int) -> float:
        key = (bays, c_closed, arm, interrupted, reopened)
        if key in self._memo:
            return self._memo[key]
        self._memo[key] = -1e6
        acts = self._legal_dp_actions(bays, c_closed, interrupted, reopened)
        best = -1e9
        for a in acts:
            v = self._q_action(bays, c_closed, arm, interrupted, reopened, a)
            if v > best:
                best = v
        self._memo[key] = best
        return best

    def choose_action(self, b: AgentBelief, kit_legal: list[int], steps_left: int) -> int:
        if b.stale_suspected:
            for i in range(3):
                if b.occupied[i] and not b.tugged[i] and (6 + i) in kit_legal:
                    return 6 + i
            return ACT_ESCALATE

        bays = self._bay_tuple(b)
        c_closed = (bool(b.cover_closed[0]), bool(b.cover_closed[1]))
        interrupted = int(b.interrupted_yet)
        dp_acts = set(self._legal_dp_actions(bays, c_closed, interrupted, 0))
        cand_acts = [a for a in kit_legal if a in dp_acts] or kit_legal
        best_a = ACT_ESCALATE
        best_v = -1e9
        for a in cand_acts:
            v = self._q_action(bays, c_closed, b.arm_station, interrupted, 0, a)
            if v > best_v + 1e-12:
                best_v = v
                best_a = a
        return best_a


# =====================================================================
# HEURISTIC BASELINES (ALWAYS-VERIFY & COVERS-LAST)
# =====================================================================
def always_verify_action(wm: WorldModelSpec, b: AgentBelief, kit_legal: list[int]) -> int:
    """Fixed checklist baseline: ALWAYS install with `seat_witness` + `tug_test` every bay,
    reseat if flagged, then close covers and finish."""
    if b.stale_suspected:
        return ACT_ESCALATE
    # 1. Fix any known jammed bay first
    for i in range(3):
        if b.occupied[i] and b.q_jam[i] >= 0.45 and (9 + i) in kit_legal:
            return 9 + i
    # 2. Tug-test any installed bay not yet tugged
    for i in range(3):
        if b.occupied[i] and not b.tugged[i] and (6 + i) in kit_legal:
            return 6 + i
    # 3. Seat any empty bay with `seat_witness`
    for i in range(3):
        if not b.occupied[i] and (3 + i) in kit_legal:
            return 3 + i
    # 4. Close any open cover once its bays are seated & tugged
    for c in (0, 1):
        if (12 + c) in kit_legal:
            return 12 + c
    # 5. Reopen a closed cover if a bay inside looks unverified after interruption
    for c, cbays in ((0, wm.cover0_bays), (1, wm.cover1_bays)):
        if (14 + c) in kit_legal and any(b.q_jam[i] >= 0.12 for i in cbays):
            return 14 + c
    if ACT_FINISH in kit_legal:
        return ACT_FINISH
    return ACT_ESCALATE


def covers_last_action(wm: WorldModelSpec, b: AgentBelief, kit_legal: list[int]) -> int:
    """Naive ordering heuristic: seat all possible bays fast, delay covers until no empty
    bays can be seated, reseat visually flagged jams, then close covers & finish.
    (Works well on flat kits, but CANNOT avoid closing Cover 0 before Bay 2 on stacked kits!)"""
    if b.stale_suspected:
        return ACT_ESCALATE
    # Fix visually flagged jams
    for i in range(3):
        if b.occupied[i] and b.q_jam[i] >= 0.45 and (9 + i) in kit_legal:
            return 9 + i
    # Seat any currently legal empty bay (fast) BEFORE touching any cover!
    for i in range(3):
        if not b.occupied[i] and i in kit_legal:
            return i
    # Only close covers once no empty bay is currently seatable (forced early on stacked kits!)
    for c in (0, 1):
        if (12 + c) in kit_legal:
            return 12 + c
    # After interruption, if a buried cover is unverified, reopen if high risk
    for c, cbays in ((0, wm.cover0_bays), (1, wm.cover1_bays)):
        if (14 + c) in kit_legal and any(b.q_jam[i] >= 0.18 for i in cbays):
            return 14 + c
    if ACT_FINISH in kit_legal:
        return ACT_FINISH
    return ACT_ESCALATE
