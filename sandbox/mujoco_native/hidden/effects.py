"""Compositional language of hidden physical effects + nameless random smooth forces (Task 1).

Every hidden effect term is a structured sentence:
    (where, when, what, params)
  - where : 'joint' | 'body' | 'pair' | 'region'
  - when  : 'always' | 'pos' | 'speed' | 'time' | 'contact'
  - what  : 'pull' | 'resist' | 'push' | 'twist' | 'field'
  - params: target indices (idx, idx2, axis), side (+1/-1), threshold, strength, width, phase/extra

Worlds combine 0 to 3 terms (1/3 of worlds have 0 terms). Canonical mechanisms from
prototype_mechanisms.py (tether, sticky joint, speed governor, wind zone) are just four
sentences in this grammar.

A second nameless source (`RandomSmoothField`) generates smooth functions of (pos, vel, time)
from random Fourier features so downstream models cannot memorize only grammar sentences.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import mujoco as mj
import numpy as np

WHERE_TYPES = ("joint", "body", "pair", "region")
WHEN_TYPES = ("always", "pos", "speed", "time", "contact")
WHAT_TYPES = ("pull", "resist", "push", "twist", "field")

WHERE_TO_ID = {k: i for i, k in enumerate(WHERE_TYPES)}
WHEN_TO_ID = {k: i for i, k in enumerate(WHEN_TYPES)}
WHAT_TO_ID = {k: i for i, k in enumerate(WHAT_TYPES)}

# Max terms & random Fourier features supported in the compiled C callback struct
MAX_TERMS = 4
MAX_RFF = 8
MAX_RFF_DOFS = 16


@dataclass(frozen=True)
class EffectTerm:
    """One compositional hidden-force sentence (where, when, what, params)."""

    where: str            # 'joint' | 'body' | 'pair' | 'region'
    when: str             # 'always' | 'pos' | 'speed' | 'time' | 'contact'
    what: str             # 'pull' | 'resist' | 'push' | 'twist' | 'field'
    idx: int              # joint id (for 'joint') or body id (for 'body'/'pair'/'region')
    idx2: int = 0         # second body id (for 'pair')
    axis: int = 0         # 0, 1, 2 for body/region force or twist axis
    side: float = 1.0     # +1.0 or -1.0 direction/half-space sign
    threshold: float = 0.0
    strength: float = 1.0
    width: float = 0.2    # characteristic length/speed scale (>0)
    extra: float = 0.0    # phase for 'field' or secondary bound for 'region'
    qa: int = -1          # resolved qpos address (joint only)
    da: int = -1          # resolved dof address (joint only)

    def resolved(self, m: mj.MjModel) -> "EffectTerm":
        """Resolve joint qpos/dof addresses against a concrete MjModel."""
        if self.where == "joint":
            qa = int(m.jnt_qposadr[self.idx])
            da = int(m.jnt_dofadr[self.idx])
            return EffectTerm(
                where=self.where, when=self.when, what=self.what,
                idx=int(self.idx), idx2=int(self.idx2), axis=int(self.axis),
                side=float(self.side), threshold=float(self.threshold),
                strength=float(self.strength), width=max(1e-4, float(self.width)),
                extra=float(self.extra), qa=qa, da=da,
            )
        return EffectTerm(
            where=self.where, when=self.when, what=self.what,
            idx=int(self.idx), idx2=int(self.idx2), axis=int(self.axis),
            side=float(self.side), threshold=float(self.threshold),
            strength=float(self.strength), width=max(1e-4, float(self.width)),
            extra=float(self.extra), qa=-1, da=-1,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "where": self.where, "when": self.when, "what": self.what,
            "idx": self.idx, "idx2": self.idx2, "axis": self.axis,
            "side": self.side, "threshold": self.threshold,
            "strength": self.strength, "width": self.width, "extra": self.extra,
            "qa": self.qa, "da": self.da,
        }


# ── Four canonical sentences matching prototype_mechanisms.py ──────────────────────────────────
def tether_term(jnt_idx: int, side: float, threshold: float, strength: float, width: float) -> EffectTerm:
    return EffectTerm("joint", "pos", "pull", idx=jnt_idx, side=side, threshold=threshold, strength=strength, width=width)


def sticky_joint_term(jnt_idx: int, side: float, threshold: float, strength: float, v_scale: float) -> EffectTerm:
    return EffectTerm("joint", "pos", "resist", idx=jnt_idx, side=side, threshold=threshold, strength=strength, width=v_scale)


def speed_governor_term(jnt_idx: int, threshold: float, strength: float) -> EffectTerm:
    return EffectTerm("joint", "speed", "resist", idx=jnt_idx, side=1.0, threshold=threshold, strength=strength, width=max(1e-4, threshold))


def wind_zone_term(body_idx: int, axis: int, side: float, threshold: float, strength: float) -> EffectTerm:
    return EffectTerm("region", "pos", "push", idx=body_idx, axis=axis, side=side, threshold=threshold, strength=strength, width=1.0)


@dataclass(frozen=True)
class RandomSmoothField:
    """Nameless smooth generalized force f(q, v, t) drawn from random Fourier basis functions.

    For each targeted DOF d in `dofs` (up to MAX_RFF_DOFS):
      f_d = sum_{k=0..K-1} amp[d, k] * sin(wq[d, k]*q_d + wv[d, k]*v_d + wt[d, k]*t + phase[d, k])
    """

    dofs: tuple[int, ...]     # DOF addresses in qvel / qfrc_passive
    qaddrs: tuple[int, ...]   # corresponding qpos addresses (or -1 if none)
    amp: np.ndarray           # (n_dofs, K) float64
    wq: np.ndarray            # (n_dofs, K) float64
    wv: np.ndarray            # (n_dofs, K) float64
    wt: np.ndarray            # (n_dofs, K) float64
    phase: np.ndarray         # (n_dofs, K) float64

    @staticmethod
    def sample(m: mj.MjModel, rng: np.random.Generator, strength: float = 1.5, n_features: int = 6) -> "RandomSmoothField":
        dofs, qaddrs = [], []
        for j in range(m.njnt):
            if int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)):
                dofs.append(int(m.jnt_dofadr[j]))
                qaddrs.append(int(m.jnt_qposadr[j]))
                if len(dofs) >= MAX_RFF_DOFS:
                    break
        nd = len(dofs)
        k = min(int(n_features), MAX_RFF)
        if nd == 0:
            z = np.zeros((0, k), dtype=np.float64)
            return RandomSmoothField((), (), z, z, z, z, z)
        amp = rng.normal(0.0, strength / math.sqrt(max(1, k)), size=(nd, k))
        wq = rng.uniform(-3.0, 3.0, size=(nd, k))
        wv = rng.uniform(-1.5, 1.5, size=(nd, k))
        wt = rng.uniform(-4.0, 4.0, size=(nd, k))
        phase = rng.uniform(-math.pi, math.pi, size=(nd, k))
        return RandomSmoothField(tuple(dofs), tuple(qaddrs), amp, wq, wv, wt, phase)

    def apply(self, m: mj.MjModel, d: mj.MjData) -> bool:
        if not self.dofs:
            return False
        t = float(d.time)
        k = self.amp.shape[1]
        for i, (da, qa) in enumerate(zip(self.dofs, self.qaddrs)):
            q = float(d.qpos[qa]) if qa >= 0 else 0.0
            v = float(d.qvel[da])
            acc = 0.0
            for f in range(k):
                acc += float(self.amp[i, f]) * math.sin(
                    float(self.wq[i, f]) * q + float(self.wv[i, f]) * v + float(self.wt[i, f]) * t + float(self.phase[i, f])
                )
            d.qfrc_passive[da] += acc
        return True


def _body_in_contact(m: mj.MjModel, d: mj.MjData, body_id: int) -> bool:
    for ci in range(int(d.ncon)):
        c = d.contact[ci]
        if c.dist <= 0.0:
            if m.geom_bodyid[c.geom1] == body_id or m.geom_bodyid[c.geom2] == body_id:
                return True
    return False


def _body_world_linvel(m: mj.MjModel, d: mj.MjData, body_id: int) -> np.ndarray:
    """Compute linear velocity at body COM xipos in world frame (matches C implementation exactly)."""
    # d.cvel[body_id] is 6D spatial velocity at subtree_com[rootid]; translate to xipos:
    # v_xipos = cvel[3:6] + cross(cvel[0:3], xipos - subtree_com[rootid])
    w = d.cvel[body_id, :3]
    v = d.cvel[body_id, 3:6]
    root = int(m.body_rootid[body_id])
    r = d.xipos[body_id] - d.subtree_com[root]
    return v + np.cross(w, r)


def apply_term_py(term: EffectTerm, m: mj.MjModel, d: mj.MjData) -> bool:
    """Evaluate one compositional EffectTerm in pure Python/NumPy (exact reference for C callback!)."""
    where = term.where
    when = term.when
    what = term.what
    side = term.side
    thresh = term.threshold
    F = term.strength
    w = term.width

    if where == "joint":
        qa = term.qa if term.qa >= 0 else int(m.jnt_qposadr[term.idx])
        da = term.da if term.da >= 0 else int(m.jnt_dofadr[term.idx])
        q = float(d.qpos[qa])
        v = float(d.qvel[da])
        # Evaluate activation condition
        active = False
        excess_pos = side * (q - thresh)
        excess_spd = abs(v) - thresh
        if when == "always":
            active = True
        elif when == "pos":
            active = excess_pos > 0.0
        elif when == "speed":
            active = excess_spd > 0.0
        elif when == "time":
            active = float(d.time) > thresh
        elif when == "contact":
            b_id = int(m.jnt_bodyid[term.idx])
            active = _body_in_contact(m, d, b_id)
        if not active:
            return False

        # Compute generalized force on DOF da
        if what == "pull":
            disp = (q - thresh) if when == "pos" else (q - thresh)
            tau = -F * disp / w
        elif what == "resist":
            if when == "speed":
                sgn = 1.0 if v >= 0.0 else -1.0
                tau = -F * (v - sgn * thresh) / w
            else:
                tau = -F * v / w
        elif what == "push":
            tau = -side * F
        elif what == "twist":
            tau = side * F
        elif what == "field":
            tau = F * math.sin(q / w + term.extra)
        else:
            raise ValueError(f"Unknown what={what}")
        d.qfrc_passive[da] += tau
        return True

    if where in ("body", "region"):
        b = term.idx
        ax = term.axis
        pos_b = d.xipos[b]
        vel_b = _body_world_linvel(m, d, b)
        val_p = float(pos_b[ax])
        val_v = float(vel_b[ax])
        spd = float(np.linalg.norm(vel_b))
        active = False
        if when == "always":
            active = True
        elif when == "pos":
            active = (side * (val_p - thresh)) > 0.0
        elif when == "speed":
            active = spd > thresh
        elif when == "time":
            active = float(d.time) > thresh
        elif when == "contact":
            active = _body_in_contact(m, d, b)
        if not active:
            return False

        force = np.zeros(3, dtype=np.float64)
        torque = np.zeros(3, dtype=np.float64)
        if what == "pull":
            force[ax] = -F * (val_p - thresh) / w
        elif what == "resist":
            if when == "speed":
                if spd > 1e-12:
                    force = -F * ((spd - thresh) / w) * (vel_b / spd)
            else:
                force = -F * vel_b / w
        elif what == "push":
            force[ax] = -side * F
        elif what == "twist":
            torque[ax] = side * F
        elif what == "field":
            force[ax] = F * math.sin(val_p / w + term.extra)
        else:
            raise ValueError(f"Unknown what={what}")
        mj.mj_applyFT(m, d, force, torque, pos_b, b, d.qfrc_passive)
        return True

    if where == "pair":
        ba, bb = term.idx, term.idx2
        pa, pb = d.xipos[ba], d.xipos[bb]
        diff = pa - pb
        dist = float(np.linalg.norm(diff))
        if dist < 1e-9:
            return False
        uhat = diff / dist
        va = _body_world_linvel(m, d, ba)
        vb = _body_world_linvel(m, d, bb)
        vrel = float(np.dot(va - vb, uhat))
        active = False
        if when == "always":
            active = True
        elif when == "pos":
            active = (side * (dist - thresh)) > 0.0
        elif when == "speed":
            active = abs(vrel) > thresh
        elif when == "time":
            active = float(d.time) > thresh
        elif when == "contact":
            active = _body_in_contact(m, d, ba) or _body_in_contact(m, d, bb)
        if not active:
            return False

        mag = 0.0
        if what == "pull":
            mag = -F * (dist - thresh) / w
        elif what == "resist":
            if when == "speed":
                sgn = 1.0 if vrel >= 0.0 else -1.0
                mag = -F * (vrel - sgn * thresh) / w
            else:
                mag = -F * vrel / w
        elif what == "push":
            mag = side * F
        elif what == "twist":
            torque = np.zeros(3, dtype=np.float64)
            torque[term.axis] = side * F
            mj.mj_applyFT(m, d, np.zeros(3), torque, pa, ba, d.qfrc_passive)
            mj.mj_applyFT(m, d, np.zeros(3), -torque, pb, bb, d.qfrc_passive)
            return True
        elif what == "field":
            mag = F * math.sin(dist / w + term.extra)
        else:
            raise ValueError(f"Unknown what={what}")

        fvec = mag * uhat
        mj.mj_applyFT(m, d, fvec, np.zeros(3), pa, ba, d.qfrc_passive)
        mj.mj_applyFT(m, d, -fvec, np.zeros(3), pb, bb, d.qfrc_passive)
        return True

    raise ValueError(f"Unknown where={where}")


class EffectSet:
    """Composable hidden effect bundle (0..3 grammar terms + optional random smooth field)."""

    def __init__(
        self,
        terms: tuple[EffectTerm, ...] | list[EffectTerm] = (),
        smooth_field: RandomSmoothField | None = None,
        sealed: Any = None,
    ):
        self.terms = tuple(terms)
        self.smooth_field = smooth_field
        self.sealed = sealed
        self.hit_count = 0

    @property
    def is_empty(self) -> bool:
        return len(self.terms) == 0 and self.smooth_field is None and self.sealed is None

    def resolved(self, m: mj.MjModel) -> "EffectSet":
        return EffectSet(
            terms=tuple(t.resolved(m) for t in self.terms),
            smooth_field=self.smooth_field,
            sealed=self.sealed,
        )

    def reset_state(self) -> None:
        self.hit_count = 0
        if self.sealed is not None and hasattr(self.sealed, "reset"):
            self.sealed.reset()

    def __call__(self, m: mj.MjModel, d: mj.MjData) -> None:
        hit = False
        for term in self.terms:
            if apply_term_py(term, m, d):
                hit = True
        if self.smooth_field is not None:
            if self.smooth_field.apply(m, d):
                hit = True
        if self.sealed is not None:
            if self.sealed(m, d):
                hit = True
        if hit:
            self.hit_count += 1


def sample_effect_set(
    m: mj.MjModel,
    rng: np.random.Generator,
    *,
    q_ref: np.ndarray | None = None,
    v_ref: np.ndarray | None = None,
    x_ref: np.ndarray | None = None,
    f_scale: float | None = None,
    n_terms: int | None = None,
    allow_smooth: bool = False,
) -> EffectSet:
    """Sample a compositional hidden EffectSet with FREE thresholds (some inside, some outside first clip).

    By default, 1/3 of worlds have 0 hidden terms, and 2/3 have 1..3 terms (or smooth field if allowed).
    Thresholds are drawn freely across [min - 0.3*span, max + 0.35*span] rather than locked outside
    the first recording so no threshold-placement shortcut leaks to downstream models.
    """
    if n_terms is None:
        if rng.random() < (1.0 / 3.0):
            return EffectSet()
        n_terms = int(rng.choice([1, 1, 2, 3]))

    if n_terms == 0:
        return EffectSet()

    if allow_smooth and rng.random() < 0.2:
        st = float(rng.uniform(0.6, 2.5)) * (1.0 if f_scale is None else max(0.3, 0.25 * f_scale))
        return EffectSet(smooth_field=RandomSmoothField.sample(m, rng, strength=st))

    hinge_slide = [
        j for j in range(m.njnt)
        if int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
    ]
    moving_b = [b for b in range(1, m.nbody) if m.body_mass[b] > 1e-6]
    total_mass = float(sum(m.body_mass[b] for b in moving_b)) if moving_b else 1.0
    base_F = float(f_scale) if f_scale is not None else max(2.0, 0.55 * 9.81 * total_mass)
    dt = max(float(m.opt.timestep), 0.002)

    def _cap_strength(raw_F: float, eff_mass: float, width: float, what: str, when: str) -> float:
        """Keep sampled mechanisms strong while respecting explicit-integrator stability on light links."""
        m_eff = max(float(eff_mass), 0.02)
        f_lim = max(1.5, 45.0 * m_eff)
        if what == "pull":
            k_max = 0.12 * m_eff / (dt * dt)
            f_lim = min(f_lim, k_max * max(width, 1e-3))
        elif what == "resist":
            c_max = 0.20 * m_eff / dt
            f_lim = min(f_lim, c_max * max(width, 1e-3))
        elif what == "twist":
            f_lim = min(f_lim, max(0.8, 18.0 * m_eff))
        return float(min(raw_F, f_lim))

    terms: list[EffectTerm] = []
    for _ in range(n_terms):
        # Choose where based on what exists in this machine
        where_pool = []
        if hinge_slide:
            where_pool.extend(["joint", "joint"])
        if moving_b:
            where_pool.extend(["body", "region"])
        if len(moving_b) >= 2:
            where_pool.append("pair")
        where = str(rng.choice(where_pool))
        when = str(rng.choice(["pos", "pos", "speed", "time", "always", "contact"]))
        what = str(rng.choice(["pull", "resist", "push", "twist", "field"]))
        side = float(rng.choice([-1.0, 1.0]))
        raw_strength = float(base_F * rng.uniform(0.45, 1.65))

        if where == "joint":
            j = int(rng.choice(hinge_slide))
            qa = int(m.jnt_qposadr[j])
            da = int(m.jnt_dofadr[j])
            jb = int(m.jnt_bodyid[j])
            eff_m = (
                float(m.body_mass[jb])
                if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_SLIDE)
                else max(float(np.mean(m.body_inertia[jb])), 0.04 * float(m.body_mass[jb]))
            )
            if q_ref is not None:
                q_col = q_ref[:, qa]
                v_col = np.abs(v_ref[:, da]) if v_ref is not None else np.array([1.0])
                q_lo, q_hi = float(q_col.min()), float(q_col.max())
                q_span = max(0.08, q_hi - q_lo)
                v_max = max(0.25, float(v_col.max()))
            else:
                q_lo, q_hi, q_span, v_max = -0.5, 0.5, 1.0, 1.5

            if when == "pos":
                # Free threshold: can land INSIDE [q_lo, q_hi] OR outside it!
                thresh = float(rng.uniform(q_lo - 0.15 * q_span, q_hi + 0.35 * q_span))
            elif when == "speed":
                thresh = float(rng.uniform(0.35 * v_max, 1.35 * v_max))
            elif when == "time":
                thresh = float(rng.uniform(0.15, 1.25))
            else:
                thresh = float(0.5 * (q_lo + q_hi))
            width = max(0.04, 0.35 * (v_max if (what == "resist" or when == "speed") else q_span))
            strength = _cap_strength(raw_strength, eff_m, width, what, when)
            extra = float(rng.uniform(-math.pi, math.pi))
            terms.append(EffectTerm("joint", when, what, idx=j, side=side, threshold=thresh, strength=strength, width=width, extra=extra).resolved(m))

        elif where in ("body", "region"):
            b = int(rng.choice(moving_b))
            ax = int(rng.choice([0, 1, 2]))
            eff_m = float(m.body_mass[b])
            if x_ref is not None:
                x_col = x_ref[:, b, ax]
                x_lo, x_hi = float(x_col.min()), float(x_col.max())
                x_span = max(0.08, x_hi - x_lo)
            else:
                x_lo, x_hi, x_span = -0.4, 0.4, 0.8
            if when == "pos":
                thresh = float(rng.uniform(x_lo - 0.15 * x_span, x_hi + 0.35 * x_span))
            elif when == "speed":
                thresh = float(rng.uniform(0.25, 1.6))
            elif when == "time":
                thresh = float(rng.uniform(0.15, 1.25))
            else:
                thresh = float(0.5 * (x_lo + x_hi))
            width = max(0.05, 0.4 * x_span if what != "resist" else 0.5)
            strength = _cap_strength(raw_strength, eff_m, width, what, when)
            extra = float(rng.uniform(-math.pi, math.pi))
            terms.append(EffectTerm(where, when, what, idx=b, axis=ax, side=side, threshold=thresh, strength=strength, width=width, extra=extra).resolved(m))

        else:  # pair
            ba, bb = rng.choice(moving_b, size=2, replace=False)
            ba, bb = int(ba), int(bb)
            eff_m = min(float(m.body_mass[ba]), float(m.body_mass[bb]))
            if x_ref is not None:
                d_col = np.linalg.norm(x_ref[:, ba] - x_ref[:, bb], axis=-1)
                d_lo, d_hi = float(d_col.min()), float(d_col.max())
                d_span = max(0.06, d_hi - d_lo)
            else:
                d_lo, d_hi, d_span = 0.2, 0.8, 0.6
            if when == "pos":
                lo_t = max(0.01, d_lo - 0.15 * d_span)
                hi_t = max(lo_t + 0.04, d_hi + 0.30 * d_span)
                thresh = float(rng.uniform(lo_t, hi_t))
            elif when == "speed":
                thresh = float(rng.uniform(0.2, 1.4))
            elif when == "time":
                thresh = float(rng.uniform(0.15, 1.25))
            else:
                thresh = float(0.5 * (d_lo + d_hi))
            width = max(0.05, 0.4 * d_span)
            strength = _cap_strength(raw_strength, eff_m, width, what, when)
            extra = float(rng.uniform(-math.pi, math.pi))
            terms.append(EffectTerm("pair", when, what, idx=ba, idx2=bb, axis=int(rng.choice([0, 1, 2])),
                                    side=side, threshold=thresh, strength=strength, width=width, extra=extra).resolved(m))

    return EffectSet(terms=tuple(terms))
