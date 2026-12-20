"""No-fit controls for the intervention benchmark. Units are mm and seconds."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_cascade import digest
from .build_intervention import ROOT, verify
from .intervention import (AIMS, CLOCK, COMBOS, CUE_X, D, END, ERRORS, GATE_DX,
                           K, NOVEL, PULSES, SPEED, scores)
from .score_intervention import choose, gather, pairs, subsets


def linear(xy):
    """Small-angle direct calculation with nominal head-on contact times."""
    x, y = xy.T
    s1, s2, s3 = (x-CUE_X-D*np.arange(1, 4))/SPEED
    t = CLOCK[COMBOS[:, 1], None, None]
    s = -np.expm1(-K*t)/K
    dv = PULSES/(1-K*s)
    aims = AIMS[COMBOS[:, 0], None, None]+ERRORS[:, None]
    relay1 = y[0] + (s2-s1)*SPEED*(y[0]-aims)/D
    relay2 = y[1] + np.maximum(0, s2-s)*dv
    transfer = SPEED*(relay2-relay1)/D
    hit_y = y[1] + dv*(s3-s) + transfer*(s3-s2)
    return y[2]+GATE_DX*(y[2]-hit_y)/D


def ordered(xy):
    """Analytic three-impact model. Assumes cue -> 1 -> 2 -> target.

    Each impact has a closed form. No search for alternative contacts,
    recollisions, or additional edges. This is a physics-based control.
    """
    def impact(delta, rel):
        speed2 = (rel*rel).sum(-1)
        closing = (delta*rel).sum(-1)
        disc = closing**2-speed2*((delta*delta).sum(-1)-D*D)
        dt = np.where((disc > 0) & (closing > 0),
                      (closing-np.sqrt(disc.clip(min=0)))/speed2.clip(min=1e-10), np.nan)
        n = (delta-rel*dt[..., None])/D
        return dt, n*(n*rel).sum(-1, keepdims=True)

    aims = AIMS[COMBOS[:, 0], None, None]+ERRORS[:, None]
    cue = np.stack([np.full_like(aims, CUE_X), aims], -1)
    first, v1 = impact(xy[0]-cue, np.array([SPEED, 0.]))
    clock = CLOCK[COMBOS[:, 1], None, None]
    s = -np.expm1(-K*clock)/K
    dv = np.zeros((*s.shape[:2], len(PULSES), 2))
    dv[..., 1] = PULSES/(1-K*s)
    delta = xy[1]-xy[0]
    dt, transfer = impact(delta, v1)
    early = first+dt <= s
    # If the incoming relay hasn't arrived, account for the new relative velocity.
    late_dt, late_transfer = impact(delta-v1*(s-first)[..., None], v1-dv)
    second = np.where(early, first+dt, s+late_dt)
    change = np.where(early[..., None], transfer, late_transfer)
    start = np.maximum(second, s)
    v2 = change+dv
    p2 = xy[1]+(start-s)[..., None]*dv+(start-second)[..., None]*change
    last_dt, v3 = impact(xy[2]-p2, v2)
    travel = GATE_DX/v3[..., 0].clip(min=1e-8)
    return np.where(start+last_dt+travel <= -np.expm1(-K*END)/K,
                    xy[2, 1]+travel*v3[..., 1], np.nan)


def describe(u, hits, combos, forecasts):
    best = u.max(-1)
    near = (u >= best[..., None]-.05).sum(-1)
    pairs_by_key = {}
    for key in ("launch", "clock", "goal"):
        a, b = pairs(u, combos, key)
        good = (a.max(-1) >= .5) & (b.max(-1) >= .5)
        overlap = ((a >= a.max(-1, keepdims=True)-.05)
                   & (b >= b.max(-1, keepdims=True)-.05)).any(-1)
        pairs_by_key[key] = dict(pairs=good.size, both_feasible=int(good.sum()),
                                 incompatible=int((good & ~overlap).sum()),
                                 blind_ceiling=float(((a+b)/2).max(-1).mean()),
                                 swapped=float((gather(a, choose(b))+gather(b, choose(a))).mean()/2))
    controls = {}
    for k, forecast in forecasts.items():
        ids = choose(forecast)
        controls[k] = dict(precision=float(gather(u, ids).mean()),
                           hit_rate=float(gather(hits, ids).mean()))
    return dict(decisions=u.size//len(PULSES), precision_ceiling=float(best.mean()),
                random=float(u.mean()), zero_pulse=float(u[..., len(PULSES)//2].mean()),
                hit_ceiling=float(hits.max(-1).mean()), no_hits=int((hits.max(-1) == 0).sum()),
                median_near_best=float(np.median(near[best >= .5])),
                unique_near_best=int(((near == 1) & (best >= .5)).sum()),
                feasible=int((best >= .5).sum()), controls=controls, pairs=pairs_by_key)


def other_objectives(xy, final, crossing):
    """Two auxiliary utilities on the exact same counterfactual branches."""
    shift = final[..., 3, :]-xy[:, None, None, None, 2, :]
    protected = np.linalg.norm(shift, axis=-1) < 1.
    guard = (protected*np.exp(-.5*(PULSES/360)**2)).mean(-2)
    parked = np.exp(-.5*(final[..., 2, 1]/12)**2)
    park = (parked*np.isfinite(crossing)).mean(-2)
    return {"protect": guard, "park": park}


def audit(root):
    manifest = json.loads((root/"manifest.json").read_text())
    for key, sha in manifest["source"].items():
        if digest(Path(__file__).with_name(key+".py")) != sha:
            raise ValueError("Simulator source changed")
    if manifest["train"]:
        with np.load(verify(root/"train", "public")) as p:
            np.testing.assert_array_equal(p["launch"], AIMS[COMBOS[~NOVEL, 0]])
            np.testing.assert_array_equal(p["clock"], CLOCK[COMBOS[~NOVEL, 1]])
            train_x = p["xy"][:, 0, 0]
    folder = root/"dev"
    with np.load(verify(folder, "public")) as p, np.load(verify(folder, "truth")) as t:
        xy, goals = p["xy"], p["goals"]
        if manifest["train"] and len(np.intersect1d(xy[:, 0, 0], train_x)):
            raise ValueError("Reused layout")
        u, h = scores(t["crossing"], goals)
        np.testing.assert_array_equal(u, t["utility"])
        np.testing.assert_array_equal(h, t["hits"])
        before, after = t["before"], t["after"]
        if not (before[..., 0] == 0).all():
            raise ValueError("Pulse before cue contact")
        struck = (before == 3).any(-1)
        gate_before_pulse = (before == 5).any(-1)
        if gate_before_pulse.any():
            raise ValueError("Target already hit")
        # Pair indices in lexicographic order. Edge 3 is 1->2 and edge 5 is 2->3.
        complete = np.where(struck[..., None], after[..., 0] == 5,
                            (after[..., 0] == 3) & (after[..., 1] == 5))
        # Two additional objective probes on identical physical branches.
        extra = other_objectives(xy, t["final"], t["crossing"])
        approx = {name:scores(np.stack([fn(row) for row in xy]), goals)[0]
                  for name, fn in (("linear", linear), ("ordered", ordered))}
        result = {}
        for label, mask in subsets(p).items():
            z = u[:, mask]
            r = describe(z, h[:, mask], COMBOS[mask], {k:v[:, mask] for k, v in approx.items()})
            r["already_hit_by_ms"] = {str(round(t*1000)):float(struck[:, mask][:, COMBOS[mask, 1] == j].mean())
                                      for j, t in enumerate(CLOCK)}
            r["pulse_after_second_contact"] = float(struck[:, mask].mean())
            r["on_chain_precision_ceiling"] = float(
                scores(np.where(complete[:, mask], t["crossing"][:, mask], np.nan), goals)[0].max(-1).mean())
            r["objective_probes"] = {}
            for key, table in extra.items():
                score_table = table[:, mask]
                repeated = np.broadcast_to(score_table[:, :, None], z.shape)
                r["objective_probes"][key] = dict(ceiling=float(score_table.max(-1).mean()),
                    random=float(score_table.mean()), zero=float(score_table[..., len(PULSES)//2].mean()),
                    use_precision_pick=float(gather(repeated, choose(z)).mean()),
                    precision_with_this_pick=float(gather(z, choose(repeated)).mean()))
            result[label] = r
    (root/"audit.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
