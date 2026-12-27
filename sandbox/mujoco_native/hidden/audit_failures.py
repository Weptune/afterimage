"""Why did the hard Gate C worlds fail? Evidence, vocabulary, ranking or planning.

Rebuilds the 24 worlds of Gate C's picked panel from their seeds, checks them against the saved rows, then asks,
for each world and each of three simple second recordings:

  evidence    how large is the hidden effect in the recordings, beside the 1.5 mm noise?
  vocabulary  how well does the true explanation fit, given the slightly wrong starting model?
  proposal    was anything like the truth among the explanations tried? What if 30 times more are tried?
  ranking     with the truth put in the list, does it survive, and where does it rank?
  planning    with only the truth believed, how often does the planner find a working action, over 5 seeds?

    python -m hidden.audit_failures OUT.json [--only 15,69]
"""
from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import mujoco.rollout as mj_rollout
import numpy as np
import torch

from blind_panel import path as gym_xml_path
from hidden.active_test import (build_belief_after_clips, choose_action_hardest, choose_action_new_ground,
                                choose_action_random, make_test_ticks, plan_and_verify_from_belief)
from hidden.dev_panel import _pick_public_goal
from hidden.effects import EffectSet, sample_effect_set
from hidden.eval_gate_b import CKPT_PATH, _sim_py_track, load_sbi_checkpoint
from hidden.fast_sim import build_control_array
from hidden.machine_gen import FAMILIES, generate_machine
from hidden.refine import _eval_effect_sets_on_clips
from hidden.sbi_features import get_machine_parts, sample_clip_commands

STD = ("inverted_pendulum", "inverted_double_pendulum", "reacher", "swimmer", "half_cheetah", "hopper")
SAVED = Path(__file__).resolve().parents[3] / "docs/evidence/afterimage-hidden-mechanisms/gate_c_eval.json"
SIGMA = 0.0015
NT = 2


def sample_world(wseed, use_std, idx, has_fx, cache):
    """The same draws in the same order as `_sample_world` in eval_gate_c.py."""
    rng = np.random.default_rng(wseed)
    if use_std:
        name = STD[idx % len(STD)]
        base = cache.setdefault(name, mj.MjModel.from_xml_path(str(gym_xml_path(name))))
        label = f"{name}#{idx}"
    else:
        fam = FAMILIES[idx % len(FAMILIES)]
        base, _ = generate_machine(wseed, family=fam)
        label = f"proc_{fam}#{idx}"
    _, bodies = get_machine_parts(base)
    b = np.asarray(bodies, dtype=np.int32)
    mt, mf = copy(base), copy(base)
    ms = np.exp(rng.normal(0.0, 0.20, size=len(bodies)))
    gs = float(np.exp(rng.normal(0.0, 0.12)))
    fs = float(np.exp(rng.normal(0.0, 0.20)))
    mt.body_mass[b] *= ms
    mt.body_inertia[b] *= ms[:, None]
    mt.opt.gravity[2] *= gs
    mt.geom_friction[:, 0] *= fs
    mj.mj_setConst(mt, mj.MjData(mt))
    fm = np.exp(rng.normal(0.0, 0.003, size=len(bodies)))
    mf.body_mass[b] = mt.body_mass[b] * fm
    mf.body_inertia[b] = mt.body_inertia[b] * fm[:, None]
    mf.opt.gravity[2] = mt.opt.gravity[2] * float(np.exp(rng.normal(0.0, 0.002)))
    mf.geom_friction[:, 0] = mt.geom_friction[:, 0] * float(np.exp(rng.normal(0.0, 0.006)))
    mj.mj_setConst(mf, mj.MjData(mf))
    ticks1, u1 = sample_clip_commands(mt, rng, amp=0.25, duration_s=0.75)
    ticks2 = make_test_ticks(mt, duration_s=0.85)
    d = mj.MjData(mt)
    mj.mj_resetData(mt, d)
    q, v, x = [], [], []
    for c in build_control_array(ticks1, u1):
        d.ctrl[:] = c
        mj.mj_step(mt, d)
        q.append(d.qpos.copy()); v.append(d.qvel.copy()); x.append(d.xipos.copy())
    fx = EffectSet()
    if has_fx:
        n = int(rng.choice([1, 1, 2]))
        fx = sample_effect_set(mt, rng, q_ref=np.stack(q), v_ref=np.stack(v), x_ref=np.stack(x), n_terms=n, allow_smooth=True)
    task = _pick_public_goal(base, seed=wseed + 7777, goal_steps=int(ticks2[-1]))
    y1, ok = _sim_py_track(mt, fx, ticks1, u1, bodies)
    if not ok:
        return None
    clean, _ = _sim_py_track(mt, EffectSet(), ticks1, u1, bodies)
    return dict(label=label, base=base, mt=mt, mf=mf, bodies=bodies, fx=fx, task=task, ticks2=ticks2, rng=rng,
                clip1=(ticks1, u1, y1 + rng.normal(0.0, SIGMA, size=y1.shape)), diff1=float(np.sqrt(np.mean((y1 - clean) ** 2))))


class WithTruth:
    """The saved network, with extra explanations added to what it proposes."""
    def __init__(self, net, extra=(), times=1):
        self.net, self.extra, self.times = net, list(extra), times

    def sample_posterior(self, *a, **k):
        k["n_samples"] = k.get("n_samples", 48) * self.times
        out = self.net.sample_posterior(*a, **k)
        out["effect_sets"] = list(self.extra) + list(out["effect_sets"])
        return out


def shape(fx):
    if fx.is_empty:
        return ("nothing",)
    if fx.smooth_field is not None:
        return ("smooth",)
    return tuple(sorted((t.where, t.when, t.what, int(t.idx)) for t in fx.terms))


def solved_with(w, belief):
    p = plan_and_verify_from_belief(w["mf"], belief, w["mt"], w["fx"], w["task"], seed=3181, budget=49)
    return bool(p["solved"]), p["winner"] is not None


def audit(w, net, seed, pool, more):
    row = {"terms": [t.to_dict() for t in w["fx"].terms], "smooth": w["fx"].smooth_field is not None, "clip1_effect": round(w["diff1"], 5)}
    alone = [{"weight": 1.0, "fx": w["fx"]}]
    row["planning"] = []
    for s in (3181, 1, 2, 3, 4):
        p = plan_and_verify_from_belief(w["mf"], alone, w["mt"], w["fx"], w["task"], seed=s, budget=49)
        row["planning"].append([bool(p["solved"]), p["winner"] is not None])
    kw = dict(n_samples=48, max_surviving=10, device="cpu", rollout_pool=pool, nthread=NT)
    ref = build_belief_after_clips(net, w["mf"], [w["clip1"]], SIGMA, seed=seed, **kw)["ref"]
    choose = {"random": lambda r: choose_action_random(w["mf"], w["ticks2"], r),
              "hardest": lambda r: choose_action_hardest(w["mf"], w["ticks2"], r),
              "new_ground": lambda r: choose_action_new_ground(w["mf"], w["ticks2"], ref, r, n_pop=24, n_rounds=3, rollout_pool=pool, nthread=NT)}
    ids = np.asarray(w["bodies"], dtype=np.int32)
    row["arms"] = {}
    for k, (name, f) in enumerate(choose.items()):
        t0 = perf_counter()
        u = f(np.random.default_rng(seed + 1000 * (k + 1)))["u"]
        y, ok = _sim_py_track(w["mt"], w["fx"], w["ticks2"], u, w["bodies"])
        c, ok2 = _sim_py_track(w["mt"], EffectSet(), w["ticks2"], u, w["bodies"])
        if not (ok and ok2):
            row["arms"][name] = {"unstable": True}
            continue
        clips = [w["clip1"], (w["ticks2"], u, y + np.random.default_rng(seed + 77 + k).normal(0.0, SIGMA, size=y.shape))]
        rms, _ = _eval_effect_sets_on_clips(w["mf"], [w["fx"], EffectSet()], clips, ids, nthread=NT, rollout_pool=pool)
        a = {"effect": round(float(np.sqrt(np.mean((y - c) ** 2))), 5), "truth_rms": round(float(rms[0]), 5), "nothing_rms": round(float(rms[1]), 5)}
        beliefs = {"as_is": net, "truth_added": WithTruth(net, [w["fx"]])}
        if more:
            beliefs["thirty_times"] = WithTruth(net, times=30)
        for kind, model in beliefs.items():
            s = build_belief_after_clips(model, w["mf"], clips, SIGMA, seed=seed + 50, **kw)["surviving"]
            good, found = solved_with(w, s)
            same = [i for i, h in enumerate(s) if shape(h["fx"]) == shape(w["fx"])]
            a[kind] = {"solved": good, "planned": found, "top": [list(map(str, x)) if isinstance(x, tuple) else x for x in shape(s[0]["fx"])],
                       "top_rms": round(float(s[0]["rms"]), 5), "top_weight": round(float(s[0]["weight"]), 3), "kept": len(s),
                       "truth_rank": same[0] + 1 if same else None, "truth_weight": round(sum(float(s[i]["weight"]) for i in same), 3)}
        a["s"] = round(perf_counter() - t0, 1)
        row["arms"][name] = a
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--only", default="")
    ap.add_argument("--no-more", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    net, _ = load_sbi_checkpoint(CKPT_PATH, device="cpu")
    saved = [r for r in json.loads(SAVED.read_text())["conseq_rows"] if r["has_fx"]]
    only = {int(x) for x in a.only.split(",") if x}
    rows, cache = [], {}
    with mj_rollout.Rollout(nthread=NT) as pool:
        for r in saved:
            idx = int(r["world"].split("#")[1])
            if only and idx not in only:
                continue
            seed = 290000 + idx - 1
            w = sample_world(seed, (idx - 1) % 2 == 0, idx, True, cache)
            assert w and w["label"] == r["world"], (w and w["label"], r["world"])
            row = {"world": w["label"], "n_terms": len(w["fx"].terms), "saved_clip1": r["clip1_fx_diff_m"],
                   "saved": {k: [v["solved"], v["revealed_diff_m"]] for k, v in r["arms"].items()}}
            row.update(audit(w, net, seed, pool, not a.no_more))
            rows.append(row)
            Path(a.out).write_text(json.dumps(rows, indent=1))
            print(row["world"], "clip1", row["clip1_effect"], "saved", row["saved_clip1"], "plan", sum(x[0] for x in row["planning"]), flush=True)
            for k, v in row["arms"].items():
                print("   ", k, "saved", row["saved"][k], {q: (z if not isinstance(z, dict) else (z["solved"], z["top_rms"], z["truth_rank"], z["truth_weight"])) for q, z in v.items()}, flush=True)


if __name__ == "__main__":
    main()
