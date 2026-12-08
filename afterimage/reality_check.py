"""One-glance reality check (Stage 4, development only).

After a blind dream the agent holds beliefs about FACTS wall-ahead facts at several headings
(offsets in turn steps from the dream-end heading). It may spend a small budget of real looks:
it turns to a chosen heading (free) and receives one real frame (the budgeted resource). Policies see only
ledger beliefs. The simulator oracle sees truth and is a ceiling only.
"""

import copy
import math

import numpy as np

from . import contamination as c
from .environment import World

FACTS = (-6, -2, 2, 6)   # headings, 30 to 90 degrees apart so one frame covers one fact


def _turn(agent, k):
    for _ in range(abs(k)):
        agent.imagine(c.turn_action(k))


def beliefs(agent, probe, base_rate, weights, offsets=FACTS, at=0):
    """Ledger beliefs for each fact, read after turning open-loop from heading ``at`` to each offset."""
    out = {}
    for o in offsets:
        probe_agent = copy.deepcopy(agent)
        _turn(probe_agent, o - at)
        out[o] = probe_agent.ledger.believe(f"wall@{o}", probe(probe_agent.features()), base_rate,
                                            weight_partial=weights["partial"], weight_dreamed=weights["dreamed"])
    return out


def truth_at(world, offset):
    w = copy.deepcopy(world)
    for _ in range(abs(offset)):
        w.advance(c.turn_action(offset))
    return c.wall_ahead(w)


def look(agent, world, current, target, step):
    """Turn (free) and take one real frame at heading ``target``. Returns the new heading."""
    w = copy.deepcopy(world)
    for _ in range(abs(target)):
        w.advance(c.turn_action(target))
    _turn(agent, target - current)
    agent.see(c.Observation(w.observe(), step))
    return target


def entropy(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


def raw_readouts(agent, probe, offsets=FACTS, at=0):
    """Unshrunk model readout probabilities for each candidate heading (agent-side only, no truth)."""
    out = {}
    for o in offsets:
        probe_agent = copy.deepcopy(agent)
        _turn(probe_agent, o - at)
        out[o] = float(probe(probe_agent.features()))
    return out


def choose(policy, bel, remaining, rng, truth=None, raw_probs=None):
    if policy == "random":
        return int(rng.choice(remaining))
    if policy == "fixed":
        return remaining[0]
    if policy == "uncertainty":
        return max(remaining, key=lambda o: (entropy(bel[o].probability), -abs(o)))
    if policy == "raw_uncertainty":
        probs = raw_probs if raw_probs is not None else {o: bel[o].probability for o in remaining}
        return max(remaining, key=lambda o: (entropy(probs[o]), -abs(o)))
    if policy == "oracle":  # ceiling only: reads simulator truth
        return max(remaining, key=lambda o: (bel[o].probability - truth[o]) ** 2)
    raise ValueError(policy)


def prepare(model, seed, rng_seed, *, blind, shape, donor_seed=None):
    """Observe, then dream blind. Returns the agent, the scoring world at the dream-end pose, and its truth."""
    rng = np.random.default_rng(rng_seed)
    obs_actions, dream_actions = c.action_plan(rng, blind)
    ev = c.Evaluator(seed, shape)
    agent = c.Agent(model)
    step = 0
    agent.see(c.Observation(ev.world.observe(), step))
    for a in obs_actions:
        step += 1
        ev.world.advance(a)
        agent.ledger.act(a)
        agent.state, _ = agent.predictor.predict(agent.state, a)
        agent.see(c.Observation(ev.world.observe(), step))
    if donor_seed is not None:
        dv = c.Evaluator(donor_seed, shape)
        da = c.Agent(model)
        da.see(c.Observation(dv.world.observe(), 0))
        for a in dream_actions:
            da.imagine(a)
        agent.state = da.state
        for a in dream_actions:
            agent.ledger.act(a)
            agent.ledger.imagine()
    else:
        for a in dream_actions:
            agent.imagine(a)
    for a in dream_actions:
        ev.world.advance(a)
    return agent, ev.world, step


def run_policy(agent0, world, step0, policy, budget, probe, base_rate, weights, rng):
    agent = copy.deepcopy(agent0)
    truth = {o: truth_at(world, o) for o in FACTS}
    pre = beliefs(agent, probe, base_rate, weights)
    cur, step, looked = 0, step0, []
    for _ in range(budget):
        remaining = [o for o in FACTS if o not in looked]
        bel = beliefs(agent, probe, base_rate, weights, at=cur)
        raw_p = raw_readouts(agent, probe, offsets=remaining, at=cur) if policy == "raw_uncertainty" else None
        pick = choose(policy, bel, remaining, rng, truth, raw_probs=raw_p)
        cur = look(agent, world, cur, pick, step := step + 1)
        looked.append(pick)
    post = beliefs(agent, probe, base_rate, weights, at=cur)
    real_after = sum(1 for r in agent.ledger.records if r.source.value == "observation") - \
        sum(1 for r in agent0.ledger.records if r.source.value == "observation")
    return pre, post, truth, looked, real_after


def score(pre, post, truth, looked):
    sq = lambda b, o: (b[o].probability - truth[o]) ** 2
    cls = lambda b, o: int(b[o].probability > 0.5)
    pre_b = sum(sq(pre, o) for o in FACTS)
    post_b = sum(sq(post, o) for o in FACTS)
    unlooked = [o for o in FACTS if o not in looked]
    collateral = sum(cls(pre, o) == truth[o] and cls(post, o) != truth[o] for o in unlooked)
    fixed = sum(cls(pre, o) != truth[o] and cls(post, o) == truth[o] for o in FACTS)
    wrong_pre = sum(cls(pre, o) != truth[o] for o in FACTS)
    return {"brier_gain": pre_b - post_b, "facts_corrected": fixed, "collateral_flips": collateral,
            "wrong_before": wrong_pre, "looked": list(looked)}


def evaluate(model, *, n_probe=150, n_worlds=100, blind=12, shape=(32, 48), dev_base=1_100_000,
             budgets=(1, 2), dream="own", policies=("random", "fixed", "uncertainty", "raw_uncertainty", "oracle")):
    probe_seeds = range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + n_probe)
    probe, base_rate = c.build_probe(model, probe_seeds, blind, shape)
    weights = c.fit_ledger_weights(model, probe, base_rate, blind, shape)
    rows = []
    seeds = list(range(dev_base, dev_base + n_worlds))
    for i, s in enumerate(seeds):
        donor = seeds[(i + 1) % len(seeds)] if dream == "swap" else None
        agent, world, step0 = prepare(model, s, s, blind=blind, shape=shape, donor_seed=donor)
        for budget in budgets:
            for policy in policies:
                rng = np.random.default_rng(s * 31 + budget)
                pre, post, truth, looked, n_real = run_policy(agent, world, step0, policy, budget, probe,
                                                               base_rate, weights, rng)
                sc = score(pre, post, truth, looked)
                rows.append({"seed": s, "budget": budget, "policy": policy, "dream": dream,
                             **sc, "selective_repair_per_look": (sc["facts_corrected"] - sc["collateral_flips"]) / budget,
                             "real_observations_used": n_real})
    return rows, weights
