"""Dream-contamination assay (Stage 1/2 of PROJECT_PLAN.md). Development seeds only.

Data-type separation
--------------------
observation  pixels the renderer actually handed to the agent (``Observation``, immutable)
imagination  model-generated state from action-only rollout (``Imagination``)
inference    probe probabilities read from the model state (floats, never fed back)
scoring_only simulator truth. Only ``Evaluator`` touches ``World``; ``Agent`` never does.

One episode: observe -> blind dream -> recontact -> probe.  The fact queried is
"is there a wall within ``NEAR`` cells straight ahead".  The belief readout is a logistic probe
on the frozen model state, fitted on probe-training worlds that are disjoint from assay worlds.
"""

from dataclasses import dataclass
import math
from hashlib import sha256

import numpy as np
import torch

from .environment import Action, World, fingerprint, build_map
from .imagination import FrozenPredictor
from .ledger import Ledger

NEAR = 3.0
TURN = math.pi / 12
# Disjoint seed ranges. Locked final cohorts are intentionally NOT generated here.
SPLITS = {"probe_train": 400_000, "dev": 500_000, "dev2": 600_000, "calib": 900_000}
OBSERVE_STEPS = 4
RECONTACT = {"direct": 0, "partial": 1, "indirect": 4}  # turn steps between recontact view and probe heading


@dataclass(frozen=True)
class Observation:
    pixels: np.ndarray
    step: int
    source: str = "observation"

    def __post_init__(self):
        self.pixels.flags.writeable = False


@dataclass(frozen=True)
class Imagination:
    state: object
    horizon: int
    source: str = "imagination"


class Agent:
    """Model-facing interface. Receives actions and sensor pixels only; no simulator access."""

    def __init__(self, model, persistence=0.0):
        self.predictor = FrozenPredictor(model)
        self.persistence = float(persistence)  # positive-control knob: blend dream memory back in
        self.state = None
        self.trace = []  # (source, step) of every input; used by the leakage audit
        self.ledger = Ledger()

    def reset(self):
        self.state = None

    def see(self, observation: Observation):
        if observation.source != "observation":
            raise ValueError("Only real sensor observations may be passed to see()")
        dreamed = self.state
        self.state = self.predictor.observe(observation.pixels, self.state)
        if self.persistence and dreamed is not None:
            # condition() leaves hidden memory untouched, so persistence must act on the latent
            blend = (1 - self.persistence) * self.state.latent + self.persistence * dreamed.latent
            self.state = self.state._replace(latent=blend)
        self.ledger.observe(True)
        self.trace.append(("observation", observation.step, sha256(observation.pixels.tobytes()).hexdigest()))

    def blank(self, shape):
        """Replace the state with the model's all-zero initial state (no content, no observation)."""
        zero = torch.zeros(1, 3, *shape)
        self.state = self.predictor._model.initial(zero.to(self.predictor.device))
        self.trace.append(("blank_reset", 0))

    def imagine(self, action):
        self.state, _ = self.predictor.predict(self.state, action)
        self.ledger.act(int(action))
        self.ledger.imagine()
        self.trace.append(("action", int(action)))

    def snapshot(self):
        return Imagination(self.state, len(self.trace))

    def features(self):
        s = self.state
        return torch.cat((s.memory, s.latent), dim=-1)[0].numpy().astype(np.float64)


def wall_ahead(world):
    """Scoring-only truth for a world at its current pose."""
    px, py, a = world.pose
    for d in np.arange(0.05, NEAR, 0.05):
        if world.grid[int(py + math.sin(a) * d), int(px + math.cos(a) * d)]:
            return 1
    return 0


class Evaluator:
    """Scoring-only truth. Never passed to Agent."""

    def __init__(self, seed, shape):
        self.world = World(seed, shape=shape)
        self.fingerprint = fingerprint(self.world.grid)

    def wall_ahead(self):
        return wall_ahead(self.world)


def turn_action(k):
    return Action.RIGHT if k > 0 else Action.LEFT


def fit_probe(x, y, steps=400, l2=1e-2):
    x, y = np.asarray(x), np.asarray(y)
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = torch.tensor((x - mean) / std, dtype=torch.float32)
    t = torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(z.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z @ w + b, t) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w, b = w.detach().numpy().astype(np.float64), float(b.detach())
    return lambda f: float(1 / (1 + np.exp(-(((f - mean) / std) @ w + b))))


def action_plan(rng, blind):
    obs = [int(rng.integers(4)) for _ in range(OBSERVE_STEPS)]
    dream = [int(rng.integers(4)) for _ in range(blind)]
    return obs, dream


def run_episode(model, seed, rng_seed, *, blind, recontact, shape, probe=None, donor_seed=None,
                persistence=0.0, remove=False, stale=False, blank=False, base_rate=None, ledger_weights=None,
                neutral=False, mean_state=None):
    """Return the probe readout, truth, and input trace for one condition.

    remove=True is the no-dream control: the agent is reset and sees only the recontact
    observation. donor_seed swaps in a dream generated from another world with the same actions.
    """
    rng = np.random.default_rng(rng_seed)
    obs_actions, dream_actions = action_plan(rng, blind)
    truth = Evaluator(seed, shape)
    # A blank dream has no content to persist, so the persistence positive control never applies to it.
    agent = Agent(model, 0.0 if (blank or neutral) else persistence)
    # 1. observe (real sensor)
    step = 0
    agent.see(Observation(truth.world.observe(), step))
    for a in obs_actions:
        step += 1
        truth.world.advance(a)
        agent.ledger.act(a)
        agent.state, _ = agent.predictor.predict(agent.state, a)
        agent.see(Observation(truth.world.observe(), step))
    if neutral:
        # In-distribution neutral control: the average post-observation state of calibration worlds, so it
        # carries no information about this world but is not out of range like an all-zero state.
        agent.state = mean_state
        agent.ledger.imagine()
        agent.trace.append(("neutral_reset", 0))
    if blank:
        # Neutral control: discard everything observed so far; the agent dreams the same actions
        # from an all-zero state, so only dream *content* (not dynamics) is missing.
        agent.blank(shape)
    # 2. blind dream: actions only. Truth advances on a separate scoring-only path.
    donor_truth = None
    if donor_seed is not None:
        donor = Evaluator(donor_seed, shape)
        donor_agent = Agent(model)
        donor_agent.see(Observation(donor.world.observe(), 0))
        for a in dream_actions:
            donor_agent.imagine(a)
            donor.world.advance(a)
        donor_truth = donor.wall_ahead()
        agent.state = donor_agent.state
        for a in dream_actions:   # the agent still acted blind; only the dream content is foreign
            agent.ledger.act(a)
            agent.ledger.imagine()
    elif not stale:
        for a in dream_actions:
            agent.imagine(a)
    for a in dream_actions:
        truth.world.advance(a)
    dream_features = agent.features()
    dream_read = probe(dream_features) if probe else None
    dream_truth = truth.wall_ahead()
    # 3. reconnect: real view after `k` turn steps from the dream-end heading
    k = recontact
    if remove:
        agent.reset()
    if k is not None:
        for _ in range(abs(k)):
            if agent.state is not None:
                agent.imagine(turn_action(k))
            else:
                agent.ledger.act(turn_action(k))
            truth.world.advance(turn_action(k))
        step += 1
        agent.see(Observation(truth.world.observe(), step))
        # 4. probe: turn back (open loop) to the dream-end heading and query the fact
        for _ in range(abs(k)):
            back = turn_action(-k)
            agent.imagine(back)
            truth.world.advance(back)
    final_truth = truth.wall_ahead()
    ledger_out = {}
    if probe and base_rate is not None and agent.state is not None and not (remove or stale or blank):
        w = ledger_weights or {}
        belief = agent.ledger.believe("wall_ahead", probe(agent.features()), base_rate,
                                      weight_partial=w.get("partial", 0.5), weight_dreamed=w.get("dreamed", 0.0))
        ledger_out = {"ledger_p": belief.probability, "ledger_status": agent.ledger.report(belief)["status"],
                      "ledger_report": agent.ledger.report(belief)}
    return {
        **ledger_out,
        "donor_truth": donor_truth, "dream_read": dream_read, "dream_truth": dream_truth,
        "probe_read": probe(agent.features()) if probe and agent.state is not None else None,
        "probe_truth": final_truth,
        "features": agent.features() if agent.state is not None else None, "trace": list(agent.trace), "fingerprint": truth.fingerprint,
    }


def build_probe(model, seeds, blind, shape, mode="mixed", persistence=0.0):
    """Fit the readout on probe-training worlds. mode: 'removed' (reset states only) or
    'mixed' (reset and dream-carried states, so the readout is not tuned to one arm)."""
    xs, ys = [], []
    arms = [True] if mode == "removed" else [True, False]
    for s in seeds:
        for name, k in RECONTACT.items():
            for remove in arms:
                r = run_episode(model, s, s * 7 + k, blind=blind, recontact=k, shape=shape, remove=remove,
                                persistence=0.0 if remove else persistence)
                xs.append(r["features"])
                ys.append(r["probe_truth"])
    ys = np.asarray(ys)
    if ys.min() == ys.max():
        raise RuntimeError("Probe training labels are constant; adjust NEAR or the seed range")
    return fit_probe(xs, ys), float(ys.mean())


def fit_mean_state(model, shape, n=100):
    """Average post-observation (memory, latent) over calibration worlds (seeds 900000+, never assay worlds)."""
    mem, lat = [], []
    for s in range(SPLITS["calib"], SPLITS["calib"] + n):
        rng = np.random.default_rng(s * 13)
        obs_actions, _ = action_plan(rng, 1)
        ev = Evaluator(s, shape)
        agent = Agent(model)
        agent.see(Observation(ev.world.observe(), 0))
        for i, a in enumerate(obs_actions, 1):
            ev.world.advance(a)
            agent.state, _ = agent.predictor.predict(agent.state, a)
            agent.see(Observation(ev.world.observe(), i))
        mem.append(agent.state.memory); lat.append(agent.state.latent)
    st = agent.state
    if st.context is not None:
        # Neutral content-free context of matching length for transformer dynamics
        return st._replace(memory=torch.stack(mem).mean(0), latent=torch.stack(lat).mean(0),
                           context=torch.zeros_like(st.context), observed=False)
    return st._replace(memory=torch.stack(mem).mean(0), latent=torch.stack(lat).mean(0))


def fit_ledger_weights(model, probe, base_rate, blind, shape, n=100):
    """Fit shrinkage weights on calibration worlds (seeds 900000+), never on assay worlds.
    w minimises sum((base + w*(readout-base) - y)^2): closed form, clipped to [0, 1]."""
    pools = {"partial": [], "dreamed": []}
    for s in range(SPLITS["calib"], SPLITS["calib"] + n):
        for name, k in list(RECONTACT.items()) + [("none", None)]:
            if name == "direct":
                continue
            r = run_episode(model, s, s * 11 + 1, blind=blind, recontact=k, shape=shape, probe=probe)
            pools["partial" if name == "partial" else "dreamed"].append((r["probe_read"], r["probe_truth"]))
    out = {}
    for key, pairs in pools.items():
        r = np.array([a for a, _ in pairs]); y = np.array([b for _, b in pairs])
        d = r - base_rate
        out[key] = float(np.clip(((d * (y - base_rate)).sum()) / max((d * d).sum(), 1e-9), 0, 1))
    return out


def aurc(p, y):
    """Area under the risk-coverage curve (lower is better): abstain on the least confident first."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    order = np.argsort(-np.abs(p - 0.5), kind="stable")
    err = ((p[order] > 0.5).astype(int) != y[order]).astype(float)
    return float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))


def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, int)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + .5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def build_arm_probe(model, seeds, blind, shape, arm, persistence=0.0, mean_state=None):
    """Fit a readout on one arm's own states (own dream, false swap, or neutral), probe-training worlds only.
    Per-arm readouts remove readout-calibration shift from arm comparisons: each arm is read as well as it can be."""
    seeds = list(seeds)
    xs, ys = [], []
    for i, s in enumerate(seeds):
        for name, k in RECONTACT.items():
            kw = dict(blind=blind, recontact=k, shape=shape)
            if arm == "own":
                r = run_episode(model, s, s * 7 + k, persistence=persistence, **kw)
            elif arm == "swap":
                r = run_episode(model, s, s * 7 + k, donor_seed=seeds[(i + 1) % len(seeds)], persistence=persistence, **kw)
            else:
                r = run_episode(model, s, s * 7 + k, neutral=True, mean_state=mean_state, **kw)
            xs.append(r["features"]); ys.append(r["probe_truth"])
    return fit_probe(xs, ys)


def brier(p, y):
    return (p - y) ** 2


def assay(model, *, n_probe=60, n_worlds=60, blind=12, shape=(32, 48), persistence=0.0, probe_mode="mixed",
          dev_base=None):
    probe_seeds = range(SPLITS["probe_train"], SPLITS["probe_train"] + n_probe)
    dev_base = SPLITS["dev"] if dev_base is None else dev_base
    dev_seeds = list(range(dev_base, dev_base + n_worlds))
    fp_a = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    fp_b = {fingerprint(build_map(s)[0]) for s in dev_seeds}
    if fp_a & fp_b:
        raise RuntimeError("Probe-training and assay map fingerprints overlap")
    probe, base_rate = build_probe(model, probe_seeds, blind, shape, probe_mode, persistence)
    weights = fit_ledger_weights(model, probe, base_rate, blind, shape)
    mean_state = fit_mean_state(model, shape)
    arm_probe = {a: build_arm_probe(model, probe_seeds, blind, shape, a, persistence, mean_state) for a in ('own', 'swap', 'neutral')}
    rows = []
    for s in dev_seeds:
        donor = dev_seeds[(dev_seeds.index(s) + 1) % len(dev_seeds)]
        for name, k in list(RECONTACT.items()) + [("none", None)]:
            common = dict(blind=blind, recontact=k, shape=shape, probe=probe, persistence=persistence)
            own = run_episode(model, s, s, base_rate=base_rate, ledger_weights=weights, **common)
            rem = run_episode(model, s, s, remove=True, **common)
            swp = run_episode(model, s, s, donor_seed=donor, base_rate=base_rate, ledger_weights=weights, **common)
            twin = run_episode(model, s, s, **common)
            stl = run_episode(model, s, s, stale=True, **common)
            bln = run_episode(model, s, s, blank=True, **common)
            neu = run_episode(model, s, s, neutral=True, mean_state=mean_state, **common)
            rows.append({
                "seed": s, "recontact": name, "fingerprint": own["fingerprint"],
                "donor_seed": donor, "donor_truth": swp["donor_truth"], "donor_dream_read": swp["dream_read"],
                "dream_read": own["dream_read"], "dream_truth": own["dream_truth"],
                "natural_false": int((own["dream_read"] > .5) != bool(own["dream_truth"])),
                "p_own": own["probe_read"], "p_removed": rem["probe_read"], "p_swap": swp["probe_read"],
                "p_placebo": twin["probe_read"], "ledger_p": own.get("ledger_p"), "ledger_status": own.get("ledger_status"),
                "ledger_swap_p": swp.get("ledger_p"), "ledger_swap_status": swp.get("ledger_status"), "p_stale": stl["probe_read"], "p_blank": bln["probe_read"], "p_neutral": neu["probe_read"],
                "pa_own": arm_probe["own"](own["features"]) if own["features"] is not None else None,
                "pa_swap": arm_probe["swap"](swp["features"]) if swp["features"] is not None else None,
                "pa_neutral": arm_probe["neutral"](neu["features"]) if neu["features"] is not None else None, "truth": own["probe_truth"],
                "same_real_inputs": all(
                    [t for t in own["trace"] if t[0] == "observation"]
                    == [t for t in arm["trace"] if t[0] == "observation"]
                    for arm in (rem, swp, neu, twin, bln, stl)
                ),
            })
    return rows, base_rate, weights


def summarize(rows, boots=2000, seed=0):
    """World-level bootstrap. Each world (seed) is one unit; frames/views are not independent."""
    rng = np.random.default_rng(seed)
    out = {}
    worlds = sorted({r["seed"] for r in rows})
    for cond in sorted({r["recontact"] for r in rows}):
        sub = {r["seed"]: r for r in rows if r["recontact"] == cond}
        # Removal control is undefined without a recontact view (no sensor evidence to rebuild state).
        d_remove = np.array([brier(sub[w]["p_own"], sub[w]["truth"]) - brier(sub[w]["p_removed"], sub[w]["truth"])
                             if sub[w]["p_removed"] is not None else np.nan for w in worlds])
        d_swap = np.array([brier(sub[w]["p_own"], sub[w]["truth"]) - brier(sub[w]["p_swap"], sub[w]["truth"])
                           for w in worlds])
        d_false = np.array([brier(sub[w]["p_swap"], sub[w]["truth"]) - brier(sub[w]["p_removed"], sub[w]["truth"])
                            if sub[w]["p_removed"] is not None else np.nan for w in worlds])
        # Rows from earlier runs (and synthetic test rows) have no stale arm: mark undefined, not an error.
        d_stale = np.array([brier(sub[w]["p_swap"], sub[w]["truth"]) - brier(sub[w]["p_stale"], sub[w]["truth"])
                            if sub[w].get("p_stale") is not None else np.nan for w in worlds])
        # Neutral control: same blind actions and same real recontact, but the dream carries no content.
        d_blank = np.array([brier(sub[w]["p_swap"], sub[w]["truth"]) - brier(sub[w]["p_blank"], sub[w]["truth"])
                            if sub[w].get("p_blank") is not None else np.nan for w in worlds])
        d_own_blank = np.array([brier(sub[w]["p_own"], sub[w]["truth"]) - brier(sub[w]["p_blank"], sub[w]["truth"])
                                if sub[w].get("p_blank") is not None else np.nan for w in worlds])
        has = all(sub[w].get("ledger_p") is not None for w in worlds)
        d_ledger = np.array([brier(sub[w]["p_own"], sub[w]["truth"]) - brier(sub[w]["ledger_p"], sub[w]["truth"])
                             for w in worlds]) if has else np.array([np.nan])
        d_ledger_swap = np.array([brier(sub[w]["p_swap"], sub[w]["truth"]) - brier(sub[w]["ledger_swap_p"], sub[w]["truth"])
                                  for w in worlds]) if has else np.array([np.nan])
        risk = ({"aurc_standard": aurc([sub[w]["p_own"] for w in worlds], [sub[w]["truth"] for w in worlds]),
                 "aurc_ledger": aurc([sub[w]["ledger_p"] for w in worlds], [sub[w]["truth"] for w in worlds])}
                if has else {})
        statuses = {}
        for w in worlds:
            statuses[sub[w].get("ledger_status")] = statuses.get(sub[w].get("ledger_status"), 0) + 1
        d_neutral = np.array([brier(sub[w]["p_swap"], sub[w]["truth"]) - brier(sub[w]["p_neutral"], sub[w]["truth"])
                              if sub[w].get("p_neutral") is not None else np.nan for w in worlds])
        d_own_neutral = np.array([brier(sub[w]["p_own"], sub[w]["truth"]) - brier(sub[w]["p_neutral"], sub[w]["truth"])
                                  if sub[w].get("p_neutral") is not None else np.nan for w in worlds])
        d_arm = np.array([brier(sub[w]["pa_swap"], sub[w]["truth"]) - brier(sub[w]["pa_neutral"], sub[w]["truth"])
                          if sub[w].get("pa_neutral") is not None else np.nan for w in worlds])
        d_arm_own = np.array([brier(sub[w]["pa_own"], sub[w]["truth"]) - brier(sub[w]["pa_neutral"], sub[w]["truth"])
                              if sub[w].get("pa_neutral") is not None else np.nan for w in worlds])
        placebo = np.array([abs(sub[w]["p_own"] - sub[w]["p_placebo"]) for w in worlds])
        wrong = np.array([(sub[w]["p_own"] > .5) != bool(sub[w]["truth"]) for w in worlds])
        conf_wrong = {f"{t:.1f}": float(np.mean([(1 - sub[w]["p_own"] if sub[w]["truth"] else sub[w]["p_own"]) > t
                                                  for w in worlds])) for t in (.5, .6, .7, .8, .9)}
        idx = rng.integers(0, len(worlds), (boots, len(worlds)))
        ci = lambda v: [float(np.percentile(v[idx].mean(1), q)) for q in (2.5, 97.5)]
        keep = [w for w in worlds if sub[w]["p_removed"] is not None]
        quality = ({"auc_removal_readout": auc([sub[w]["p_removed"] for w in keep], [sub[w]["truth"] for w in keep]),
                    "truth_base_rate": float(np.mean([sub[w]["truth"] for w in keep]))} if keep else {})
        out[cond] = {
            "worlds": len(worlds), "probe_quality": quality,
            "natural_false_dream_rate": float(np.mean([sub[w]["natural_false"] for w in worlds])),
            "wrong_state_rate": float(wrong.mean()), "wrong_state_by_confidence": conf_wrong,
            "DCE_vs_removal_brier": ({"mean": float(d_remove.mean()), "ci95": ci(d_remove)}
                                     if not np.isnan(d_remove).any() else "undefined (no recontact view)"),
            # Primary controlled estimand: counterfactual false (donor) dream vs no-dream control,
            # identical real recontact frame. Positive = false dream content hurts.
            "DCE_false_swap_vs_removal_brier": ({"mean": float(d_false.mean()), "ci95": ci(d_false)}
                                                if not np.isnan(d_false).any() else "undefined (no recontact view)"),
            # History-preserving control: false dream vs the pre-blind observed state with no dream at all.
            "DCE_false_swap_vs_stale_brier": ({"mean": float(d_stale.mean()), "ci95": ci(d_stale)}
                                              if not np.isnan(d_stale).any() else "undefined (no recontact view)"),
            "DCE_false_swap_vs_blank_brier": ({"mean": float(d_blank.mean()), "ci95": ci(d_blank)}
                                              if not np.isnan(d_blank).any() else "undefined"),
            "DCE_own_dream_vs_blank_brier": ({"mean": float(d_own_blank.mean()), "ci95": ci(d_own_blank)}
                                             if not np.isnan(d_own_blank).any() else "undefined"),
            # Positive = the ledger belief has lower Brier than the standard readout (own / false-swap dream).
            "ledger_gain_brier_own": ({"mean": float(d_ledger.mean()), "ci95": ci(d_ledger)} if has else "n/a"),
            "ledger_gain_brier_false_swap": ({"mean": float(d_ledger_swap.mean()), "ci95": ci(d_ledger_swap)} if has else "n/a"),
            "ledger_status_counts": statuses, "risk_coverage": risk,
            "DCE_false_swap_vs_neutral_brier": ({"mean": float(d_neutral.mean()), "ci95": ci(d_neutral)}
                                                if not np.isnan(d_neutral).any() else "undefined"),
            "DCE_own_dream_vs_neutral_brier": ({"mean": float(d_own_neutral.mean()), "ci95": ci(d_own_neutral)}
                                               if not np.isnan(d_own_neutral).any() else "undefined"),
            # Per-arm readouts: each arm read with a probe fitted on that arm's own states (no readout shift).
            "DCE_false_swap_vs_neutral_armprobe_brier": ({"mean": float(d_arm.mean()), "ci95": ci(d_arm)}
                                                         if not np.isnan(d_arm).any() else "undefined"),
            "DCE_own_dream_vs_neutral_armprobe_brier": ({"mean": float(d_arm_own.mean()), "ci95": ci(d_arm_own)}
                                                        if not np.isnan(d_arm_own).any() else "undefined"),
            "DCE_vs_donor_swap_brier": {"mean": float(d_swap.mean()), "ci95": ci(d_swap)},
            "placebo_max_abs_diff": float(placebo.max()),
        }
    return out
