"""Active-inspection learners on exact event tokens, trained from all-action simulator logs.

The history h holds the initial route, up to two visible cable exchanges, the flashing bay, the two
offered bays and the price. All-action logs: for each sampled hidden state the simulator returns
the photograph of every offered bay and the outcome of every repair (so the jammed identity is
observed). No oracle query label is used.

Agents
  predictive  O(h, b) predicts the photographed identity at bay b; J(h, b, k) predicts the jammed
              identity after seeing k at bay b (J(h, -, -) without a photograph). The agent plans:
              V(commit) = max_i J(h)_i, V(inspect b) = sum_k O(h, b)_k max_i J(h, b, k)_i - price.
  modelfree   Q(h, a) regresses the realized net reward of each action when the repair is made by the
              learned J (trained after J).
  nohistory   the predictive agent with the route and exchanges removed from h (train and test).

Folds hold out one opposite-bay pairing of the final route (8 of 24 routes).

    python -m scripts.fourdoor_active_learners --folds 0 1 2 --seeds 1 2 3 4 5 --out runs/fourdoor/active/v1
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from afterimage.fourdoor_active import (COMMIT, PAIRINGS, ROUTES, WHEELS, ActiveCase, arrangement, pairing, role,
                                        sample_case, values)

TRAIN_PRICES, TEST_PRICES = (1, 3, 8), (2, 5, 9)


def routes_for(fold, held):
    return tuple(r for r in ROUTES if (pairing(r) == PAIRINGS[fold]) == held)


def encode(cases, history=True):
    n = len(cases)
    x = np.zeros((n, 16 + 10 + 4 + 8 + 1), np.float32)
    for i, c in enumerate(cases):
        if history:
            for b, s in enumerate(c.route0):
                x[i, b * 4 + s] = 1
            for k, (u, v) in enumerate(c.swaps):
                x[i, 16 + 5 * k + u] = x[i, 16 + 5 * k + v] = 1
                x[i, 16 + 5 * k + 4] = 1
        x[i, 26 + c.fault] = 1
        x[i, 30 + c.offer[0]] = 1
        x[i, 34 + c.offer[1]] = 1
        x[i, 38] = c.cost_ticks / 10
    return torch.from_numpy(x)


def mlp(d_in, d_out, width=256):
    return nn.Sequential(nn.Linear(d_in, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, d_out))


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.O = mlp(39 + 4, 4)            # (h, bay) -> photographed identity
        self.J = mlp(39 + 4 + 4, 4)        # (h, bay or none, identity or none) -> jammed identity
        self.Q = mlp(39, 3)                # model-free: values of inspect 0, inspect 1, commit

    def obs(self, h, bay):
        return F.softmax(self.O(torch.cat([h, F.one_hot(bay, 4).float()], 1)), -1)

    def jam(self, h, bay=None, ident=None):
        z = torch.zeros(h.shape[0], 4)
        b = z if bay is None else F.one_hot(bay, 4).float()
        k = z if ident is None else F.one_hot(ident, 4).float()
        return F.softmax(self.J(torch.cat([h, b, k], 1)), -1)

    def plan(self, h, offer, price):
        v_commit = self.jam(h).max(1).values
        vs = []
        for o in range(2):
            b = offer[:, o]
            po = self.obs(h, b)
            v = sum(po[:, k] * self.jam(h, b, torch.full_like(b, k)).max(1).values for k in range(4))
            vs.append(v - price)
        return torch.stack(vs + [v_commit], 1)


BALANCED = None          # set by --offers balanced: the two seen pairings of the fold
OFFERS = "any"


def batch(rng, n, routes, prices):
    cases = []
    for _ in range(n):
        kind = "decisive" if rng.random() < 0.8 else "tie"
        cases.append(sample_case(rng, swaps=int(rng.integers(3)), kind=kind, routes=routes,
                                 cost_ticks=int(prices[rng.integers(len(prices))]), balanced=BALANCED))
    return cases


def train_agent(seed, fold, history, updates, rng_seed):
    global BALANCED
    if OFFERS == "balanced":
        BALANCED = tuple(p for i, p in enumerate(PAIRINGS) if i != fold)
    torch.manual_seed(seed)
    ag = Agent()
    opt = torch.optim.Adam(list(ag.O.parameters()) + list(ag.J.parameters()), lr=1e-3)
    rng = np.random.default_rng([rng_seed, fold, 41])
    routes = routes_for(fold, held=False)
    for step in range(updates):
        cases = batch(rng, 128, routes, TRAIN_PRICES)
        h = encode(cases, history)
        at = torch.tensor([c.at_fault for c in cases])
        jam = torch.tensor([c.jammed for c in cases])
        offer = torch.tensor([c.offer for c in cases])
        loss = F.cross_entropy(ag.J(torch.cat([h, torch.zeros(len(cases), 8)], 1)), jam)
        for o in range(2):                                             # all-action logs: both photographs
            b = offer[:, o]
            k = at[torch.arange(len(cases)), b]
            loss = loss + F.cross_entropy(ag.O(torch.cat([h, F.one_hot(b, 4).float()], 1)), k)
            loss = loss + F.cross_entropy(ag.J(torch.cat([h, F.one_hot(b, 4).float(), F.one_hot(k, 4).float()], 1)), jam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    # Model-free Q on realized net reward with the learned repair.
    optq = torch.optim.Adam(ag.Q.parameters(), lr=1e-3)
    for step in range(updates):
        cases = batch(rng, 128, routes, TRAIN_PRICES)
        h = encode(cases, history)
        at = torch.tensor([c.at_fault for c in cases])
        jam = torch.tensor([c.jammed for c in cases])
        offer = torch.tensor([c.offer for c in cases])
        price = torch.tensor([c.cost_ticks / 10 for c in cases])
        with torch.no_grad():
            tg = []
            for o in range(2):
                b = offer[:, o]
                k = at[torch.arange(len(cases)), b]
                tg.append((ag.jam(h, b, k).argmax(1) == jam).float() - price)
            tg.append((ag.jam(h).argmax(1) == jam).float())
            target = torch.stack(tg, 1)
        loss = F.mse_loss(ag.Q(h), target)
        optq.zero_grad(set_to_none=True)
        loss.backward()
        optq.step()
    return ag


def evaluate(ag, cases, history):
    """Exact expected net reward over the eight wheel states for (learned or oracle) query x
    (learned or oracle) repair."""
    h = encode(cases, history)
    offer = torch.tensor([c.offer for c in cases])
    price = torch.tensor([c.cost_ticks / 10 for c in cases])
    with torch.inference_mode():
        plan = ag.plan(h, offer, price)
        q = ag.Q(h)
    acts = {"predictive": plan.argmax(1).tolist(), "modelfree": q.argmax(1).tolist()}
    out = []
    for i, c in enumerate(cases):
        ex = values(c.route, c.fault, c.offer, c.cost)
        exl = [float(ex[0]), float(ex[1]), float(ex[COMMIT])]
        oracle_a = int(np.argmax(exl))
        # Learned repair success per action, averaged over wheel states.
        learned_rep = []
        for a in range(3):
            tot = 0.0
            for w in WHEELS:
                arr = arrangement(c.route, w)
                hh = h[i:i + 1]
                with torch.inference_mode():
                    if a == 2:
                        pj = ag.jam(hh)
                    else:
                        b = torch.tensor([c.offer[a]])
                        pj = ag.jam(hh, b, torch.tensor([arr[c.offer[a]]]))
                tot += float(int(pj.argmax(1)) == arr[c.fault])
            learned_rep.append(tot / len(WHEELS) - (0 if a == 2 else c.cost_ticks / 10))
        row = dict(case=c.id, kind=c.kind, price=c.cost_ticks, swaps=len(c.swaps), oracle_action=oracle_a,
                   oracle_value=exl[oracle_a], opposite_option=next((o for o in range(2) if role(c.route, c.fault, c.offer[o]) == "opposite"), -1))
        for agent, al in acts.items():
            a = al[i]
            row[f"{agent}_action"] = a
            row[f"{agent}_query_value"] = exl[a]               # learned query, oracle repair
            row[f"{agent}_net"] = learned_rep[a]               # learned query, learned repair
        row["oracle_query_learned_repair"] = learned_rep[oracle_a]
        row["plan_values"] = json.dumps([round(float(v), 4) for v in plan[i]])
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--test-cases", type=int, default=600)
    p.add_argument("--offers", choices=("any", "balanced"), default="any",
                   help="balanced: decisive training and seen-test offers are the two seen-family opposite bays")
    p.add_argument("--predictions-commit", default="")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    global OFFERS
    OFFERS = a.offers
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    rows, began = [], time.perf_counter()
    for fold in a.folds:
        tests = {}
        for split, held in (("seen", False), ("held", True)):
            r = np.random.default_rng([fold, 9000 + held])
            routes = routes_for(fold, held)
            bal = tuple(p for i, p in enumerate(PAIRINGS) if i != fold) if (a.offers == "balanced" and not held) else None
            tests[f"{split}_decisive_p1"] = [sample_case(r, swaps=int(r.integers(3)), kind="decisive", routes=routes, cost_ticks=1,
                                                         balanced=bal) for _ in range(a.test_cases)]
            tests[f"{split}_tie_p1"] = [sample_case(r, swaps=int(r.integers(3)), kind="tie", routes=routes, cost_ticks=1)
                                        for _ in range(a.test_cases // 3)]
            for price in TRAIN_PRICES[1:] + TEST_PRICES:
                tests[f"{split}_decisive_p{price}"] = [sample_case(r, swaps=int(r.integers(3)), kind="decisive", routes=routes,
                                                                   cost_ticks=price, balanced=bal) for _ in range(a.test_cases // 3)]
        for seed in a.seeds:
            for history in (True, False):
                ag = train_agent(seed, fold, history, a.updates, 0)
                name = "history" if history else "nohistory"
                for tname, cases in tests.items():
                    for r in evaluate(ag, cases, history):
                        rows.append(dict(fold=fold, seed=seed, inputs=name, test=tname, **r))
                print(fold, seed, name, f"{time.perf_counter() - began:.0f}s", flush=True)
    with open(a.out / "rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (a.out / "manifest.json").write_text(json.dumps(dict(vars(a), out=str(a.out), wall_seconds=time.perf_counter() - began), indent=1, default=str))


if __name__ == "__main__":
    main()
