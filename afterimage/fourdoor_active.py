"""Active inspection: which photograph is worth paying for?

Story. Four doors ride on a wheel in the cyclic order A -> B -> C -> D (the reference board's
reading order). Each bay is fed by one wheel slot; a route board shows, for every bay, which slot
feeds it (slot + 1 bright ticks), and later frames may show cable exchanges between two bays.
In the dark the wheel turns by a uniform offset and flips over with probability 1/2 (eight equally
likely wheel states), unseen. Bay f flashes. The board then offers two photographs, each of one
marked bay; the agent may buy one (cost 0.10) or commit at once. After an independent unseen
rearrangement the doors are revealed and the agent sends the cart to one bay. Reward: 1 for
repairing the jammed door, minus the cost.

Why history matters. Every bay's identity is uniform over A-D in every history. The bay fed by the
slot opposite f's slot names the jammed door exactly (opposite doors on the wheel are A-C and
B-D). A bay fed by a neighbouring slot leaves two candidates because the flip is unknown. Which
offered bay is the opposite one depends only on the remembered route.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as Fr
from itertools import permutations, product

import numpy as np

from . import fourdoor as fd

N = 4
WHEELS = tuple(tuple((o + d * s) % N for s in range(N)) for o, d in product(range(N), (1, -1)))   # slot -> identity
ROUTES = tuple(permutations(range(N)))                                                          # bay -> slot
COST = Fr(1, 10)
COMMIT = "commit"


def apply_swaps(route, swaps):
    r = list(route)
    for x, y in swaps:
        r[x], r[y] = r[y], r[x]
    return tuple(r)


def arrangement(route, wheel):
    return tuple(wheel[route[b]] for b in range(N))


def pairing(route):
    """Which bays are fed by opposite slots: a frozenset of two bay pairs (3 possible pairings)."""
    inv = {s: b for b, s in enumerate(route)}
    return frozenset(frozenset((inv[s], inv[(s + 2) % N])) for s in range(2))


PAIRINGS = (frozenset({frozenset({0, 1}), frozenset({2, 3})}), frozenset({frozenset({0, 2}), frozenset({1, 3})}),
            frozenset({frozenset({0, 3}), frozenset({1, 2})}))


def role(route, f, b):
    """'opposite' or 'neighbour' (b != f)."""
    return "opposite" if (route[b] - route[f]) % N == 2 else "neighbour"


def value(route, f, action, offer, cost=COST):
    """Exact expected reward of an action (COMMIT or an index into ``offer``) with the optimal
    repair afterwards, averaging over the eight wheel states."""
    groups = defaultdict(Counter)
    for w in WHEELS:
        a = arrangement(route, w)
        obs = None if action == COMMIT else a[offer[action]]
        groups[obs][a[f]] += 1
    success = Fr(sum(max(c.values()) for c in groups.values()), len(WHEELS))
    return success - (0 if action == COMMIT else cost)


def values(route, f, offer, cost=COST):
    return {act: value(route, f, act, offer, cost) for act in (0, 1, COMMIT)}


def two_history_table():
    """The worked example: routes [0,2,1,3] and [0,1,2,3], bay 0 flashes, offer bays 1 and 2."""
    h1, h2 = (0, 2, 1, 3), (0, 1, 2, 3)
    offer = (1, 2)
    v = [values(h, 0, offer) for h in (h1, h2)]
    immediate = sum(x[COMMIT] for x in v) / 2
    adaptive = sum(max(x.values()) for x in v) / 2
    fixed = max(sum(x[a] for x in v) / 2 for a in (0, 1))
    worse = sum(min(x[0], x[1]) for x in v) / 2
    return dict(immediate=immediate, less_informative=worse, best_fixed=fixed, adaptive=adaptive)


# ----------------------------------------------------------------------------- balanced family

@dataclass(frozen=True)
class ActiveCase:
    route0: tuple                    # route shown first
    swaps: tuple                     # visible cable exchanges (pairs of bays), applied in order
    wheel: int                       # index into WHEELS (hidden)
    fault: int
    offer: tuple                     # two offered bays (left button, right button)
    now: tuple                       # identity per bay at the reveal
    cost_ticks: int = 1              # price shown on the offer board (ticks of 0.1)

    @property
    def route(self):
        return apply_swaps(self.route0, self.swaps)

    @property
    def at_fault(self):
        return arrangement(self.route, WHEELS[self.wheel])

    @property
    def jammed(self):
        return self.at_fault[self.fault]

    @property
    def repair_bay(self):
        return self.now.index(self.jammed)

    @property
    def cost(self):
        return Fr(self.cost_ticks, 10)

    def values(self):
        return values(self.route, self.fault, self.offer, self.cost)

    def best(self):
        v = self.values()
        top = max(v.values())
        return [a for a, x in v.items() if x == top]

    @property
    def kind(self):
        roles = sorted(role(self.route, self.fault, b) for b in self.offer)
        return "decisive" if roles == ["neighbour", "opposite"] else "tie"

    @property
    def id(self):
        sw = "".join(f"{x}{y}" for x, y in self.swaps) or "none"
        return (f"active-r{''.join(map(str, self.route0))}-s{sw}-w{self.wheel}-f{self.fault}-o{self.offer[0]}{self.offer[1]}"
                f"-c{self.cost_ticks}-n{''.join(map(str, self.now))}")


def opposite_bay(pairing_, f):
    return next(b for pair in pairing_ for b in pair if f in pair and b != f)


def sample_case(rng, *, swaps=0, kind="decisive", routes=ROUTES, cost_ticks=1, balanced=None):
    """Uniform route (among ``routes`` after the swaps), wheel, fault, reveal; offer drawn so that the
    case is ``kind`` ('decisive': one opposite and one neighbour bay; 'tie': two neighbours).

    balanced: optional pair of pairings. Decisive offers are then always {the bay opposite f under the
    first pairing, the bay opposite f under the second}; with routes drawn from those two pairings,
    which offered bay is informative is then a coin flip given the flashing bay and the offer, so the
    offer itself carries no answer."""
    while True:
        route0 = ROUTES[rng.integers(len(ROUTES))]
        sw = tuple(tuple(int(v) for v in sorted(rng.permutation(N)[:2])) for _ in range(swaps))
        route = apply_swaps(route0, sw)
        if route not in routes:
            continue
        f = int(rng.integers(N))
        others = [b for b in range(N) if b != f]
        opp = [b for b in others if role(route, f, b) == "opposite"]
        nb = [b for b in others if role(route, f, b) == "neighbour"]
        if kind == "decisive" and balanced is not None:
            pair = [opposite_bay(balanced[0], f), opposite_bay(balanced[1], f)]
            assert opp[0] in pair
        elif kind == "decisive":
            pair = [opp[0], nb[int(rng.integers(2))]]
        else:
            pair = list(nb)
        if rng.integers(2):
            pair.reverse()
        return ActiveCase(route0, sw, int(rng.integers(len(WHEELS))), f, tuple(pair), fd.ALL[rng.integers(24)], cost_ticks)


# ----------------------------------------------------------------------------- rendering

@dataclass(frozen=True)
class ActiveTimeline:
    n_swaps: int
    wait: int = 0
    dark: int = 1

    @property
    def route(self):
        return 2

    @property
    def turn(self):                 # first frame turning to the bays (shutters already closed)
        return self.route + 2 + 2 * self.n_swaps

    @property
    def hidden(self):
        return self.turn + 4 + self.wait

    @property
    def flash(self):
        return self.hidden + fd.HIDDEN

    @property
    def offer(self):
        return self.flash + 2 + self.dark + 4

    @property
    def choice(self):               # index of the query action
        return self.offer + 1

    @property
    def photo(self):
        return self.choice + 1

    @property
    def reveal(self):
        return self.photo + 2 + 4

    @property
    def decision(self):
        return self.reveal

    @property
    def length(self):
        return self.decision + 3


def schedule(tl, query, repair):
    """query: 0, 1 or COMMIT; repair: bay."""
    a = [fd.WAIT] * tl.turn
    a += [fd.RIGHT] * 4
    a += [fd.WAIT] * (tl.flash + 2 + tl.dark - len(a))
    a += [fd.LEFT] * 4
    a += [fd.WAIT] * (tl.choice - len(a))
    a += [fd.COMMIT if query == COMMIT else fd.INSPECT[query]]
    a += [fd.WAIT] * (tl.reveal - 4 - len(a))
    a += [fd.RIGHT] * 4
    a += [fd.REPAIR[repair]]
    a += [fd.WAIT] * (tl.length - len(a))
    assert len(a) == tl.length and a[tl.choice] in (fd.COMMIT, *fd.INSPECT) and a[tl.reveal] in fd.REPAIR
    seen = np.zeros(tl.length + 1, bool)
    seen[:tl.turn] = True
    seen[tl.flash:tl.flash + 2] = True
    seen[tl.offer:tl.offer + 2] = True
    seen[tl.photo:tl.photo + 2] = True                   # board off (dark grey) when no photo was bought
    seen[tl.reveal] = True
    seen[tl.reveal + 1:] = True
    return np.asarray(a, np.uint8), seen


def scene_at(tl, case, t, query, repair):
    S = fd.Scene
    if t < tl.route:
        return S("board", None, True, board="reference")
    if t < tl.route + 2:
        return S("board", None, True, board="route", route=case.route0)
    if t < tl.turn:
        k = (t - tl.route - 2) // 2
        x, y = case.swaps[k]
        return S("board", None, True, board="offer", offer=((x, y), 0))
    a = case.at_fault
    if t < tl.flash:
        return S("bays", a, True, board="off")
    if t < tl.flash + 2:
        latch = [fd.LATCH_OFF] * N
        latch[case.fault] = fd.LATCH_RED
        return S("bays", a, True, tuple(latch), case.fault, board="off")
    if t < tl.offer:
        return S("board", a, True, board="off")
    if t < tl.photo:
        return S("board", a, True, board="offer", offer=(case.offer, case.cost_ticks))
    if t < tl.photo + 2:
        if query == COMMIT:
            return S("board", a, True, board="off")
        b = case.offer[query]
        return S("board", a, True, board="photo", photo=(b, a[b]))
    if t <= tl.reveal:
        return S("bays", case.now, t < tl.reveal, board="off")
    k = t - tl.reveal
    latch = [fd.LATCH_OFF] * N
    if k >= 1 and case.now[repair] == case.jammed:
        latch[repair] = fd.REPAIRED
    return S("bays", case.now, False, tuple(latch), board="off", cart=repair)


def build(layout, case, query, repair):
    tl = ActiveTimeline(len(case.swaps), layout.wait, layout.dark)
    actions, seen = schedule(tl, query, repair)
    from ._vendor import world_gen
    pose = (*fd.CAMERA, (fd.FACING_BOARD + layout.yaw) % math.tau)
    poses = [pose]
    for act in actions:
        if act in fd._RAYCAST_ACTION:
            pose = world_gen.apply_action(fd.GRID, *pose, fd._RAYCAST_ACTION[int(act)])
        poses.append(pose)
    scenes = [scene_at(tl, case, t, query, repair) for t in range(tl.length + 1)]
    targets = np.stack([fd.render(layout, s, p) for s, p in zip(scenes, poses)])
    inputs = np.where(seen[:, None, None, None], targets, 0).astype(np.uint8)
    return dict(actions=actions, visible=seen, targets=targets, inputs=inputs, timeline=tl, scenes=scenes,
                success=case.now[repair] == case.jammed)
