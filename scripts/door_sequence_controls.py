"""Check the paired door sequences and score cheap controllers before any world model is trained.

Builds every balanced case for a range of development scenes, asserts the intended pixel
equalities for the two paired families, scores fixed rules, the supervised stripe matchers
and an ideal-observer oracle, and writes per-episode rows, pair rows and a summary table.
"""

import argparse
import csv
import gzip
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from afterimage.door_sequences import (ARMS, BAYS, CASES, Case, LENGTH, TURN, World, build,
                                       grid_for, libraries, nearest_status, query_candidates,
                                       read_status, scene_range, sign_columns)
from afterimage import door_sequences
from afterimage.door_identity import read_sign
from afterimage.painted_route import descriptor, template_scores
from scripts.painted_route_study import Matcher

DEV_START, DEV_SCENES = 6_200_000, 216
MATCHER_SEEDS = (1729, 1730, 1731, 1732, 1733)
CONTROLLERS = ("last_frame_hidden0", "last_frame_copy", "history_only", "invert_visible",
               "bay_rule", "brightness_match", "color_match", "stripe_alignment",
               "stripe_matcher", "oracle")


def sign_row(depth):
    top, bottom = door_sequences.SIGN_ROWS
    low = int(np.ceil(24 - 48 * top / depth))
    high = int(np.ceil(24 - 48 * bottom / depth))
    return (low + high - 1) // 2


def read_ink(frame, scene, pose, bay):
    """Per-column stripe ink and visibility read from pixels at a known camera pose."""
    grid = grid_for(scene.layout, (0, 0))
    cols, us, depths = sign_columns(grid, pose, scene.layout[bay])
    rows = np.array([sign_row(d) for d in depths])
    px = frame[rows, cols].astype(int)
    visible = px.max(axis=1) - px.min(axis=1) > 10
    ink = (px.min(axis=1) > 100).astype(int)
    return us, ink, visible


def decode_shape(us, ink, visible):
    """Recover a 4-of-9 bar pattern from an uncovered, unshifted earlier view."""
    bars = np.clip(np.floor(us * 9).astype(int), 0, 8)
    shape = []
    for bar in range(9):
        values = ink[(bars == bar) & visible]
        if not len(values) or values.min() != values.max():
            return None
        shape.append(int(values[0]))
    return tuple(shape)


def consistent(shape, us, ink, visible, phase_limit=0.08):
    """Does any phase in [-limit, limit] reproduce the visible ink exactly? Enumerates breakpoints."""
    us, ink = us[visible], ink[visible]
    if not len(us):
        return True
    bars = np.asarray(shape)
    cuts = np.concatenate([np.arange(10) / 9 - u for u in us])
    cuts = np.sort(cuts[(cuts > -phase_limit) & (cuts < phase_limit)])
    edges = np.concatenate([[-phase_limit], cuts, [phase_limit]])
    probes = np.unique(np.concatenate([edges, (edges[:-1] + edges[1:]) / 2]))
    for phase in probes:
        pred = bars[np.clip(np.floor((us + phase) * 9).astype(int), 0, 8)]
        if np.array_equal(pred, ink):
            return True
    return False


def region(world, pose, after, bay):
    """Pixels that depend on one bay's door status at this pose and world state."""
    base = list(world.after_status if after else world.before_status)
    frames = []
    for s in range(2):
        st = list(base)
        st[bay] = s
        frames.append(world.frame(pose, after, status_by_bay=tuple(st)))
    return np.any(frames[0] != frames[1], axis=-1)


def sign_pixels(world, pose, after, bay):
    mask = np.zeros((48, 64), dtype=np.uint8)
    world.frame(pose, after, mask=mask)
    return mask == bay + 1


def check_pairs(scene, episodes):
    """Assert the paired-family invariances and describe the pixels that change."""
    rows = []
    p = scene.pre_wait
    before = p + TURN
    r = scene.return_index
    q = scene.query_index
    for arm in ARMS:
        # Family H: the hidden door's earlier status flips; everything from darkness on is fixed.
        for swap, change, x_status in itertools.product(range(2), range(2), range(2)):
            pair = []
            for y_status in range(2):
                prior = [0, 0]
                prior[1 - swap] = x_status
                prior[swap] = y_status
                pair.append(Case(tuple(prior), swap, change, arm))
            e = [episodes[c] for c in pair]
            for query in ("visible", "hidden"):
                a, b = e[0][query], e[1][query]
                assert np.array_equal(a.actions, b.actions) and np.array_equal(a.visible, b.visible)
                assert np.array_equal(a.inputs[before + 1:], b.inputs[before + 1:]), "inputs after darkness differ"
            a, b = e[0]["hidden"], e[1]["hidden"]
            world = World(scene, pair[0])
            changed = 0
            for t in range(before + 1):
                diff = np.any(a.inputs[t] != b.inputs[t], axis=-1)
                allowed = region(world, a.poses[t], False, pair[0].hidden)
                assert not (diff & ~allowed).any(), "history differs outside the hidden door"
                changed += int(diff.sum())
            assert changed > 0
            hid = np.any(a.query_frame != b.query_frame, axis=-1)
            vis = np.any(e[0]["visible"].query_frame != e[1]["visible"].query_frame, axis=-1)
            assert hid.any() and not vis.any()
            rows.append(dict(family="history_flip", scene=scene.seed, arm=arm, a=a.id, b=b.id,
                             divergent=True, input_pixels_changed=changed, return_pixels_changed=0,
                             hidden_target_pixels=int(hid.sum()), visible_target_pixels=0,
                             answers_a=a.case.answers, answers_b=b.case.answers))
        # Family S: same history, pose, timing and seen status; the returned sign identity flips.
        for prior in itertools.product(range(2), range(2)):
            for change in range(2):
                first = Case(prior, 0, change, arm)
                seen = first.seen_status
                second = Case(prior, 1, prior[0] ^ seen, arm)
                assert second.seen_status == seen
                e = [episodes[first], episodes[second]]
                for query in ("visible", "hidden"):
                    a, b = e[0][query], e[1][query]
                    assert np.array_equal(a.actions, b.actions) and np.array_equal(a.visible, b.visible)
                    assert np.array_equal(a.inputs[:before + 1], b.inputs[:before + 1]), "history differs"
                a, b = e[0]["hidden"], e[1]["hidden"]
                diff = np.any(a.inputs[r] != b.inputs[r], axis=-1)
                signs = sign_pixels(World(scene, first), a.poses[r], True, 1) | sign_pixels(World(scene, second), a.poses[r], True, 1)
                assert not (diff & ~signs).any(), "return frame differs outside the sign"
                assert read_status(a.inputs[r]) == read_status(b.inputs[r]) == seen
                vis = np.any(e[0]["visible"].query_frame != e[1]["visible"].query_frame, axis=-1)
                vsigns = sign_pixels(World(scene, first), e[0]["visible"].poses[q], True, 1) | sign_pixels(World(scene, second), e[0]["visible"].poses[q], True, 1)
                assert not (vis & ~vsigns).any(), "visible target differs outside the sign"
                hid = np.any(a.query_frame != b.query_frame, axis=-1)
                hsigns = sign_pixels(World(scene, first), a.poses[q], True, 0) | sign_pixels(World(scene, second), a.poses[q], True, 0)
                divergent = first.divergent
                assert (a.answer != b.answer) == divergent
                if not divergent:
                    assert not (hid & ~hsigns).any(), "convergent hidden targets differ outside the sign"
                rows.append(dict(family="sign_swap", scene=scene.seed, arm=arm, a=a.id, b=b.id,
                                 divergent=bool(divergent), input_pixels_changed=int(diff.sum()),
                                 return_pixels_changed=int(diff.sum()),
                                 hidden_target_pixels=int(hid.sum()),
                                 hidden_target_outside_sign=int((hid & ~hsigns).sum()),
                                 visible_target_pixels=int(vis.sum()),
                                 answers_a=a.case.answers, answers_b=b.case.answers))
    return rows


def controller_outputs(scene, case, episode, matchers):
    p = scene.pre_wait
    view0, view1 = episode.inputs[p], episode.inputs[p + TURN]
    ret = episode.inputs[scene.return_index]
    seen = read_status(ret)
    old = (read_status(view0), read_status(view1))
    out = {}

    def by_identity(x):
        if x is None:
            return (seen, None)
        return (seen, old[1 - x])

    out["last_frame_hidden0"] = (seen, 0, None)
    out["last_frame_copy"] = (seen, seen, None)
    out["history_only"] = (old[1], old[0], None)
    out["invert_visible"] = (1 - old[1], old[0], None)
    out["bay_rule"] = (seen, old[0], 1)
    lum = [f.astype(float).mean() for f in (view0, view1, ret)]
    x = int(np.argmin([abs(lum[2] - lum[0]), abs(lum[2] - lum[1])]))
    out["brightness_match"] = (*by_identity(x), x)
    col = [read_sign(f) for f in (view0, view1, ret)]
    x = int(np.argmin([np.linalg.norm(col[2] - col[0]), np.linalg.norm(col[2] - col[1])]))
    out["color_match"] = (*by_identity(x), x)
    desc = np.stack([descriptor(f) for f in (view0, view1, ret)])
    if desc[2, 1].sum() == 0:
        out["stripe_alignment"] = (seen, None, None)
    else:
        x = int(template_scores(desc[:2], desc[2]).argmax())
        out["stripe_alignment"] = (*by_identity(x), x)
    with torch.no_grad():
        votes = [int(m(torch.from_numpy(desc[None])).argmax(1)) for m in matchers]
    out["stripe_matcher"] = votes
    # Oracle: patterns decoded from the two earlier frames, the return stripes read at the
    # dead-reckoned return pose, and every phase shift the generator allows.
    shapes = []
    for bay, frame in ((0, view0), (1, view1)):
        shape = decode_shape(*read_ink(frame, scene, episode.poses[p + TURN * bay], bay))
        if shape is None or shape != scene.shapes[bay]:
            raise AssertionError(f"Earlier pattern not recoverable in scene {scene.seed}")
        shapes.append(shape)
    obs = read_ink(ret, scene, episode.poses[scene.return_index], 1)
    fits = [consistent(s, *obs) for s in shapes]
    if not any(fits):
        raise AssertionError(f"No identity explains the return frame in {episode.id}")
    x = fits.index(True) if sum(fits) == 1 else None
    out["oracle"] = (*by_identity(x), x)
    out["_ambiguous"] = sum(fits) == 2
    out["_old"] = old
    out["_seen"] = seen
    return out


def score_scene(args):
    seed, scene, matcher_states = args
    torch.set_num_threads(1)
    matchers = []
    for state in matcher_states:
        m = Matcher()
        m.load_state_dict(state)
        matchers.append(m.eval())
    episodes = {case: {q: build(scene, case, q) for q in ("visible", "hidden")} for case in CASES}
    pairs = check_pairs(scene, episodes)
    rows = []
    for case in CASES:
        ep = episodes[case]["hidden"]
        out = controller_outputs(scene, case, ep, matchers)
        truth = case.answers
        assert out["_old"] == case.prior and out["_seen"] == case.seen_status, "status reader failed"
        for query in ("visible", "hidden"):
            e = episodes[case][query]
            cands = query_candidates(e)
            assert nearest_status(e.query_frame, cands["status"])[0] == e.answer
            assert read_status(e.query_frame) == e.answer
        row = dict(id=ep.id, scene=scene.seed, arm=case.arm, layout="".join(scene.layout),
                   pre_wait=scene.pre_wait, blind=scene.blind, forward=scene.forward,
                   prior_a=case.prior[0], prior_b=case.prior[1], swap=case.swap, change=case.change,
                   returned=case.returned, answer_visible=case.seen_status,
                   answer_hidden=case.prior[case.hidden], divergent=int(case.divergent),
                   oracle_ambiguous=int(out["_ambiguous"]))
        for name in CONTROLLERS:
            if name == "stripe_matcher":
                for s, vote in zip(MATCHER_SEEDS, out[name]):
                    row[f"matcher{s}_visible"] = case.seen_status
                    row[f"matcher{s}_hidden"] = case.prior[1 - vote]
                    row[f"matcher{s}_identity"] = vote
                continue
            vis, hid, ident = out[name]
            row[f"{name}_visible"] = vis
            row[f"{name}_hidden"] = "" if hid is None else hid
            row[f"{name}_identity"] = "" if ident is None else ident
        rows.append(row)
    return rows, pairs


def credit(value, truth, divergent=True):
    """1 or 0 for a definite answer, 0.5 for an abstention when the two answers differ."""
    if value == "":
        return 1.0 if not divergent else 0.5
    return float(int(value) == truth)


def summarize(rows):
    names = [n for n in CONTROLLERS if n != "stripe_matcher"] + [f"matcher{s}" for s in MATCHER_SEEDS]
    table = {}
    for arm in ARMS:
        sub = [r for r in rows if r["arm"] == arm]
        table[arm] = {}
        for name in names:
            vis = np.array([credit(r[f"{name}_visible"], r["answer_visible"]) for r in sub])
            hid = np.array([credit(r[f"{name}_hidden"], r["answer_hidden"], bool(r["divergent"])) for r in sub])
            div = np.array([r["divergent"] for r in sub], bool)
            swap = np.array([r["swap"] for r in sub], bool)
            joint = vis * hid
            ident = np.array([0.5 if r[f"{name}_identity"] == "" else float(int(r[f"{name}_identity"]) == r["returned"]) for r in sub])
            table[arm][name] = dict(visible=vis.mean(), hidden=hid.mean(), joint=joint.mean(),
                                    hidden_divergent=hid[div].mean(), hidden_divergent_swap=hid[div & swap].mean(),
                                    joint_divergent=joint[div].mean(), identity=ident.mean())
        mean = {k: np.mean([table[arm][f"matcher{s}"][k] for s in MATCHER_SEEDS]) for k in table[arm]["oracle"]}
        table[arm]["stripe_matcher_mean"] = mean
    return table


def pair_shortcuts(rows, pairs):
    """Fraction of divergent designed pairs on which a controller is right on both members' hidden answers."""
    index = {r["id"]: r for r in rows}
    names = [n for n in CONTROLLERS if n != "stripe_matcher"] + [f"matcher{s}" for s in MATCHER_SEEDS]
    out = {}
    for family in ("history_flip", "sign_swap"):
        out[family] = {}
        for arm in ARMS:
            fam = [p for p in pairs if p["family"] == family and p["divergent"] and p["arm"] == arm]
            cell = {"pairs": len(fam)}
            for name in names:
                both = [credit(index[p["a"]][f"{name}_hidden"], index[p["a"]]["answer_hidden"]) == 1.0
                        and credit(index[p["b"]][f"{name}_hidden"], index[p["b"]]["answer_hidden"]) == 1.0 for p in fam]
                cell[name] = float(np.mean(both))
            out[family][arm] = cell
    return out


def load_rows(path):
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("id", "arm", "layout", "family", "a", "b", "answers_a", "answers_b") and v not in ("", "True", "False"):
                r[k] = int(v)
            elif v in ("True", "False"):
                r[k] = v == "True"
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matchers", type=Path, default=Path("runs/painted-route-repeat/checkpoints"))
    parser.add_argument("--scenes", type=int, default=DEV_SCENES)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rescore", action="store_true", help="Recompute the summary from saved rows")
    parser.add_argument("--sign-profile", choices=sorted(door_sequences.SIGN_PROFILES), default="standard")
    args = parser.parse_args()
    door_sequences.set_sign_profile(args.sign_profile)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.rescore:
        rows, pairs = load_rows(args.out / "control_rows.csv.gz"), load_rows(args.out / "pair_rows.csv.gz")
        write_summary(args, rows, pairs, len({r["scene"] for r in rows}))
        return
    _, library = libraries()
    scenes = scene_range(DEV_START, args.scenes, library)
    states = [torch.load(args.matchers / f"matcher-{s}.pt", weights_only=True)["state_dict"] for s in MATCHER_SEEDS]
    with Pool(args.workers, initializer=door_sequences.set_sign_profile, initargs=(args.sign_profile,)) as pool:
        results = pool.map(score_scene, [(s.seed, s, states) for s in scenes], chunksize=4)
    rows = [r for rs, _ in results for r in rs]
    pairs = [p for _, ps in results for p in ps]
    with gzip.open(args.out / "control_rows.csv.gz", "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with gzip.open(args.out / "pair_rows.csv.gz", "wt", newline="") as f:
        keys = sorted({k for p in pairs for k in p})
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(pairs)
    write_summary(args, rows, pairs, len(scenes))


def write_summary(args, rows, pairs, n_scenes):
    summary = dict(sign_profile=door_sequences.PROFILE, scenes=n_scenes, first_scene=DEV_START, episodes=len(rows),
                   pairs={fam: dict(total=sum(p["family"] == fam for p in pairs),
                                    divergent=sum(p["family"] == fam and p["divergent"] for p in pairs))
                          for fam in ("history_flip", "sign_swap")},
                   oracle_ambiguous={arm: float(np.mean([r["oracle_ambiguous"] for r in rows if r["arm"] == arm])) for arm in ARMS},
                   table=summarize(rows), pair_both_correct=pair_shortcuts(rows, pairs))
    (args.out / "control_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps({arm: {k: round(v["joint_divergent"], 3) for k, v in t.items()} for arm, t in summary["table"].items()}, indent=1))


if __name__ == "__main__":
    main()
