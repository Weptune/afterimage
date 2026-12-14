"""Does training on simulated final rewards transfer to a missing ambiguity count?"""
from itertools import product
import json
import numpy as np
import torch
from torch import nn
from scripts.active_recheck import OUT, N, SLOTS, BITS, PRICE, groups, lookup, library, revise


def features(codes):
    return np.where((codes & (codes-1)) != 0, SLOTS[codes, 0] ^ SLOTS[codes, 1], 0)


def rewards(answers):
    # Per ambiguity pattern draw 64 actual worlds. Every source can be
    # confused with its XOR partner by an appropriate input permutation.
    rng = np.random.default_rng(4914)
    patterns = np.array(list(product(range(4), repeat=6)), dtype=np.uint8)
    truth = rng.integers(N, size=(64, len(patterns)))
    targets = []
    for worlds in truth:
        original = answers[worlds, :6]
        masks = BITS[original] | BITS[original ^ patterns]
        assert np.array_equal(features(masks), patterns)
        reward = np.empty((len(patterns), 31), np.uint8)
        for ids, cand in groups(masks, lookup(answers)):
            # Exact success if the recorded true table wins the first-consistent
            # tie break after observation. No ranking or optimal action labels.
            actual = worlds[ids]
            reward[ids, 0] = cand[:, 0] == actual
            possible = answers[cand]
            agrees = possible == answers[actual, None, :]
            earlier = cand[:, :, None] < actual[:, None, None]
            reward[ids, 1:] = ~(agrees & earlier).any(1)
        targets.append(reward)
    return patterns, truth, np.array(targets)


def model():
    return nn.Sequential(nn.Linear(24, 96), nn.SiLU(), nn.Linear(96, 96),
                         nn.SiLU(), nn.Linear(96, 31))


def fit(patterns, targets, exclude_two, seed, balanced=False):
    use = (patterns != 0).sum(1) != 2 if exclude_two else np.ones(len(patterns), bool)
    x = torch.eye(4)[torch.tensor(patterns[use], dtype=torch.long)].flatten(1)
    y = torch.tensor(targets[:, use].mean(0), dtype=torch.float32)
    torch.manual_seed(seed)
    net = model()
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    sizes = (patterns[use] != 0).sum(1)
    weights = torch.tensor(1. / np.bincount(sizes)[sizes], dtype=torch.float32)
    for _ in range(1800):
        if balanced:
            idx = torch.cat([torch.randint(len(x), (96,)), torch.multinomial(weights, 96, True)])
        else:
            idx = torch.randint(len(x), (192,))
        loss = (net(x[idx])-y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def evaluate(net, answers, allowed, centred):
    obs = allowed.reshape(-1, 6)
    x = torch.eye(4)[torch.tensor(features(obs), dtype=torch.long)].flatten(1)
    with torch.inference_mode():
        pred = torch.cat([net(z) for z in x.split(4096)])
        pred[:, 1:] -= PRICE
        action = (pred.argmax(1).numpy()-1).astype(np.int8)
    truth = np.tile(np.arange(N), len(allowed))
    paid = action >= 0
    reports = np.full(len(action), -1, np.int8)
    reports[paid] = centred[answers[truth[paid], action[paid]]]
    final = revise(answers, obs, action, reports)
    stats = {}
    for name, mask in [("overall", np.ones(len(obs), bool)), ("two", ((obs & (obs-1)) != 0).sum(1) == 2)]:
        stats[name] = dict(n=int(mask.sum()), correct=int((final[mask] == truth[mask]).sum()),
                           paid=int(paid[mask].sum()),
                           net=float(((final[mask] == truth[mask])-PRICE*paid[mask]).mean()))
    return action, final, stats


def run(balanced=False):
    torch.set_num_threads(1)
    y, _ = library()
    prefix = "balanced-" if balanced else ""
    if balanced:
        with np.load(OUT/"training.npz") as bank:
            x, rewards_by_world = bank["features"], bank["reward"]
    else:
        x, truth, rewards_by_world = rewards(y)
        np.savez_compressed(OUT/"training.npz", features=x, worlds=truth, reward=rewards_by_world)
    with np.load(OUT/"mixed.npz") as f:
        allowed = f["allowed"]
    with np.load(OUT/"frames.npz") as f:
        centred = f["raw"][0, 0, 0]
        assert np.all(f["raw"][:, :, 0] == centred)
    results, traces = {}, {}
    for held in (True, False):
        for seed in range(1, 6):
            key = prefix + f"{'held' if held else 'full'}-{seed}"
            net = fit(x, rewards_by_world, held, seed, balanced)
            action, final, stats = evaluate(net, y, allowed, centred)
            torch.save(net.state_dict(), OUT/f"{key}.pt")
            results[key] = stats
            traces[key+"_actions"], traces[key+"_pred"] = action, final
            print(key, stats, flush=True)
    (OUT/f"{prefix}learned.json").write_text(json.dumps(results, indent=1)+"\n")
    np.savez_compressed(OUT/f"{prefix}learned.npz", **traces)


if __name__ == "__main__":
    run()
    run(True)
