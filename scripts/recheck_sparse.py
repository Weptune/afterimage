"""Learn which plausible display to verify from sparse comparisons with a reference."""
import json
import numpy as np
import torch
from torch import nn
from scripts.active_recheck import OUT, PRICE, library, lookup, POW
from scripts.recheck_drift import read_frames
from scripts.recheck_monitor import DIRECTIONS

HELD = (DIRECTIONS[:, 0]+1) % 4 == DIRECTIONS[:, 1]


def generate(y, rng, n, training):
    ids = rng.integers(len(y), size=(n, 16), dtype=np.int16)
    true = y[ids, :6]
    directions = DIRECTIONS[~HELD if training else HELD]
    a, b = np.repeat(directions, n//len(directions), axis=0).T[:, :, None, None]
    wrong = rng.integers(2, size=true.shape, dtype=np.uint8).astype(bool) & (true == a)
    if training:
        wrong[rng.permutation(n)[:n//2]] = False
    return ids, np.where(wrong, b, true).astype(np.uint8), rng.integers(6, size=n)


def counts(x):
    return np.stack([(x == j).sum((1, 2)) for j in range(4)], axis=1)


def features(hist):
    # One output per displayed symbol, with shared parameters for all symbols.
    order = np.array([[k for k in range(4) if k != j] for j in range(4)])
    other = np.sort(hist[:, order], axis=2)
    data = np.concatenate([hist[..., None], other], axis=2)
    return torch.tensor((data-24)/6, dtype=torch.float32)


def model():
    return nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))


def train(seed, x, target):
    torch.manual_seed(seed)
    net = model()
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    for _ in range(1200):
        idx = torch.randint(len(x), (256,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx]).flatten(), target[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def choose(net, hist, last):
    prob = net(features(hist)).squeeze(-1).sigmoid().numpy()
    score = prob[np.arange(len(hist))[:, None], last]
    return np.where(score.max(1) > PRICE, score.argmax(1), -1), score


def evaluate(y, ids, last, query, reader):
    rows = np.arange(len(ids))
    selected = query >= 0
    receipt = np.full(len(ids), -1, np.int8)
    receipt[selected] = reader[(rows%64)[selected], y[ids[selected], query[selected]]]
    amended = last.copy()
    amended[rows[selected], query[selected]] = receipt[selected]
    prediction = lookup(y)[amended @ POW]
    hit = (amended != last).any(1)
    correct = ids == prediction
    return dict(exact=float(correct.mean()), buy=float(selected.mean()), found=float(hit.mean()),
                net=float((correct-PRICE*selected).mean())), receipt, prediction


def run():
    torch.set_num_threads(1)
    y, _ = library()
    with np.load(OUT/"drift.npz") as f:
        reader = read_frames(f["frames"].reshape(-1, 48, 64, 3)).reshape(64, 4)
    assert (reader == np.arange(4)).all()
    ids, displayed, field = generate(y, np.random.default_rng(4921), 65536, True)
    rows = np.arange(len(ids))
    observed = displayed[rows, -1, field]
    checked = reader[rows%64, y[ids[:, -1], field]]
    hist = counts(displayed)
    x = features(hist)[rows, observed.astype(int)]
    target = torch.tensor(observed != checked, dtype=torch.float32)
    np.savez_compressed(OUT/"sparse-train.npz", hist=hist.astype(np.uint8),
                        observed=observed, checked=checked)
    rng = np.random.default_rng(4922)
    ids, faulty, field = generate(y, rng, 16384, False)
    healthy = y[ids, :6].astype(np.uint8)
    twins = lookup(y)[faulty @ POW].astype(np.int16)
    assert np.array_equal(y[twins, :6], faulty)
    order = rng.permutation(len(ids))
    archive = dict(ids=ids, twins=twins, field=field, order=order)
    summary = {}
    for seed in range(1, 6):
        net = train(seed, x, target)
        torch.save(net.state_dict(), OUT/f"sparse-{seed}.pt")
        results = {}
        for name, data, worlds in (("fault", faulty, ids), ("healthy", healthy, ids),
                                   ("twin", faulty, twins)):
            last = data[:, -1]
            hist = counts(data)
            query, scores = choose(net, hist, last)
            shuffled = counts(data[order, :-1]) + counts(data[:, -1:])
            shuffled_query, _ = choose(net, shuffled, last)
            freq = hist[np.arange(len(hist))[:, None], last]
            popular = freq.argmax(1)
            action = dict(passive=np.full(len(ids), -1), learned=query,
                          random=np.where(query >= 0, field, -1),
                          mode=np.where(query >= 0, popular, -1),
                          always_mode=popular, shuffled=shuffled_query)
            block = {}
            key = f"{seed}_{name}_"
            for policy, j in action.items():
                metrics, receipt, pred = evaluate(y, worlds[:, -1], last, j, reader)
                block[policy] = metrics
                if policy in ("learned", "shuffled"):
                    archive[key+policy+"_query"] = j.astype(np.int8)
                if policy == "learned":
                    archive[key+"receipt"] = receipt
                    archive[key+"prediction"] = pred.astype(np.int16)
            # Calibration is scored over all six possible fields by the evaluator.
            truth = y[worlds[:, -1], :6] != last
            block["calibration"] = dict(predicted=float(scores.mean()), actual=float(truth.mean()),
                                         brier=float(np.mean((scores-truth)**2)))
            archive[key+"score"] = scores
            results[name] = block
        assert np.array_equal(archive[f"{seed}_fault_score"], archive[f"{seed}_twin_score"])
        prob = np.concatenate([archive[f"{seed}_{m}_score"] for m in ("fault","healthy")])
        actual = np.vstack([faulty[:, -1] != healthy[:, -1], np.zeros_like(healthy[:, -1], bool)])
        results["mixed_brier"] = float(np.mean((prob-actual)**2))
        summary[seed] = results
        print(seed, results["fault"]["learned"], results["healthy"]["learned"], flush=True)
    np.savez_compressed(OUT/"sparse.npz", **archive)
    (OUT/"sparse.json").write_text(json.dumps(summary, indent=1)+"\n")


if __name__ == "__main__":
    run()
