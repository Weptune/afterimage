"""Width sweep using the same sparse training and evaluation records at every size."""
import json
import numpy as np
import torch
from torch import nn
from scripts.recheck_sparse import OUT, library, features, counts, model

WIDTHS = (32, 256, 1024)
RATES = (.003, .0003)
SEEDS = range(1, 6)


def network(w):
    return nn.Sequential(nn.Linear(4, w), nn.SiLU(), nn.Linear(w, w//2),
                         nn.SiLU(), nn.Linear(w//2, 1))


def batches(seed, n):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model()  # burn exactly the original small model's initialization
        return torch.stack([torch.randint(n, (256,)) for _ in range(1200)])


def train(net, x, target, indices, rate):
    opt = torch.optim.Adam(net.parameters(), lr=rate)
    for idx in indices.unbind():
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx]).flatten(), target[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def run():
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    y, _ = library()
    with np.load(OUT/"sparse-train.npz") as bank:
        field = bank["observed"].astype(int)
        x = features(bank["hist"].astype(int))[np.arange(len(field)), field].to(device)
        target = torch.tensor(field != bank["checked"], dtype=torch.float32, device=device)
    with np.load(OUT/"sparse.npz") as bank:
        seen = y[bank["twins"], :6]
        true = y[bank["ids"], :6]
    windows = np.concatenate([seen, true])
    inputs = features(counts(windows)).to(device)
    params = {}
    scores = {}
    for seed in SEEDS:
        indices = batches(seed, len(x)).to(device)
        for w in WIDTHS:
            for rate in RATES:
                torch.manual_seed(seed)
                net = train(network(w).to(device), x, target, indices, rate)
                key = f"w{w}_lr{rate}_{seed}"
                params[key] = sum(p.numel() for p in net.parameters())
                with torch.no_grad():
                    probs = torch.cat([net(k).sigmoid().squeeze(-1).cpu()
                                       for k in inputs.split(2048)]).numpy()
                    scores[key] = probs[np.arange(len(windows))[:, None], windows[:, -1]]
                assert np.isfinite(scores[key]).all()
                print(key, params[key], flush=True)
    np.savez_compressed(OUT/"scale-scores.npz", **scores)
    info = dict(device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                torch=str(torch.__version__), parameters=params)
    (OUT/"scale-config.json").write_text(json.dumps(info, indent=1)+"\n")
    from scripts.check_recheck_scale import summarize
    (OUT/"scale.json").write_text(json.dumps(summarize(), indent=1)+"\n")


if __name__ == "__main__":
    run()
