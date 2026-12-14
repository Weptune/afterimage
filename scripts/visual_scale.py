"""Matched predictors of action-conditioned latch RGB values."""
import hashlib
import json
import time
import numpy as np
import torch
from torch import nn
from scripts.visual_scale_data import CACHE, OUT

DESIGNS = [("gru352", 1600), ("match", 1600), ("store", 1600), ("attention", 1600),
           ("gru96", 1600), ("gru352", 16), ("gru352", 160), ("gru1248", 1600),
           ("gru2208", 1600)]


class Predictor(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        d = int(name[3:]) if name.startswith("gru") else dict(match=64, store=512, attention=192)[name]
        if name != "match":
            self.encoder = nn.Sequential(nn.Linear(576, d), nn.LayerNorm(d), nn.SiLU())
        if name.startswith("gru"):
            self.core = nn.GRU(d, d, batch_first=True)
        elif name == "attention":
            self.positions = nn.Parameter(.05*torch.randn(1, 3, d))
            self.core = nn.TransformerEncoder(nn.TransformerEncoderLayer(
                d, 4, 4*d, dropout=0., activation="gelu", batch_first=True), 2)
        elif name == "store":
            self.core = nn.Sequential(nn.Linear(3*d, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())
        else:
            self.core = nn.Sequential(nn.Linear(5, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())
        self.head = nn.Linear(d, 6)

    def forward(self, x):
        if self.name == "match":
            # Known regions. Compare chromaticity of the panel to each current sign.
            a = x[:, 1, 5, 7:10].mean(1)
            b = x[:, 2, 4:6, 1:4].mean((1, 2))
            c = x[:, 2, 4:6, 12:15].mean((1, 2))
            rgb = torch.stack([a, b, c], 1)
            rgb = nn.functional.normalize(rgb-rgb.mean(2, keepdim=True), dim=2)
            sims = (rgb[:, :1]*rgb[:, 1:]).sum(2)
            fault = x[:, 0, 7, 4]-x[:, 0, 7, 12]
            z = self.core(torch.cat([fault, sims], 1))
        else:
            emb = self.encoder(x.flatten(2))
            if self.name == "store":
                z = self.core(emb.flatten(1))
            elif self.name == "attention":
                z = self.core(emb+self.positions)[:, -1]
            else:
                z = self.core(emb)[0][:, -1]
        return self.head(z).view(-1, 2, 3).sigmoid()


def load(mode, device):
    with np.load(CACHE/f"{mode}.npz") as f:
        x, y = f["x"], f["y"]
        digest = hashlib.sha256(x.tobytes()).hexdigest()
        return (torch.tensor(x.astype(np.float32).reshape(-1, 3, 12, 16, 3), device=device)/4080,
                torch.tensor(y.reshape(-1, 2, 3), device=device)/255., digest)


def fit(name, size, seed, data, device, steps=600):
    key = f"{name}_{size}_{seed}"
    if steps != 600:
        key += f"_steps{steps}"
    start = time.monotonic()
    torch.manual_seed(seed)
    net = Predictor(name).to(device)
    x, y = (k[:size*16] for k in data["train"][:2])
    obs = [x, data["dev"][0], data["paint"][0]]
    if name != "match":
        sd, avg = torch.std_mean(x, 0)
        obs = [(z-avg)/sd.clamp(min=.04) for z in obs]
    opt = torch.optim.AdamW(net.parameters(), lr=.001, fused=device == "cuda")
    gen = torch.Generator().manual_seed(5050+seed)
    idx = torch.randint(len(x), (steps, 128), generator=gen).to(device)
    history = []
    for step, i in enumerate(idx.unbind(), 1):
        opt.zero_grad(set_to_none=True)
        pred = net(obs[0][i])
        loss = (pred-y[i]).square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        history.append(loss.detach())
    net.eval()
    with torch.no_grad():
        result = {"loss":torch.stack(history).cpu().numpy()}
        for mode, inp in zip(("train", "dev", "paint"), obs):
            result[mode] = torch.cat([net(xx) for xx in inp[:2048].split(256)]).cpu().numpy()
    assert all(np.isfinite(z).all() for z in result.values())
    result["parameters"] = sum(p.numel() for p in net.parameters())
    torch.save(net.state_dict(), CACHE/f"{key}.pt")
    np.savez_compressed(OUT/f"{key}.npz", **result)
    print(key, result["parameters"], round(time.monotonic()-start, 1),
          [(result[m][:,:,0].argmin(1) == data[m][1][:len(result[m]),:,0].argmin(1).cpu().numpy()).mean()
           for m in ("train", "dev", "paint")], flush=True)


def run():
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    data = {k:load(k, device) for k in ("train","dev","paint")}
    np.savez_compressed(OUT/"labels.npz", **{k:v[1].cpu().numpy() for k, v in data.items()})
    info = dict(hashes={k:v[2] for k,v in data.items()}, torch=str(torch.__version__),
                device=torch.cuda.get_device_name() if device == "cuda" else "cpu")
    (OUT/"manifest.json").write_text(json.dumps(info, indent=2)+"\n")
    for seed in range(1, 4):
        for name, size in DESIGNS:
            if not (OUT/f"{name}_{size}_{seed}.npz").exists():
                fit(name, size, seed, data, device)


if __name__ == "__main__":
    run()
