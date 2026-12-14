"""Separate event-time information and outcome loss in the visual latch study."""
import numpy as np
import torch
from torch import nn
from scripts.visual_scale_data import CACHE, OUT

DESIGNS = ("event_full", "movie_pixel", "movie_full", "event_scaled", "movie_scaled", "wide_full")


def pack(mode, device):
    with np.load(CACHE/f"{mode}.npz") as f, np.load(CACHE/f"movie-{mode}.npz") as g:
        events = f["x"].reshape(-1, 3, 576)
        n = len(events)
        frames = np.concatenate((events.reshape(-1, 576), g["neutrals"].reshape(-1, 576),
                                 np.zeros((1, 576), dtype=np.uint16)))
        refs = g["refs"].reshape(n, -1).astype(np.int64)
        i = np.arange(n)[:,None]
        b = 3*n+8*np.repeat(g["palette"], 16)[:,None]+4*(i%2)
        codes = np.where(refs < 3, 3*i+refs, np.where(refs < 7, b+refs-3, len(frames)-1))
        return dict(bank=torch.tensor(frames.astype(np.float32), device=device)/4080,
                    codes=torch.tensor(codes, device=device),
                    length=torch.tensor(np.repeat(g["length"], 16), device=device),
                    pixel=torch.tensor(f["y"].reshape(n,-1), device=device)/255.,
                    full=torch.tensor(g["y"].reshape(n,-1).astype(np.float32), device=device)/4080)


def inputs(data, i, event):
    if event and "summary" in data:
        return data["summary"][i], None
    if event:
        return data["bank"][3*i[:,None]+torch.arange(3,device=i.device)], None
    return data["bank"][data["codes"][i]], data["length"][i]


def normalize(train, event):
    sums, squares, n = 0, 0, 0
    for ids in torch.arange(len(train["codes"]), device=train["codes"].device).split(512):
        x, length = inputs(train, ids, event)
        if length is None:
            n += len(ids)
            dims = 0
        else:
            n += (length+1).sum()
            dims = (0,1)
        sums += x.sum(dims)
        squares += x.square().sum(dims)
    mean = sums/n
    return mean, ((squares-n*mean.square())/(n-1)).clamp(min=.04**2).sqrt()


class Movie(nn.Module):
    def __init__(self, d, dim):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(576,d), nn.LayerNorm(d), nn.SiLU())
        self.gru = nn.GRU(d,d,batch_first=True)
        self.out = nn.Linear(d,dim)

    def forward(self, x, length):
        h = self.gru(self.enc(x))[0]
        z = h[:, -1] if length is None else h[torch.arange(len(x),device=x.device),length]
        if hasattr(self,'latch'):
            return torch.cat([self.out(z), self.latch(z)],1)
        return self.out(z)


def fit(design, seed, data, stats, device):
    key = f"{design}-{seed}"
    event = design.startswith(("event","shared","pool"))
    aux = design.endswith("aux")
    scaled = design.endswith("scaled")
    target = "pixel" if design.endswith("pixel") else "full"
    train = data["train"]
    avg, sd = stats[event]
    y = train[target]
    if design.endswith(("paired","joint")):
        z = y.view(-1,2,8,y.size(1))
        weight = (z[:,0]-z[:,1]).square().mean((0,1))
        weight = weight/weight.mean()
        if design.endswith("joint"):
            weight = weight+1
    if scaled:
        scale, base = torch.std_mean(y, 0)
        scale = scale.clamp(min=.04)
        y = (y-base)/scale
    torch.manual_seed(seed)
    model = Movie(1248 if design.startswith("wide") else 352, y.size(1)).to(device)
    if aux:
        model.latch = nn.Linear(352,6).to(device)
    if design == "slots_aux":
        model.slots = nn.Sequential(nn.Linear(576,64),nn.SiLU(),nn.Linear(64,3)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, fused=device=="cuda")
    gen = torch.Generator().manual_seed(5050+seed)
    idx = torch.randint(len(y), (600,128), generator=gen).to(device)

    def predict(rows, i):
        a, t = inputs(rows, i, event)
        x = (a-avg)/sd
        if hasattr(model,"slots"):
            keep = a.amax(-1)>0
            weight = model.slots(x).masked_fill(~keep[:,:,None],-torch.inf).softmax(1)
            x = weight.transpose(1,2) @ x
            t = None
        p = model(x, t)
        return p if scaled else p.sigmoid()

    losses = []
    for i in idx.unbind():
        opt.zero_grad(set_to_none=True)
        pred = predict(train,i)
        residual = (pred[:,:y.size(1)]-y[i]).square()
        loss = (residual*weight).mean() if design.endswith(("paired","joint")) else residual.mean()
        if aux:
            loss = loss + (pred[:,-6:]-train['pixel'][i]).square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        losses.append(loss.detach())
    result = {"parameters":sum(p.numel() for p in model.parameters()), "loss":torch.stack(losses).cpu().numpy()}
    model.eval()
    with torch.no_grad():
        for mode, block in data.items():
            p = torch.cat([predict(block, i) for i in torch.arange(2048,device=device).split(128)])
            if aux:
                result[mode+"_aux"] = p[:,-6:].view(-1,2,3).cpu().numpy()
                p = p[:,:-6]
            if scaled:
                p = p*scale+base
            result[mode+"_mse"] = (p-block[target][:2048]).square().mean(1).cpu().numpy()
            if target == "pixel":
                z = p.view(-1,2,3)
            else:
                frames = p.view(-1,2,12,16,3)
                z = frames[:, [0,1],7,[7,8]]
                if mode == "dev":
                    result["examples"] = frames[:16].cpu().numpy()
                    result["actual"] = block[target][:16].view(-1,2,12,16,3).cpu().numpy()
            result[mode] = z.cpu().numpy()
    assert all(np.isfinite(v).all() for v in result.values())
    torch.save(model.state_dict(), CACHE/f"{key}.pt")
    np.savez_compressed(OUT/f"{key}.npz", **result)
    print(key,[(result[m][:,:,0].argmin(1)==data[m]["pixel"][:2048,::3].argmin(1).cpu().numpy()).mean()
               for m in data],flush=True)


def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = {m:pack(m,device) for m in ("train","dev","paint")}
    stats = {e:normalize(data["train"],e) for e in (False,True)}
    for seed in range(1,4):
        for design in DESIGNS:
            if not (OUT/f"{design}-{seed}.npz").exists():
                fit(design, seed, data, stats, device)


if __name__ == "__main__":
    run()
