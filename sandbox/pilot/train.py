"""Train on whole layouts with disjoint validation. Export pure JS-friendly weights."""
import json
from pathlib import Path
import torch
from torch import nn

torch.manual_seed(9247)
torch.set_num_threads(3)
device = "cuda" if torch.cuda.is_available() else "cpu"
rows = torch.tensor(json.loads(Path("test-output/features.json").read_text()),device=device,dtype=torch.float)
x, y = rows[:,1:33], rows[:,33:]
train, val = rows[:,0] < 160, rows[:,0] >= 160
mu, sd = x[train].mean(0), x[train].std(0).clamp_min(0.001)
x = ((x - mu) / sd).clamp(-5,5)
path_scale = y[train,2:].std(0).clamp_min(0.3)
model = nn.Sequential(nn.Linear(32,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,26)).to(device)
opt = torch.optim.AdamW(model.parameters(),lr=0.003)
loss_fn = nn.BCEWithLogitsLoss()
def loss(pred, truth):
    return loss_fn(pred[:,:2],truth[:,:2]) + 0.2*((pred[:,2:]-truth[:,2:]/path_scale)**2).mean()

best = float("inf")
idx = torch.where(train)[0]
for epoch in range(70):
    for ids in idx[torch.randperm(len(idx),device=device)].split(256):
        opt.zero_grad(set_to_none=True)
        err = loss(model(x[ids]),y[ids])
        err.backward()
        opt.step()
    with torch.no_grad():
        forecast = model(x[val])
        metric = loss(forecast,y[val]).item()
        if metric < best:
            best = metric
            state = {k:v.detach().clone() for k,v in model.state_dict().items()}
            chosen = epoch+1

model.load_state_dict(state)
with torch.no_grad():
    forecast = model(x[val])
    errors = (forecast[:,2:]*path_scale - y[val,2:]).reshape(-1,8,3).norm(dim=2)
    clf = (forecast[:,:2].sigmoid()-y[val,:2]).square().mean(dim=0)
    const = (y[train,:2].mean(dim=0)-y[val,:2]).square().mean(dim=0)
    print(device, 'epoch',chosen,'parameters',sum(p.numel() for p in model.parameters()))
    print('Validation mean trajectory error in m',errors.mean().item(),'final',errors[:,-1].mean().item())
    print('Contact Brier',clf.tolist(),'constant prior',const.tolist())

def values(x):
    return [round(v,7) for v in x.detach().flatten().cpu().tolist()]
weights = dict(mean=values(mu),scale=values(sd),trajectory=values(path_scale),
               layers=[dict(w=values(l.weight),b=values(l.bias)) for l in model if isinstance(l,nn.Linear)])
Path("src/shot-model.json").write_text(json.dumps(weights,separators=(',',':'))+"\n")

