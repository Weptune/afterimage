"""Fit the chance that a forecast is right. python trust.py rows.jsonl [more] --into MODEL.json --out MODEL2.json"""
import argparse, json, numpy as np, torch
from torch import nn
ap = argparse.ArgumentParser(); ap.add_argument('rows', nargs='+'); ap.add_argument('--into'); ap.add_argument('--out')
ap.add_argument('--steps', type=int, default=2500); ap.add_argument('--width', type=int, default=16); a = ap.parse_args()
torch.set_num_threads(1); torch.manual_seed(5)
G = [json.loads(l) for p in a.rows for l in open(p)]
G = [g for g in G if g['rows']]
X = np.concatenate([g['rows'] for g in G]).astype(np.float32); gid = np.concatenate([[i] * len(g['rows']) for i, g in enumerate(G)])
seed = np.array([g['seed'] for g in G])[gid]; y = X[:, -1]; X = X[:, :-1]; va = seed % 5 == 0
mean, std = X[~va].mean(0), X[~va].std(0); std[std < 1e-3] = 1
x, t, q = torch.tensor((X - mean) / std), torch.tensor(y), torch.tensor(gid)
def fit(train, steps, decay=3e-3):
    net = nn.Sequential(nn.Linear(X.shape[1], a.width), nn.Tanh(), nn.Linear(a.width, 1)); opt = torch.optim.AdamW(net.parameters(), 5e-3, weight_decay=decay)
    tx, tt, tq = x[train], t[train], q[train]; pos = torch.nonzero(tt > .5)[:, 0]
    for s in range(steps):
        i = torch.randint(len(tx), (512,)); loss = nn.functional.binary_cross_entropy_with_logits(net(tx[i])[:, 0], tt[i])
        p = pos[torch.randint(len(pos), (512,))]; n = (p + torch.randint(-12, 13, (512,))).clamp(0, len(tx) - 1); ok = (tq[p] == tq[n]) & (tt[n] < .5)
        loss = loss + .5 * nn.functional.softplus(net(tx[n[ok]])[:, 0] - net(tx[p[ok]])[:, 0]).mean()
        for g in opt.param_groups: g['lr'] = 5e-3 * (1 - s / steps)
        opt.zero_grad(); loss.backward(); opt.step()
    return net
def score(p, m):
    ll = -np.mean(y[m] * np.log(p[m] + 1e-6) + (1 - y[m]) * np.log(1 - p[m] + 1e-6)); auc = []; top = []
    for g in np.unique(gid[m]):
        k = gid == g; u, v = p[k][y[k] > .5], p[k][y[k] < .5]
        if len(u) and len(v): auc.append(np.mean((u[:, None] > v) + .5 * (u[:, None] == v))); top.append(y[k][np.argmax(p[k])])
    b = np.clip((p[m] * 5).astype(int), 0, 4); cal = [(round(float(p[m][b == i].mean()), 2), round(float(y[m][b == i].mean()), 2), int((b == i).sum())) for i in range(5) if (b == i).any()]
    return 'log loss %.3f within-goal AUC %.3f top pick %.3f goals %d calibration %s' % (ll, np.mean(auc), np.mean(top), len(auc), cal)
rule = np.where(X[:, 0] > 0, .35 + .6 * X[:, 1], .3 * X[:, 1]) + .05 * np.exp(-3 * X[:, 2])
net = fit(torch.tensor(~va), a.steps)
p = torch.sigmoid(net(x))[:, 0].detach().numpy()
print('rows', len(y), 'pass', round(float(y.mean()), 3)); print('rule ', score(rule, va)); print('model', score(p, va))
if a.out:
    net = fit(torch.ones(len(y), dtype=torch.bool), a.steps); m = json.load(open(a.into))
    m['trust'] = dict(mean=mean.tolist(), std=std.tolist(), layers=[dict(w=[round(float(v), 5) for v in l.weight.detach().flatten()], b=[round(float(v), 5) for v in l.bias.detach()]) for l in (net[0], net[2])])
    json.dump(m, open(a.out, 'w'))
