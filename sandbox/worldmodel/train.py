"""Fit the contact network. One process, one thread, resumable.
python train.py OUT shard [shard ...] --minutes 9 --width 40"""
import argparse, base64, glob, json, math, os, time
import numpy as np, torch
from torch import nn

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('shards', nargs='+')
ap.add_argument('--minutes', type=float, default=9); ap.add_argument('--width', type=int, default=40)
ap.add_argument('--epochs', type=float, default=12); ap.add_argument('--lr', type=float, default=2e-3)
ap.add_argument('--seed', type=int, default=7); ap.add_argument('--init')
a = ap.parse_args()
torch.set_num_threads(1); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
F, OUT = 60, 11

def load(paths):
    E, B, base = [], [], 0
    for p in paths:
        i = json.load(open(p + '.json'))
        e = np.fromfile(p + '.edges', np.float32).reshape(-1, i['edge']); b = np.fromfile(p + '.bodies', np.float32).reshape(-1, i['body'])
        e[:, -4] += base; e[:, -3] = np.where(e[:, -3] >= 0, e[:, -3] + base, -1); base += len(b)
        E.append(e); B.append(b)
    return np.concatenate(E), np.concatenate(B)

paths = sorted({p[:-5] for s in a.shards for p in glob.glob(s + '*.json')})
E, B = load(paths)
# Rows of one step are contiguous. Connected bodies stay together: split on steps.
ia, ib = E[:, -4].astype(np.int64), E[:, -3].astype(np.int64)
low = np.minimum(ia, np.where(ib >= 0, ib, ia))
# A step ends where every later edge refers only to later bodies.
high = np.maximum.accumulate(np.maximum(ia, ib)); nxt = np.append(np.minimum.accumulate(low[::-1])[::-1][1:], len(B))
ends = np.flatnonzero(nxt > high) + 1; starts = np.concatenate([[0], ends[:-1]])
world = B[ia[starts], 12].astype(np.int64)
val = world % 10 == 0
print('edges', len(E), 'bodies', len(B), 'groups', len(starts), 'validation', int(val.sum()), flush=True)
mean = E[:, :F].mean(0); std = E[:, :F].std(0); std[std < .05] = 1.0

class Net(nn.Module):
    def __init__(s, w):
        super().__init__(); s.l = nn.ModuleList([nn.Linear(F, w), nn.Linear(w, w), nn.Linear(w, OUT)])
        nn.init.zeros_(s.l[2].weight); nn.init.zeros_(s.l[2].bias); s.l[2].bias.data[9:] = -2
    def forward(s, x):
        x = nn.functional.leaky_relu(s.l[0](x), .05); x = nn.functional.leaky_relu(s.l[1](x), .05); return s.l[2](x)

ckpt = a.out + '.pt'; net = Net(a.width); step = 0
if os.path.exists(ckpt):
    c = torch.load(ckpt, weights_only=False); net.load_state_dict(c['net']); step = c['step']; mean, std = c['mean'], c['std']
elif a.init:
    c = torch.load(a.init, weights_only=False); net.load_state_dict(c['net']); mean, std = c['mean'], c['std']
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
if os.path.exists(ckpt): opt.load_state_dict(c['opt'])
M, D = torch.tensor(mean), torch.tensor(std)

def batch(groups):
    rows = np.concatenate([np.arange(starts[g], ends[g]) for g in groups]); e = E[rows]
    ids, inv = np.unique(np.concatenate([ia[rows], ib[rows][ib[rows] >= 0]]), return_inverse=True)
    j = np.full(len(rows), -1); j[ib[rows] >= 0] = inv[len(rows):]
    return torch.tensor(e), torch.tensor(inv[:len(rows)]), torch.tensor(j), torch.tensor(B[ids])

def losses(e, i, j, b, parts=False):
    o = net(((e[:, :F] - M) / D).clamp(-6, 6)); k = F
    n, t = e[:, k:k+3], e[:, k+3:k+6]; u = torch.cross(n, t, dim=1); ms, R = e[:, k+6:k+7], e[:, k+7:k+8]
    ra, rb, im = e[:, k+8:k+11], e[:, k+11:k+14], e[:, k+14:k+16]
    Ka, Kb = e[:, k+16:k+25].view(-1, 3, 3), e[:, k+25:k+34].view(-1, 3, 3)
    # k+16..k+34 hold the tensors; the last four columns are indices and scale.
    world = lambda c: n * c[:, 0:1] + t * c[:, 1:2] + u * c[:, 2:3]
    J, T, X = ms * world(o[:, 0:3]), ms * R * world(o[:, 3:6]), ms * world(o[:, 6:9]) / 30
    N = len(b); dv, dw, dx = (torch.zeros(N, 3) for _ in range(3)); sv, sw = torch.zeros(N), torch.zeros(N)
    lv, lw = o[:, 9].clamp(-7, 1).exp(), o[:, 10].clamp(-7, 1).exp()
    for idx, sign, arm, K, m in ((i, 1, ra, Ka, im[:, 0:1]), (j, -1, rb, Kb, im[:, 1:2])):
        on = idx >= 0; q = idx[on]; s = sign
        dv = dv.index_add(0, q, s * (m * J)[on]); dx = dx.index_add(0, q, s * (m * X)[on])
        tw = torch.cross(arm, J, dim=1) + T
        dw = dw.index_add(0, q, s * torch.einsum('nab,nb->na', K, tw)[on])
        kk = K.diagonal(dim1=1, dim2=2).mean(1)
        sv = sv.index_add(0, q, ((m * ms)[:, 0] * lv)[on] ** 2); sw = sw.index_add(0, q, ((ms * R)[:, 0] * kk * lw)[on] ** 2)
    S = b[:, 9:10]; free = (b[:, 10] == 0).float(); rad = b[:, 11:12]
    ev, ew, ex = (dv - b[:, 0:3]) / S, (dw - b[:, 3:6]) * rad / S, (dx - b[:, 6:9]) * 30 / S
    h = lambda r: (torch.sqrt(1 + (r ** 2).sum(1) / .01) - 1) * .1
    fit = (h(ev) * free).mean() + .5 * h(ew).mean() + .7 * (h(ex) * free).mean()
    nll = lambda r, s2, w: ((r.detach() ** 2).sum(1) / (2 * s2) + 1.5 * torch.log(s2))
    v2 = sv / S[:, 0] ** 2 + 1e-5; w2 = sw * (rad / S)[:, 0] ** 2 + 1e-5
    spread = (nll(ev, v2, 0).clamp(max=60) * free).mean() + nll(ew, w2, 0).clamp(max=60).mean()
    if not parts: return fit + .02 * spread
    z = lambda r: float((r.pow(2).sum(1).sqrt() * free).mean())
    return np.array([float(fit), z(ev), float(ew.pow(2).sum(1).sqrt().mean()), z(ex),
        z(b[:, 0:3] / S), float((b[:, 3:6] * rad / S).pow(2).sum(1).sqrt().mean()), z(b[:, 6:9] * 30 / S),
        float((((ev ** 2).sum(1) / 3 / v2) * free).sum() / free.sum()), float(((ew ** 2).sum(1) / 3 / w2).mean())])

def export():
    layers = []
    for l in net.l:
        w = l.weight.detach().numpy(); s = float(np.abs(w).max() / 32767) or 1.0
        layers.append(dict(n=w.shape[1], m=w.shape[0], scale=s, w=base64.b64encode(np.round(w / s).astype('<i2').tobytes()).decode(), b=[float(x) for x in l.bias.detach()]))
    json.dump(dict(format='afterimage-contact-model', version=1, mean=[float(x) for x in mean], std=[float(x) for x in std], out=[1.0] * OUT, spread=1.0, layers=layers), open(a.out + '.json', 'w'))

tr, va = np.flatnonzero(~val), np.flatnonzero(val); size = 768
total = int(a.epochs * len(tr) / size); t0 = time.time()
va = rng.permutation(va)[:12000]
def check():
    with torch.no_grad(): return np.mean([losses(*batch(va[k:k+2000]), parts=True) for k in range(0, len(va), 2000)], 0)
while step < total and time.time() - t0 < a.minutes * 60:
    for g in opt.param_groups: g['lr'] = a.lr * min(1, (step + 1) / 200) * (.03 + .97 * .5 * (1 + math.cos(math.pi * step / total)))
    loss = losses(*batch(np.sort(rng.choice(tr, size)))); opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); step += 1
    if step % 1000 == 0:
        print(step, total, '%.0fs' % (time.time() - t0), 'fit/v/w/x | without net v/w/x | z2', np.round(check(), 3), flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step, mean=mean, std=std), ckpt); export()
print('final' if step >= total else 'paused', step, total, np.round(check(), 3), flush=True)
torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step, mean=mean, std=std), ckpt); export()
