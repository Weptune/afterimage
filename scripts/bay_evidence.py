"""One learned inspection in a shuffled array of 4, 8 or 16 door signs."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from afterimage import latch_doors as ld
from scripts.visual_scale_data import OUT

PRICE = .10
SIZES = (4, 8, 16)


def signs(dev, device):
    # Samples at bar centres from the simulator sign material. Fixed colour removes
    # the single-channel shortcut. Each exposure gets independent additive jitter.
    table = []
    for pattern in ld.libraries()[int(dev)]:
        paint = ld._sign_paint(pattern, (230,90,90))
        table.append(np.stack([paint((j+.5)/9) for j in range(9)]))
    return torch.tensor(np.stack(table).reshape(-1,27), device=device, dtype=torch.float32)


def scenes(bank, n, count, rng, paired=False):
    device = bank.device

    def rand(*shape):
        return torch.rand(*shape,generator=rng,device=device)

    ids = rand(count,len(bank)).argsort(1)[:,:n]
    order = rand(count,n).argsort(1)
    jam = order[:,0]
    row = torch.arange(count,device=device)
    target = ids[row,jam]
    # A separate copied sign is always present.
    screen = ids.clone()
    screen[row,order[:,3]] = ids[row,order[:,2]]
    ambiguous = rand(count) < .5
    if paired:
        ambiguous = row < count//2
    screen[row,order[:,1]] = torch.where(ambiguous, target, screen[row,order[:,1]])
    def jitter(symbols):
        return (bank[symbols]+12*(rand(*symbols.shape,27)-.5)-128)/128
    panel, view = jitter(target), jitter(screen)
    if paired:
        # Second possibility exchanges the two actual doors, leaving all
        # displays and their exact jitter fixed. Keep one copy of each clean case.
        twin = ids[ambiguous].clone()
        r = row[ambiguous]
        twin[r,jam[r]] = ids[r,order[r,1]]
        twin[r,order[r,1]] = target[r]
        ids = torch.cat([ids,twin])
        jam = torch.cat([jam,order[r,1]])
        view = torch.cat([view,view[r]])
        panel = torch.cat([panel,panel[r]])
        order = torch.cat([order,order[r]])
    return panel, view, jitter(ids), jam, order[:,:2]


def visual(panel, view, close, query):
    # No unpurchased reference is visible to the networks.
    mask = torch.arange(view.size(1),device=view.device)[None,:] == query[:,None]
    report = torch.where(mask[...,None],close,view)
    return panel, view, report, mask.float().unsqueeze(-1)


class BayNet(nn.Module):
    def __init__(self, difference, value=False, top=False):
        super().__init__()
        self.difference = difference
        self.value = value
        self.top = top
        self.embed = nn.Sequential(nn.Linear(136 if difference else 82,96), nn.SiLU(),
                                   nn.Linear(96,64),nn.SiLU())
        self.score = nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
        if value:
            self.stop = nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self, inputs):
        panel, view, report, mask = inputs
        p = panel[:,None].expand_as(view)
        parts = [p,view,report,mask]
        if self.difference:
            parts.extend([(view-p).abs(),(report-p).abs()])
        z = self.embed(torch.cat(parts,-1))
        total = z.topk(2,dim=1).values.sum(1) if self.top else z.sum(1)
        s = self.score(torch.cat([z,total[:,None].expand_as(z)],-1)).squeeze(-1)
        if self.value:
            return torch.cat([s,self.stop(total)],1)
        return s


def train(seed, difference, device, top=False):
    torch.manual_seed(seed)
    bank = signs(False,device)
    rng = torch.Generator(device=device).manual_seed(6150+seed)
    repair = BayNet(difference,top=top).to(device)
    value = BayNet(difference, True,top).to(device)
    losses = []
    b = 128
    row = torch.arange(b,device=device)
    for net in (repair,value):
        opt = torch.optim.AdamW(net.parameters(),lr=.002,fused=device=="cuda")
        for step in range(1200):
            n = (4,8)[step%2]
            p,v,c,j,_ = scenes(bank,n,b,rng)
            query = torch.randint(n,(b,),device=device,generator=rng)
            stop = torch.full_like(query,-1)
            query = torch.where(torch.rand(b,device=device,generator=rng)<.33,stop,query)
            checked = visual(p,v,c,query)
            if net is repair:
                loss = F.cross_entropy(net(checked),j)
            else:
                with torch.no_grad():
                    reward = (repair(checked).argmax(1)==j).float()
                prediction = net(visual(p,v,c,stop))[row,query]
                loss = F.binary_cross_entropy_with_logits(prediction,reward)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        net.eval()
    return repair,value,torch.stack(losses).cpu().numpy()


@torch.no_grad()
def evaluate(repair,value,dev,n,device):
    rng = torch.Generator(device=device).manual_seed(6190+n)
    p,v,c,j,candidates = scenes(dev,n,4096,rng,paired=True)
    stop = torch.full_like(j,-1)
    benefit = value(visual(p,v,c,stop)).sigmoid()
    benefit[:,:n] -= PRICE
    q = benefit.argmax(1)
    q = torch.where(q==n,stop,q)
    random = torch.randint(n,(len(j),),device=device,generator=rng)
    random[4096:] = random[:2048]
    decisions = {"stop":stop,"learned":q,"random":torch.where(q<0,stop,random),
                 "forced":random,"repeat":q}
    out = dict(jam=j, pair=candidates, query=q, random_query=random, value=benefit)
    for key, action in decisions.items():
        answer = v if key=="repeat" else c
        out[key] = repair(visual(p,v,answer,action)).argmax(1)
    for name in ("query","stop","repeat","value"):
        assert torch.equal(out[name][:2048],out[name][4096:]), name
    return {k:t.cpu().numpy() for k,t in out.items()}


def run():
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = signs(True,device)
    for seed in (1,2,3):
        for diff in (True,False):
            tag = "difference" if diff else "concat"
            name = f"bays-{tag}-{seed}"
            if (OUT/f"{name}.npz").exists():
                continue
            r,q,loss = train(seed,diff,device)
            torch.save((r.state_dict(),q.state_dict()), OUT/f"{name}.pt")
            out = dict(loss=loss)
            for n in SIZES:
                rows = evaluate(r,q,dev,n,device)
                out.update({f"{n}_{k}":v for k,v in rows.items()})
                print(name,n,(rows["learned"]==rows["jam"]).mean(),
                      (rows["query"]>=0).mean(),flush=True)
            np.savez_compressed(OUT/f"{name}.npz",**out)


if __name__ == "__main__":
    run()
