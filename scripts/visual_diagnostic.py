"""Learn predictions from rendered boards. The generator alone sees latent roles."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from afterimage.painted_route import glyph_sets

OUT = Path("docs/evidence/visual-diagnostic")
N, TILE = 8, 12
COST = .03


def sprites(dev):
    """Glyph by trim by lamp by H by W by RGB. Last trim is the recorder."""
    glyphs = glyph_sets()[int(dev)]
    tiles = np.full((len(glyphs),4,3,TILE,TILE,3),[21,34,48],dtype=np.uint8)
    for j,color in enumerate([[33,160,212],[226,120,44],[146,96,196],[93,114,126]]):
        tiles[:,j,:,0:2,1:11] = color
        tiles[:,j,:,2:11,[0,11]] = color
    tiles[:,:,:,3:8,1:10] = np.where(glyphs[:,None,None,None,:,None]>0,
                                    [244,228,189],[63,66,61])
    for r,color in enumerate([[46,60,74],[249,78,99],[91,230,148]]):
        tiles[:,:,r,9:12,3:9] = color
    return tiles


def frame(tiles):
    """Convert a batch of nine tiles to 36x36 RGB frames."""
    b = len(tiles)
    return tiles.view(b,3,3,TILE,TILE,3).transpose(2,3).reshape(b,36,36,3)


def patches(rgb):
    return rgb.reshape(-1,3,TILE,3,TILE,3).transpose(2,3).reshape(-1,9,TILE,TILE,3)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        # Shared comparison of RGB columns with the recorded image at the same location.
        self.pixel = nn.Sequential(nn.Linear(18,32), nn.SiLU(), nn.Linear(32,32), nn.SiLU())
        self.local = nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.context = nn.Sequential(nn.Linear(128,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(128,96),nn.SiLU(),nn.Linear(96,2))

    def embed(self,tiles):
        x = (tiles.float()-128)/96
        x = x.reshape(len(x),-1,3,4,12,3).mean(3).transpose(2,3).flatten(3)
        pair = torch.cat([x[:,0:1].expand_as(x[:,1:]),x[:,1:]],-1)
        return self.local(self.pixel(pair).sum(2))

    def predict(self,z):
        def add_pool(x):
            return torch.cat([x,x.sum(1,keepdim=True).expand_as(x)],-1)
        return self.head(add_pool(self.context(add_pool(z))))

    def forward(self,rgb):
        return self.predict(self.embed(patches(rgb)))


class PairPredictor(Predictor):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(64,16)
        self.context = nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,64),nn.SiLU())

    def predict(self,z):
        h = self.project(z)
        a,b = torch.broadcast_tensors(h[:,:,None,:],h[:,None,:,:])
        msg = self.context(torch.cat([a,b,(a-b).abs()],-1)).sum(2)
        return self.head(torch.cat([z,msg],-1))


class SkipPredictor(PairPredictor):
    """Leave coarse RGB evidence available to every comparison."""
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(48+18,48),nn.SiLU(),nn.Linear(48,64),nn.SiLU())

    def embed(self,tiles):
        features = super().embed(tiles)
        coarse = (tiles[:,1:].float().reshape(len(tiles),-1,6,24,3).mean(3)-128)/64
        return torch.cat([features,coarse.flatten(2)],-1)

    def predict(self,z):
        h = self.project(z[...,:64])
        a,b = torch.broadcast_tensors(h[:,:,None,:],h[:,None,:,:])
        diff = (z[:,:,None,64:]-z[:,None,:,64:]).abs()
        msg = self.context(torch.cat([a,b,(a-b).abs(),diff],-1)).sum(2)
        return self.head(torch.cat([z[...,:64],msg],-1))


def sample(bank,rng,b):
    device = bank.device
    def rand(*dims):
        return torch.rand(b,*dims,generator=rng,device=device)
    ids = rand(len(bank)).argsort(1)[:,:8]
    ids[:,1] = ids[:,0]
    trim = torch.cat([(rand(2)*3).long(),torch.arange(3,device=device).repeat(2).expand(b,-1)],1)
    order = rand(8).argsort(1)
    ids,trim = ids.gather(1,order),trim.gather(1,order)
    target = order.argmin(1)
    fault = (rand(1)*7.5).long()
    yes = (order==0) ^ (rand(1)<.5) ^ ((order>=2)&(trim==fault))
    observed = rand(8).argsort(1)<(rand(1)*5).long()
    status = observed.long()*(yes.long()+1)
    base = bank[ids,trim,status]
    panel = bank[ids.gather(1,target[:,None]),3,0]
    return frame(torch.cat([panel,base],1)),target,yes,observed


def train(seed,steps,device,pair=False,skip=False):
    torch.manual_seed(9100+seed)
    rng = torch.Generator(device=device).manual_seed(9200+seed)
    bank = torch.tensor(sprites(False),device=device)
    model = (SkipPredictor() if skip else PairPredictor() if pair else Predictor()).to(device)
    tag = f"skip-{seed}" if skip else f"pair-{seed}" if pair else str(seed)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,fused=device=="cuda")
    trace = []
    for i in range(steps):
        if i==int(.8*steps):
            opt.param_groups[0]["lr"] = .0004
        x,target,yes,opened = sample(bank,rng,192)
        out = model(x)
        loss1 = F.cross_entropy(out[...,0],target)
        bce = F.binary_cross_entropy_with_logits(out[...,1],yes.float(),reduction="none")
        loss2 = (bce*(~opened)).sum()/(~opened).sum()
        opt.zero_grad(set_to_none=True)
        (loss1+loss2).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        trace.append(torch.stack([loss1.detach(),loss2.detach()]))
        if (i+1)%500==0:
            print(seed,i+1,torch.stack(trace[-200:]).mean(0).tolist(),flush=True)
    torch.save(model.cpu().state_dict(),OUT/f"model-{tag}.pt")
    np.save(OUT/f"loss-{tag}.npy",torch.stack(trace).cpu().numpy())


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds",type=int,nargs="+",default=[1,2,3])
    ap.add_argument("--steps",type=int,default=4000)
    ap.add_argument("--pair",action="store_true")
    ap.add_argument("--skip",action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    for s in args.seeds:
        train(s,args.steps,"cuda" if torch.cuda.is_available() else "cpu",args.pair,args.skip)
