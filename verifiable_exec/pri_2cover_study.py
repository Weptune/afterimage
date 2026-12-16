"""Train on seen combinations, lock files on validation, then run the held-out comparison once."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from verifiable_exec import pri_compositional as bench
from verifiable_exec.pri_baselines_extra import save_json, digest

OUT = Path("docs/evidence/pri-wm")
WEIGHTS = OUT/"two_cover_models"
POSES = list(itertools.product(range(2),repeat=2))
SEEDS = (6111,6112,6113)
POLICIES = ("PRI-WM-2C","PRI-NoCheck-2C","Cond-Neural-VAWM-2C","Verify-and-Log-2C","Recover-Only-2C","Oracle-PRI-2C")
METRICS = ("ret","defects","reopens","locks","travel","repairs","steps","joint_correct")
TRIALS = 8


class ChassisNet(nn.Module):
    """Full-frame shared convolution; the four fixed work stations have registered quadrants."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Sequential(nn.Conv2d(3,12,5,2,2),nn.ReLU(),nn.Conv2d(12,20,3,2,1),nn.ReLU(),
                                     nn.Conv2d(20,24,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d((6,6)))
        size = 24*9
        if kind=="direct":
            self.head = nn.Sequential(nn.Linear(4*size+4,96),nn.ReLU(),nn.Linear(96,9))
        else:
            self.head = nn.Sequential(nn.Linear(size+int(kind=="channel"),64),nn.ReLU(),nn.Linear(64,6 if kind=="channel" else 3))

    def forward(self,x,conditions=None):
        feat = self.encoder(x).unfold(2,3,3).unfold(3,3,3).permute(0,2,3,1,4,5).reshape(len(x),4,-1)
        if self.kind=="direct":
            return self.head(torch.cat([feat.flatten(1),conditions],1))
        if self.kind=="channel":
            pose = F.pad(conditions,(0,2)).unsqueeze(-1)
            return self.head(torch.cat([feat,pose],-1)).reshape(-1,4,2,3)
        return self.head(feat)


def inputs(images):
    return torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255


def fit(net, images, y, rng, extra=None, epochs=20):
    net.train()
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    im = np.asarray(images)
    y = torch.as_tensor(np.array(y))
    cond = None if extra is None else torch.tensor(np.array(extra),dtype=torch.float32)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    for _ in range(epochs):
        for batch in np.array_split(rng.permutation(len(im)),max(1,len(im)//96)):
            pred = net(inputs(im[batch]),None if cond is None else cond[batch])
            loss = F.mse_loss(pred,y[batch].float()) if net.kind=="direct" else F.cross_entropy(pred.reshape(-1,3),y[batch].long().reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return net.eval()


@torch.no_grad()
def read(obs, frames):
    probs = obs(inputs(frames)).softmax(-1).numpy()
    # Observer trained on empty/seated/jammed; unread is derived from confidence.
    v = probs[:,:,1:]
    denom = np.maximum(1e-10,v.sum(-1))
    return np.where((denom>.55)&(v.max(-1)/denom>=.78),v.argmax(-1),bench.UNREAD)


def cond_vec(cfg):
    return [cfg[0]/30,cfg[1]/4,cfg[2]/3,float(cfg[3])]


def train_seed(seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    kits = bench.kits("train")
    images, labels = [],[]
    for kit in kits:
        for _ in range(32):
            state = rng.choice([-1,0,1],4,p=[.14,.43,.43])
            pose = rng.integers(2,size=2)
            images.append(bench.noisy(bench.render(kit,state,pose),rng))
            labels.append(state+1)
    obs = fit(ChassisNet("observer"),images,labels,rng)
    del images, labels
    openings, poses, targets, prices, direct_images, costs = [],[],[],[],[],[]
    for kit in kits:
        # Report targets from balanced matched interventions, with nuisance states mixed across bays.
        counts = np.zeros((4,2,2,3))
        for pose in POSES:
            for _ in range(8):
                base = rng.integers(2,size=4)
                frames = [bench.noisy(bench.render(kit,s,pose),rng) for s in (base,1-base)]
                rep = read(obs,frames)
                target = np.empty((4,2),int)
                for i in range(4):
                    target[i,base[i]],target[i,1-base[i]] = rep[:,i]
                    state = pose[i] if i<2 else 0
                    counts[i,state,0,target[i,0]]+=1
                    counts[i,state,1,target[i,1]]+=1
                openings.append(bench.noisy(bench.render(kit,[-1]*4,(0,0)),rng))
                poses.append(pose)
                targets.append(target)
        channel = (counts+.05)/(counts.sum(-1,keepdims=True)+.15)
        # Strong direct comparator gets the same empirical channels as training targets,
        # including counterfactual costs of every work order and the best recovery decision.
        for _ in range(32):
            cfg = (rng.uniform(8,28),rng.uniform(1.2,3.6),rng.uniform(1.3,2.5),bool(rng.integers(2)))
            losses = [bench.work_losses(channel[i],cfg) for i in range(2)]
            costs.append([losses[0][a]+losses[1][b] for a,b in bench.ORDERS])
            prices.append(cond_vec(cfg))
            direct_images.append(bench.noisy(bench.render(kit,[-1]*4,(0,0)),rng))
    channel_net = fit(ChassisNet("channel"),openings,targets,rng,poses)
    # Pool by bay and true state, collapsing cover pose and hardware.
    onehot = np.eye(3)[np.array(targets)]
    flat = onehot.mean(0)
    direct = fit(ChassisNet("direct"),direct_images,costs,rng,prices)
    WEIGHTS.mkdir(exist_ok=True)
    for name,net in [("observer",obs),("channel",channel_net),("direct",direct)]:
        torch.save(net.state_dict(),WEIGHTS/f"{name}_{seed}.pt")
    np.save(WEIGHTS/f"flat_{seed}.npy",flat)


def ideal(kit):
    channels = np.zeros((4,2,2,3))
    for i in range(4):
        for pose in (0,1):
            blind = i<2 and ((kit.covers[i]==bench.HIDES and pose) or (kit.covers[i]==bench.REVEALS and not pose))
            channels[i,pose] = [[0,0,1],[0,0,1]] if blind else [[1,0,0],[0,1,0]]
    return channels


def frozen(seed):
    result = []
    for kind in ("observer","channel","direct"):
        net = ChassisNet(kind)
        net.load_state_dict(torch.load(WEIGHTS/f"{kind}_{seed}.pt",weights_only=True))
        result.append(net.eval())
    return (*result,np.load(WEIGHTS/f"flat_{seed}.npy"))


@torch.no_grad()
def evaluate(split):
    path = OUT/f"pri_2cover_{split}.json"
    if path.exists():
        raise FileExistsError(path)
    hashes = {p.name:digest(p) for p in sorted(WEIGHTS.iterdir())}
    if split=="test":
        val = json.loads((OUT/"pri_2cover_val.json").read_text())
        assert hashes==val["sha256"] and digest(Path(__file__))==val["runner_sha256"] and digest(Path(bench.__file__))==val["env_sha256"]
    kits = bench.kits(split)
    rows = []
    for si, seed in enumerate(SEEDS):
        obs,net,direct,flat = frozen(seed)
        for ki, kit in enumerate(kits):
            exact = ideal(kit)
            for tr in range(TRIALS):
                rng = np.random.default_rng(kit.id*100+tr)
                opening = bench.noisy(bench.render(kit,[-1]*4,(0,0)),rng)
                # Shared exogenous faults, nuisance conditions and paired camera noise across policies.
                truth = (rng.random(4)<[bench.RISK,bench.RISK,0,0]).astype(int)
                all_pose = torch.tensor(POSES,dtype=torch.float32)
                forecast = net(inputs([opening]*4),all_pose).softmax(-1).numpy()
                channel = np.stack([forecast[0],forecast[-1]],axis=1)
                flat_m = np.repeat(flat[:,None],2,axis=1)
                # Render the physical effects of locking, including on neighbouring reports.
                frames = []
                for order in bench.ORDERS:
                    state = truth.copy()
                    for i,a in enumerate(order):
                        if a==bench.LOCK:
                            state[i]=0
                    frame=bench.render(kit,state,[a!=bench.DEFER for a in order])
                    frames.append(bench.noisy(frame,np.random.default_rng(kit.id*100+tr+9000000)))
                readings = read(obs,frames)
                for ri,(name,cfg) in enumerate(bench.REGIMES.items()):
                    ordinary = tuple(int(bench.work_losses(channel[i],cfg).argmin()) for i in range(2))
                    blind = tuple(int(bench.work_losses(flat_m[i],cfg).argmin()) for i in range(2))
                    choice = int(direct(inputs([opening]),torch.tensor([cond_vec(cfg)],dtype=torch.float32)).argmin())
                    oracle = tuple(int(bench.work_losses(exact[i],cfg).argmin()) for i in range(2))
                    orders = [ordinary,blind,bench.ORDERS[choice],(0,0),(0,0),oracle]
                    for pi,order in enumerate(orders):
                        mat = flat_m if pi==1 else (exact if pi==5 else channel)
                        rep = readings[bench.ORDERS.index(order)].copy()
                        if pi==5:
                            for i in range(2):
                                rep[i] = exact[i,int(order[i]!=bench.DEFER),truth[i] if order[i]!=bench.LOCK else 0].argmax()
                        metrics,_ = bench.execute(order,cfg,truth,rep,mat,trust_log=(pi==3))
                        # Target direction is descriptive for nondefault regimes with different optimal orders.
                        joint = int(order==tuple(bench.DEFER if t==bench.HIDES else bench.EARLY for t in kit.covers))
                        rows.append([si,ki,tr,ri,pi,*order,*[metrics[m] for m in METRICS[:-1]],joint])
        print(split,seed,flush=True)
    save_json(path,dict(split=split,kit_ids=[k.id for k in kits],covers=[k.covers for k in kits],
                        seeds=SEEDS,regimes=list(bench.REGIMES),policies=POLICIES,
                        columns=["seed_idx","kit_idx","trial","regime_idx","policy_idx","order_a","order_b",*METRICS],
                        rows=rows,sha256=hashes,runner_sha256=digest(Path(__file__)),env_sha256=digest(Path(bench.__file__)),
                        pixel_proofs=bench.occlusion_proofs(split)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["train","val","test"])
    stage=p.parse_args().stage
    torch.set_num_threads(3)
    if stage=="train":
        for seed in SEEDS:
            if not (WEIGHTS/f"flat_{seed}.npy").exists():
                train_seed(seed)
                print("trained",seed,flush=True)
    else:
        evaluate(stage)
