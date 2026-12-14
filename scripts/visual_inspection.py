"""Image-driven inspection and repair, using a supervised parser and frozen outcome models."""
from pathlib import Path
from itertools import permutations
import csv
import gzip
import hashlib
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from afterimage import fourdoor as fd, fourdoor_active as fa
from afterimage.fourdoor_models import Filter, BOXES, crop
from afterimage.splits import allocate
from scripts.active_matched import Planner, SWAPS
from scripts.second_question import ROOT, SOURCE
from scripts.visual_worlds import CACHE, YAWS, trials

VIEWS=ROOT/"visual"
OFFERS=tuple(permutations(range(4),2))


def compress(x):
    # Four horizontal bands across the full width, retaining RGB.
    return (x.float().reshape(len(x),4,12,64,3).mean(2)/255-.4).flatten(1)


def scenes(lay):
    for r in fa.ROUTES:
        yield "route",r,fd.Scene("board",board="route",route=r)
    for k,s in enumerate(SWAPS):
        yield "move",(k,),fd.Scene("board",board="offer",offer=(s,0))
    for a,b in OFFERS:
        yield "offer",(a,b),fd.Scene("board",board="offer",offer=((a,b),1))
    for f in range(4):
        latches=[fd.LATCH_OFF]*4
        latches[f]=fd.LATCH_RED
        yield "fault",(f,),fd.Scene("bays",latch=tuple(latches),spark=f,board="off")


def templates():
    layouts={}
    for i in range(200):
        lay=fd.Layout.from_seed(allocate("active/train",i,stream=3))
        layouts.setdefault(lay.palette,lay)
        if len(layouts)==len(fd.world_gen.WALL_COLORS):
            break
    assert len(layouts)==len(fd.world_gen.WALL_COLORS)
    images,labels={},{}
    for lay in layouts.values():
        for key,target,scene in scenes(lay):
            pose=(*fd.CAMERA,fd.FACING_BAYS if key=="fault" else fd.FACING_BOARD%fd.math.tau)
            images.setdefault(key,[]).append(fd.render(lay,scene,pose))
            labels.setdefault(key,[]).append(target)
    return {k:(compress(torch.from_numpy(np.stack(v))),torch.tensor(labels[k])) for k,v in images.items()}


def network(n):
    return nn.Sequential(nn.Linear(768,96),nn.SiLU(),nn.Linear(96,n))


def parser():
    torch.manual_seed(104)
    nets=nn.ModuleDict()
    audit={}
    for key,(x,y) in templates().items():
        classes=6 if key=="move" else 4
        net=network(classes*y.shape[1])
        opt=torch.optim.Adam(net.parameters(),lr=.004)
        for _ in range(400):
            loss=F.cross_entropy(net(x).reshape(-1,classes),y.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
        pred=net(x).view(len(x),-1,classes).argmax(-1)
        nets[key]=net
        audit[key]=dict(total=len(x),correct=int((pred==y).all(1).sum()))
    print("template fit",audit,flush=True)
    torch.save(nets.state_dict(),VIEWS/"parser.pt")
    (VIEWS/"templates.json").write_text(json.dumps(audit,indent=1))
    return nets.eval()


def planner(seed):
    ag=Planner("learned")
    ag.load_state_dict(torch.load(SOURCE/f"learned-{seed}.pt",weights_only=True,map_location="cpu"))
    return ag.eval().requires_grad_(False)


def visual_filter():
    net=Filter()
    d=torch.load(SOURCE.parent/"f0-filter-i2"/"final.pt",weights_only=True,map_location="cpu")
    net.load_state_dict(d["model"])
    return net.perception.eval().requires_grad_(False)


def plan(pre,nets,agent,variant="supervised",route_net=None):
    """Only frames available before inspecting. Inputs: reference, route, moves, fault, offer."""
    n=len(pre)
    route=(route_net if route_net is not None else nets["route"])(compress(pre[:,1])).reshape(n,4,4)
    r=route.argmax(2)
    if variant=="erase":
        r=torch.arange(4).expand(n,4)
    m=nets["move"](compress(pre[:,2:-2].flatten(0,1))).view(n,-1,6).argmax(2)
    f=nets["fault"](compress(pre[:,-2])).argmax(1)
    offer=nets["offer"](compress(pre[:,-1])).reshape(n,2,4).argmax(2)
    z=route.softmax(-1) if route_net is not None else F.one_hot(r,4).float()
    x=(z,F.one_hot(m,6).float(),F.one_hot(f,4).float(),F.one_hot(offer,4).float(),None,None)
    p=agent(x).softmax(-1)
    value=p.amax(-1).mean(-1)-.1
    act=torch.cat((value,torch.full((n,1),.25)),1).argmax(1)
    return act,p,r,m,f,offer


def match_signs(net,board,photo,reveal):
    def embed(frames,boxes):
        return torch.stack([net.embed(crop(frames,box)) for box in boxes],1)
    ref=embed(board,BOXES["refs"])
    def match(frames,boxes):
        return (embed(frames,boxes) @ ref.transpose(1,2)).argmax(-1)
    return match(photo,[BOXES["photo_sign"]]).flatten(),match(reveal,BOXES["signs"])


def decide(pre,photos,now,nets,agent,signs,variant,route_net=None):
    act,p,r,m,f,offer=plan(pre,nets,agent,variant,route_net)
    i=torch.arange(len(act))
    # Never pass unchosen pictures to the sign reader. Skip receives a blank.
    photo=photos[i,act.clamp_max(1)].clone()
    photo[act==2]=0
    k,reveal=match_signs(signs,pre[:,0],photo,now)
    guess=p[i,act.clamp_max(1),k].argmax(1)
    guess[act==2]=0
    send=(reveal==guess[:,None]).long().argmax(1)
    return [x.numpy() for x in (act,send,r,m,f,offer,k,reveal,guess)]


def evaluate(worlds,cases,nets,agent,signs,variant,route_net=None):
    results=[]
    for batch in zip(*(z.split(128) for z in worlds)):
        results.append(decide(*batch,nets,agent,signs,variant,route_net))
    predictions=map(np.concatenate,zip(*results))
    for i,(c,row) in enumerate(zip(cases,zip(*predictions),strict=True)):
        act,send,r,m,f,offer,k,reveal,guess=row
        chosen=None if act==2 else c.offer[act]
        hit=chosen is not None and fa.role(c.route,c.fault,chosen)=="opposite"
        yield dict(index=i,case=c.id,choice=int(act),send=int(send),prediction=int(guess),
                   route="".join(map(str,r)),moves="".join(map(str,m)),fault=int(f),
                   offer="".join(map(str,offer)),photo=int(k) if act!=2 else -1,
                   reveal="".join(map(str,reveal)),informative=int(hit),success=int(send==c.repair_bay),
                   route_ok=int(tuple(r)==c.route0),moves_ok=int(tuple(SWAPS[j] for j in m)==c.swaps),
                   fault_ok=int(f==c.fault),offer_ok=int(tuple(offer)==c.offer),
                   photo_ok=int(chosen is not None and k==c.at_fault[chosen]),
                   reveal_ok=int(tuple(reveal)==c.now))


def summarize(rows):
    assert len(rows)==1440 and [r["index"] for r in rows]==list(range(1440))
    d={key:sum(r[key] for r in rows) for key in ("informative","success","route_ok","moves_ok",
                                                  "fault_ok","offer_ok","photo_ok","reveal_ok")}
    for key in ("informative","success"):
        d["both_"+key]=sum(a[key]*b[key] for a,b in zip(rows[::2],rows[1::2]))
    d["both_complete"]=sum(a["informative"]*b["informative"]*a["success"]*b["success"]
                            for a,b in zip(rows[::2],rows[1::2]))
    d["buys"]=sum(r["choice"]!=2 for r in rows)
    d["net"]=(10*d["success"]-d["buys"])/(10*len(rows))
    return d


def save(rows,name):
    path=VIEWS/(name+".csv.gz")
    with gzip.open(path,"wt",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    d=summarize(rows)
    print(name,d["both_informative"],d["both_complete"],round(d["net"],4),flush=True)
    return dict(**d,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def load_view(yaw):
    with np.load(CACHE/f"view{yaw}.npz") as data:
        return [torch.from_numpy(data[key]) for key in ("pre","photos","now")]


def run():
    torch.set_num_threads(1)
    VIEWS.mkdir(exist_ok=True,parents=True)
    nets=parser()
    signs=visual_filter()
    cases=[c for _,pair in trials() for c in pair]
    record={}
    with torch.inference_mode():
        for yaw in YAWS:
            data=load_view(yaw)
            for seed in range(1,6):
                model=planner(seed)
                for mode in ("supervised","erase"):
                    name=f"{mode}-s{seed}-yaw{yaw}"
                    record[name]=save(list(evaluate(data,cases,nets,model,signs,mode)),name)
    (VIEWS/"results.json").write_text(json.dumps(record,indent=1)+"\n")


if __name__=="__main__":
    run()
