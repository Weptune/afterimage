"""Four-bay assembly with two independent covers. Shared chassis, one simultaneous cut.
The action space is nine macro work orders; the saved timeline expands each to operations.
No privileged cover identities or hidden fault states enter the learned policies.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np
from PIL import Image, ImageDraw

HIDES, REVEALS, NEUTRAL = range(3)
EARLY, DEFER, LOCK = range(3)
SEATED, JAMMED, UNREAD = range(3)
SEEN = ((0,0),(1,1),(2,2),(0,2),(2,0),(1,2),(2,1))
OPPOSING = ((0,1),(1,0))
SPLITS = {"train":(80000,200),"val":(81000,48),"test":(82000,72)}
ORDERS = tuple(product(range(3), repeat=2))
RISK = .34
TRAVEL = .55
REGIMES = {
    "default_cam_on": (18.,1.75,2.15,True),
    "cam_off_zerolog": (18.,1.75,2.15,False),
    "high_stakes_ood": (45.,5.,2.15,True),
    "cheap_lock_ood": (18.,2.6,.85,True),
}


@dataclass(frozen=True)
class Kit:
    id: int
    covers: tuple
    centers: tuple
    tint: int


def kits(split):
    start, count = SPLITS[split]
    result = []
    for i in range(count):
        # Balance unseen orientations and reserve half of evaluation for seen layouts.
        covers = SEEN[i % 7] if split == "train" else (OPPOSING[(i//2)%2] if i%2==0 else SEEN[(i//2)%7])
        rng = np.random.default_rng(start+i)
        centers = tuple((x+int(rng.integers(-3,4)),y+int(rng.integers(-3,4)))
                        for x,y in ((24,25),(71,25),(24,72),(71,72)))
        result.append(Kit(start+i,covers,centers,int(rng.integers(-12,13))))
    return result


def render(kit, states, closed):
    """states: -1 empty, 0 seated, 1 jammed. Pixel differences derive solely from rendered hardware."""
    bg = 52+kit.tint
    image = Image.new("RGB",(96,96),(bg,bg+8,bg+13))
    d = ImageDraw.Draw(image)
    for i,((x,y),state) in enumerate(zip(kit.centers,states)):
        d.rounded_rectangle((x-19,y-20,x+19,y+20),radius=4,fill="#88959b",outline="#adb9bb")
        for dx in (-15,15):
            d.ellipse((x+dx-1,y-16,x+dx+1,y-14),fill="#46545b")
        cover = kit.covers[i] if i<2 else NEUTRAL
        shut = i<2 and closed[i]
        d.rounded_rectangle((x-11,y-9,x+11,y+10),radius=3,fill="#2a363b",outline="#d6b671")
        visible = (cover!=REVEALS and not shut) or (cover==NEUTRAL)
        if state>=0 and visible:
            dy = -4*state
            d.polygon([(x-8,y-5+dy),(x+6,y-5),(x+8,y+6),(x-7,y+6+dy)],fill="#d9b56c",outline="#443928")
            d.line((x-6,y+dy,x+6,y),fill="#f8db97",width=2)
        if i<2:
            # The parked hardware has the same material and window as its installed counterpart.
            yy = y if shut else y+14
            h = 9 if shut else 3
            box = (x-12,yy-h,x+12,yy+h)
            if cover==NEUTRAL:
                d.rectangle(box,outline="#76c9ce",width=2)
            else:
                d.rectangle(box,fill="#506371" if cover==HIDES else "#485660",outline="#c2cdd1")
            if cover==REVEALS:
                color = ("#72cf8b" if state==0 else "#f37664") if shut and state>=0 else "#b0a795"
                d.rectangle((x+5,yy-2,x+10,yy+2),fill=color)
    return np.array(image)


def noisy(image, rng):
    return np.clip(image.astype(float)+rng.normal(0,5,image.shape)+rng.uniform(-7,7),0,255).astype(np.uint8)


def recovery_terms(config, closed):
    defect, reopen, _, _ = config
    # Terminal loss for each hidden condition (rows) and recovery action (ship or repair).
    cost = 1.4 + (reopen+.6 if closed else 0)
    return np.array([[0.,cost],[defect,cost]])


def work_losses(channel, config, risk=RISK):
    """Channel shape [cover pose, truth, report]. Joint execution has additive local losses."""
    prior = np.array([1-risk,risk])
    out = []
    for pose in (1,0):
        matrix = channel[pose] if config[3] else np.tile([0.,0.,1.],(2,1))
        post = (prior[:,None]*matrix).T @ recovery_terms(config, pose)
        out.append(post.min(axis=1).sum()+(0 if pose else TRAVEL))
    return np.array(out+[config[2]])


def timeline(order, recovery):
    actions = []
    for bay, choice in enumerate(order):
        actions.append(("seat",bay))
        if choice == LOCK:
            actions.append(("engage detent",bay))
        if choice != DEFER:
            actions.append(("close",bay))
    actions.extend([("seat",2),("seat",3),("restart",None)])
    for bay,(choice,repair) in enumerate(zip(order,recovery)):
        if repair and choice!=DEFER:
            actions.append(("reopen",bay))
        if repair:
            actions.append(("reseat",bay))
        if choice==DEFER or repair:
            actions.append(("close",bay))
    return actions


def execute(order, cfg, truths, reports, predicted, trust_log=False):
    repairs, defects = [], 0
    for i, choice in enumerate(order):
        pose = int(choice!=DEFER)
        posterior = np.array([1-RISK,RISK])
        if cfg[3]:
            posterior = posterior*predicted[i,pose,:,reports[i]]
        repair = choice!=LOCK and not trust_log and (posterior @ recovery_terms(cfg,pose)).argmin()==1
        repairs.append(bool(repair))
        defects += int(choice!=LOCK and truths[i] and not repair)
    reopens = sum(r and a!=DEFER for r,a in zip(repairs,order))
    travel = sum(a==DEFER for a in order)
    locks = sum(a==LOCK for a in order)
    steps = timeline(order,repairs)
    ret = 14-4-1.2-defects*cfg[0]-reopens*(cfg[1]+.6)-sum(repairs)*1.4-locks*cfg[2]-travel*TRAVEL
    return dict(ret=float(ret), defects=defects, reopens=int(reopens), locks=locks, travel=travel,
                repairs=sum(repairs), steps=len(steps)-1), steps


def occlusion_proofs(split):
    comparisons = 0
    for kit in kits(split):
        for pose in product(range(2),repeat=2):
            for bay in (0,1):
                jam = [0]*4
                jam[bay] = 1
                same = np.array_equal(render(kit,[0]*4,pose),render(kit,jam,pose))
                expected = (kit.covers[bay]==HIDES and pose[bay]) or (kit.covers[bay]==REVEALS and not pose[bay])
                if same != bool(expected):
                    raise AssertionError((kit.id,pose,bay))
                comparisons += 1
    return comparisons
