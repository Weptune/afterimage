"""Fixed 72 × 16 input schema for three demonstrations and one candidate impulse."""
import numpy as np
import torch
from torch.nn import functional as F

from .build_hidden import PUBLIC
from .hidden_physics import DT, FRAMES
from .profile_scale import FEATURES, TOKENS

XY_SCALE = 4.
QUERY = 66


def template(d,observed):
    """All positions relative to a visible reset. No goal, family or target fields."""
    if set(d)!=set(PUBLIC):
        raise ValueError("Tokenizer accepts public inputs only")
    n = len(observed)
    b,s,a,demo,commands = (d[k] for k in PUBLIC)
    if (b.shape!=(n,8,11) or demo.shape!=b.shape or s.shape!=(n,13)
            or a.ndim!=3 or a.shape[0]!=n or a.shape[1]<1 or a.shape[2]!=2
            or commands.shape!=(n,3,2) or observed.shape!=(n,3,FRAMES,2)):
        raise ValueError("Wrong input dimensions")
    if any(not np.isfinite(x).all() for x in (*d.values(),observed)):
        raise ValueError("Nonfinite observation")
    if (s[:,0].any() or s[:,2:].any() or (s[:,1]!=1).any() or b[:,5:].any()
            or not np.array_equal(b[:,1:],demo[:,1:]) or not np.array_equal(b[:,0,2:],demo[:,0,2:])):
        raise ValueError("Unexpected private scene data or apparatus change")
    x = np.zeros((n,TOKENS,FEATURES),np.float32)
    x[:,:60,0] = 1
    x[:,60:65,1] = 1
    x[:,65,2] = 1
    x[:,QUERY,3] = 1
    x[:,67:,4] = 1
    trial = x[:,:60].reshape(n,3,FRAMES,FEATURES)
    offset = observed-demo[:,None,None,0,:2]
    trial[...,5:7] = offset
    trial[...,7:9] = np.diff(offset,axis=2,prepend=np.zeros((n,3,1,2)))/(DT*3)
    trial[...,9:11] = commands[:,:,None]/3
    trial[...,11] = np.arange(1,FRAMES+1)*DT
    trial[...,12] = np.arange(3)[None,:,None]/2
    body = x[:,60:65]
    body[...,5:7] = b[:,:5,:2]-b[:,0:1,:2]
    body[...,7:9] = b[:,:5,6:8]
    body[:,0,9] = 1
    x[:,65,5:7] = demo[:,0,:2]-b[:,0,:2]
    x[:,67:,11] = np.arange(1,6)/5
    return x


class Tokens:
    """Store one scene template per row and expand only the requested shots."""
    def __init__(self,d,observed,device):
        self.base = torch.as_tensor(template(d,observed),device=device)
        self.commands = torch.as_tensor(d["actions"]/3,dtype=torch.float32,device=device)
        self.start = torch.as_tensor(d["bodies"][:,0,:2],dtype=torch.float32,device=device)

    def get(self,rows,shots):
        x = self.base.index_select(0,rows)
        x[:,QUERY,9:11] = self.commands[rows,shots]
        return x

    def labels(self,xy):
        if xy.shape!=(*self.commands.shape[:2],FRAMES,2) or not np.isfinite(xy).all():
            raise ValueError("Invalid XY supervision")
        y = torch.as_tensor(xy,dtype=torch.float32,device=self.base.device)
        return (y-self.start[:,None,None])*XY_SCALE

    def restore(self,pred,rows):
        return pred.float()/XY_SCALE+self.start.index_select(0,rows)[:,None]


def trajectory_loss(pred,target):
    return F.smooth_l1_loss(pred.float(),target.float(),beta=.10)


@torch.inference_mode()
def forecast(net,tokens,batch=128):
    """Forward-only FP32 scoring. Candidate order matches the simulator exactly."""
    if net.training:
        raise ValueError("Set evaluation mode before scoring")
    n,a = tokens.commands.shape[:2]
    output = []
    for part in torch.arange(n*a,device=tokens.base.device).split(batch):
        rows,shots = part//a,part%a
        output.append(tokens.restore(net(tokens.get(rows,shots)),rows))
    result = torch.cat(output).reshape(n,a,FRAMES,2).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite forecast")
    return result
