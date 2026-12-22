"""Residual launch generation from the existing transport and update layers."""
import torch
from torch.nn import functional as F

from dataset import prepare_packet, digest


def frozen_digest(net):
    return digest({k:v for k,v in net.state_dict().items() if not k.startswith(('transport.', 'update.'))})


def refine(net, context, anchors):
    """One launch, three axes. The network learns bounded changes to a joint command."""
    b,n,d=anchors.shape
    joint=anchors[:,:,None,:].expand(b,n,d,d)
    axis=torch.eye(d,device=anchors.device).expand(b,n,d,d)
    features=context[:,None].expand(b,n,d,-1)
    z=net.transport(torch.cat((features,joint,axis),-1))
    output=net.update(torch.cat((z,z.mean(2,keepdim=True).expand_as(z)),-1))[...,0]
    shift=.85*output.tanh()
    return anchors + shift*torch.where(shift>=0,1-anchors,1+anchors)


@torch.inference_mode()
def generate_packet(engine,packet):
    world=prepare_packet(packet,engine.device).world
    assert world.stages==1 and packet['basis']==[[1,0,0],[0,1,0],[0,0,1]]
    net=engine.net
    prior=torch.as_tensor(packet['launches'],device=engine.device,dtype=torch.float32)
    assert prior.shape==(96,3) and prior.abs().max()<=1
    context=net.context(world)
    commands=refine(net,context.mean(1).unsqueeze(0),prior.unsqueeze(0))[0]
    coeff=F.pad(commands.unsqueeze(-1),(0,2))
    _,scores=net.predict(world,context,coeff)
    assert commands.abs().max()<=1 and scores.isfinite().all()
    return dict(version=1,verified=False,launches=commands.tolist(),scores=scores.tolist())
