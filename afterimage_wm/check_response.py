"""CPU contract checks for the response and the extra loss."""
import torch

from .train_response import build, momentum_loss, ARMS, initial_hash
from .mesh_inputs import scene


def main():
    torch.set_num_threads(2)
    hashes=[]
    for arm in ARMS:
        torch.manual_seed(473)
        model=build(arm)
        hashes.append(initial_hash(model))
        assert sum(p.numel() for p in model.parameters())==5028328
    assert len(set(hashes))==1
    (x,_,_),_=scene("city")
    assert (x[:,23]==1).all()
    x[1,17]=.5
    x[1,20:23]*=2
    pos=torch.tensor([[[0.,0,0],[.46,0,0]]])
    vel=torch.tensor([[[2.,0,0],[0.,0,0]]])
    spin=torch.zeros_like(vel)
    logits=torch.tensor([-4.,3.,-2.,-4.]).expand(1,2,2,4).clone().requires_grad_()
    def run(v=vel,l=logits):
        return model.pair_response(x,pos,v,spin,l,.15)
    pos_delta,dv,dr,dw=run()
    assert dv[0,0,0]<0<dv[0,1,0] and (pos_delta.abs()<=dv.abs()*.15).all()
    assert not dw.any()
    assert not run(-vel)[1].any()
    assert not run(vel*0)[1].any()
    assert run(l=logits-30)[1].abs().max()<1e-8
    assert not torch.equal(run(l=logits.flip(-1))[0],pos_delta)
    dv[0,1,0].backward()
    assert logits.grad.isfinite().all() and logits.grad.abs().max()>0
    spin[:,0,2]=20.
    out=run()
    dp,dv,dr,dw=out
    assert dw.abs().max()>0
    torch.testing.assert_close((dv/x[:,17:18]).sum(1),torch.zeros(1,3))
    assert dv[0,1,1:].norm()<=x[:,18].mean()*dv[0,1,0]+1e-6
    swap=model.pair_response(x.flip(0),pos.flip(1),vel.flip(1),spin.flip(1),logits,.15)
    for u,v in zip(out,swap):
        torch.testing.assert_close(u.flip(1),v)
    truth=torch.zeros(3,8,2,9)
    truth[1,3:,1,3]=1
    assert momentum_loss(truth,truth,x,1.)==0
    pred=truth.clone()
    pred[:,:,1,3:6]+=1
    assert momentum_loss(pred,truth,x,1.)==0
    pred[1,3:,1,3]+=1
    assert momentum_loss(pred,truth,x,1.)>0
    print("Identical initialization, impulse balance, friction, spin, separation, timing, "
          "gradient flow, permutation and reference-branch loss passed")


if __name__=="__main__":
    main()

