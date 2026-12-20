"""Single-clip inverse material model. Independent of the simulation backend."""
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"docs/evidence/afterimage-material-context"
CACHE=ROOT/"sandbox/test-output/unfamiliar/material-context-v1"
WEIGHTS=OUT/"encoder.pt"


def features(track,impulse,starts,clips):
    """Project observed displacements into the horizontal push frame, in SI units."""
    axis=impulse/np.linalg.norm(impulse,axis=-1,keepdims=True)
    displacement=clips-starts[:,None]
    forward=(displacement*axis[:,None,None]).sum(-1)
    side=displacement[...,2]*axis[:,None,None,0]-displacement[...,0]*axis[:,None,None,2]
    height=displacement[...,1]
    # Separate drop channel. Horizontal travel helps disambiguate slope and bounce.
    radial=np.hypot(forward[:,:,2],side[:,:,2])
    drop=np.concatenate((height[:,1:5,2],radial[:,1:5],radial[:,1:2]**2),axis=1)
    # Short and long time windows preserve pre-impact slip and later rolling.
    planar=np.stack((forward[:,:,:2],side[:,:,:2],height[:,:,:2]),-1)
    drift=np.diff(planar,axis=1)
    terrain=starts[:,1:,1]-starts[:,:1,1]
    motion=np.concatenate((track.reshape(-1,1),terrain,planar.reshape(len(track),-1),
                           drift[:,[0,1,4]].reshape(len(track),-1),
                           forward[:,:,:2].sum(2)),axis=1)
    return np.ascontiguousarray(np.concatenate((drop,motion),axis=1),dtype=np.float32)


def observation(track,impulse,starts,clip):
    if track not in ("sphere","surface"):
        raise ValueError("Specify which material is unknown")
    u,p,z=[np.asarray(q,dtype=np.float32) for q in (impulse,starts,clip)]
    if (u.shape!=(3,) or p.shape!=(3,3) or z.shape!=(6,3,3)
            or not all(np.isfinite(q).all() for q in (u,p,z))
            or abs(np.linalg.norm(u)-4.4)>.001 or abs(u[1])>1.e-6):
        raise ValueError("Expected a horizontal 4.4 N s demonstration and six three-ball frames")
    return features(np.array([track=="surface"]),u[None],p[None],z[None])


def head(size,width):
    return nn.Sequential(nn.Linear(size,width),nn.SiLU(),nn.Linear(width,width),
                         nn.SiLU(),nn.Linear(width,width//2),nn.SiLU(),nn.Linear(width//2,1))


class MaterialContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(72))
        self.register_buffer("scale",torch.ones(72))
        self.bounce=head(9,64)
        self.slip=head(64,160)

    def forward(self,raw):
        x=((raw-self.center)*self.scale).clamp(-5,5)
        restitution=self.bounce(x[:,:9])
        friction=self.slip(torch.cat([x[:,9:],restitution.detach()],dim=1))
        return torch.cat((friction,restitution),dim=1)*.25+.5


class VariedContext(MaterialContext):
    """Use the entire impact sequence as well when a drop encounters a slope."""
    def __init__(self):
        super().__init__()
        self.bounce=head(72,160)
        self.slip=head(73,192)

    def forward(self,raw):
        x=((raw-self.center)*self.scale).clamp(-5,5)
        restitution=self.bounce(x)
        friction=self.slip(torch.cat((x,restitution.detach()),1))
        return torch.cat((friction,restitution),1)*.25+.5


class ClipEncoder:
    """Warm batch-one inference including host preparation, device I/O and sync."""
    @torch.inference_mode()
    def __init__(self,device="cuda",weights=WEIGHTS):
        self.device=torch.device(device)
        state=torch.load(weights,map_location="cpu",weights_only=True)
        self.net=VariedContext() if state["bounce.0.weight"].shape[1]==72 else MaterialContext()
        self.net.load_state_dict(state)
        self.net=self.net.to(self.device).eval().requires_grad_(False)
        self.buffer=torch.zeros((1,72),device=self.device)
        self.graph=None
        if self.device.type=="cuda":
            with torch.cuda.device(self.device):
                stream=torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(5):
                        self.net(self.buffer)
                    self.graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph,stream=stream):
                        self.result=self.net(self.buffer).clamp(0,1)
                stream.synchronize()

    @torch.inference_mode()
    def estimate(self,track,impulse,starts,clip):
        host=torch.from_numpy(observation(track,impulse,starts,clip))
        if self.graph is None:
            pair=self.net(host.to(self.device)).clamp(0,1)
        else:
            with torch.cuda.device(self.device):
                self.buffer.copy_(host)
                self.graph.replay()
                pair=self.result
        return pair[0].cpu().tolist()



def main():
    """Estimate one tracked clip from a JSON file without initializing a solver."""
    import argparse
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip",type=Path,help="JSON with track, impulse, starts and clip")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--weights",type=Path,default=OUT/"varied"/"encoder.pt")
    args=parser.parse_args()
    data=json.loads(args.clip.read_bytes())
    if set(data)!={"track","impulse","starts","clip"}:
        parser.error("Expected track, impulse, starts and clip only")
    encoder=ClipEncoder(args.device,args.weights)
    mu,e=encoder.estimate(**data)
    print(json.dumps(dict(friction=mu,restitution=e),allow_nan=False))


if __name__=="__main__":
    main()
