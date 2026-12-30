"""CUDA impulse forecasts for moving spheres on one imported static triangle mesh."""
import ctypes as ct
import numpy as np
import torch

from .fast_surface import kernel, check, P, I, F
from .triangle_contact import tree_data


class CandidateFutures:
    """Persistent BVH on the current CUDA device. Output positions at 12 Hz."""

    def __init__(self, world):
        self.device = torch.device('cuda',torch.cuda.current_device())
        bodies = world['bodies']
        self.moving = [i for i,b in enumerate(bodies) if b['dynamic']]
        if (not 1 <= len(self.moving) <= 512 or self.moving[0] != 0 or world.get('floor')
                or any(world['systems'].values()) or len(bodies) != len(self.moving)+1):
            raise ValueError('Expected 1–512 moving balls and a single static mesh without controllers')
        for i in self.moving:
            b=bodies[i]
            if b['kind']!='Ball' or b.get('asset') or not np.isfinite(b['size'][0]) or b['size'][0]<=0:
                raise ValueError('GPU screening requires moving spheres')
        ground=next(b for b in bodies if not b['dynamic'])
        if ground['kind']!='Mesh' or any(ground['rot']) or ground.get('box'):
            raise ValueError('Bake the static triangle mesh rotation before registration')
        asset=world['meshes'][ground['asset']]
        scale=np.divide(ground['size'],asset['size'])
        vertices=np.asarray(asset['vertices'],np.float32).reshape(-1,3).copy()
        vertices[:]=vertices*scale
        indices=np.asarray(asset['indices'],np.int32).reshape(-1,3)
        self.material=(ground['friction'],ground['bounce'])
        mesh=(torch.from_numpy(vertices),torch.from_numpy(indices.copy()),ground['pos'],*self.material)
        tree,tri=tree_data(mesh)
        self.tree=torch.as_tensor(tree,device=self.device).contiguous()
        self.tri=torch.as_tensor(tri,device=self.device).contiguous()
        # Loading a driver module requires the CUDA context created by the uploads.
        self.driver,self.module,self.fn = kernel(self.device,'candidate_futures.cu','futures',
                                                 prelude='triangle_contact.cu')
        self.bodies=[bodies[i] for i in self.moving]
        self.gravity=world['gravity']

    def parameters(self, reset, program):
        if len(reset)!=len(self.bodies) or (program and len(program['rules'])!=len(reset)):
            raise ValueError('Body count differs from registration')
        rows=np.zeros((len(reset),340),np.float32)
        for i,(state,b) in enumerate(zip(reset,self.bodies)):
            rule=program['rules'][i] if program else b
            if rule['mass']<=0:
                raise ValueError('Nonpositive mass')
            rows[i,:4]=[b['size'][0]/2,1/float(rule['mass']),rule['friction'],rule['bounce']]
            rows[i,4:13]=[*state['pos'],*state['vel'],*state['spin']]
            if program:
                rows[i,14:20]=rule['bias']
                rows[i,20:244]=np.asarray(rule['left']).reshape(16,14).ravel()
                rows[i,244:]=np.asarray(rule['right']).reshape(6,16).ravel()
                rows[i,13]=2 if rows[i,244:].any() else int(rows[i,14:20].any())
        gravity=program['gravity'] if program else self.gravity
        if not np.isfinite(rows).all() or not np.isfinite(gravity):
            raise ValueError('Invalid physical parameters')
        return rows,gravity

    def _inputs(self,reset,plans,seconds,program):
        if torch.cuda.current_device()!=self.device.index:
            raise RuntimeError('Wrong CUDA context for registered BVH')
        batch=len(plans)
        ticks=int(120*seconds)
        if not 0<batch<=16384 or ticks!=120*seconds or ticks%10 or not 10<=ticks<=1200:
            raise ValueError('Expected 1–16384 futures and a 12 Hz horizon up to ten seconds')
        controls=np.full((batch,3,4),-1,np.float32)
        for j,plan in enumerate(plans):
            if not 1<=len(plan)<=3:
                raise ValueError('Expected 1–3 center impulses per plan')
            last=-1
            for k,cmd in enumerate(plan):
                if len(cmd)!=4 or cmd[0]!=int(cmd[0]) or not last<cmd[0]<ticks:
                    raise ValueError('Invalid command or impulse timestamp')
                last=cmd[0]
                controls[j,k]=cmd
        if not np.isfinite(controls).all():
            raise ValueError('Nonfinite impulse')
        params,g=self.parameters(reset,program)
        return params,g,controls,ticks

    def prepare_branches(self,reset,seconds,program=None,*,plans=None):
        """Record one moving background or a separate timeline for each supplied plan."""
        from .shared_futures import prepare
        return prepare(self,reset,seconds,program,plans)

    @torch.inference_mode()
    def simulate(self,reset,plans,seconds,program=None,*,mode='auto',reference=None):
        """Use the legacy warp for small worlds and share larger launch batches.

        mode='dense' forces fresh evaluation. A prepared reference may be used
        for local parameter, reset or impulse changes on this registered mesh.
        """
        if mode not in ('auto','dense','shared','warp'):
            raise ValueError('Unknown forecast mode')
        if mode=='auto':
            if reference is not None:
                mode='shared'
            elif len(self.moving)<=8:
                mode='warp'
            else:
                mode='dense' if len(plans)<=16 else 'shared'
        if mode!='shared' and reference is not None:
            raise ValueError('Only shared mode accepts a reference')
        if mode!='warp':
            from .shared_futures import evaluate
            return evaluate(self,reset,plans,seconds,program,mode,reference)
        n=len(self.moving)
        if n>8:
            raise ValueError('Warp solver supports at most eight moving balls')
        batch=len(plans)
        params,g,controls,ticks=self._inputs(reset,plans,seconds,program)
        x=torch.as_tensor(params,device=self.device)
        u=torch.as_tensor(controls,device=self.device)
        pos=x.new_empty((batch,ticks//10+1,n,3))
        hit=torch.zeros(batch,n,n,device=self.device,dtype=torch.int32)
        args=[P(a.data_ptr()) for a in (x,u,self.tree,self.tri,pos,hit)]
        args.extend(I(v) for v in (n,batch,ticks,len(self.tree)//2,len(self.tri)))
        args.extend(F(v) for v in (g,*self.material))
        ptrs=(P*len(args))(*(ct.addressof(v) for v in args))
        stream=P(torch.cuda.current_stream(self.device).cuda_stream)
        check(self.driver.cuLaunchKernel(self.fn,(batch+3)//4,1,1,32,1,1,0,stream,ptrs,None))
        # The planner uses the same host-side goal evaluator as the native reference.
        positions,events=pos.cpu().numpy(),hit.cpu().numpy()
        if not np.isfinite(positions).all():
            raise FloatingPointError('Unstable GPU proposal')
        contacts=[[] for _ in plans]
        for j,a,b in zip(*np.nonzero(events)):
            contacts[j].append([int(events[j,a,b]),self.moving[a],self.moving[b],1])
        return [dict(frames=p,contacts=sorted(h)) for p,h in zip(positions,contacts)]
