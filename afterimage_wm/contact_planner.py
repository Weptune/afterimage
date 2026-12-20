"""Optional planning with a cheap first pass and a full mesh-aware fallback."""
import numpy as np
import torch

from .chain_planner import ChainPlanner
from .multibody import validate
from .triangle_contact import TriangleContact, ContactSession


class ContactPlanner:
    """Use the same action menu for the planar pass and the contact fallback.

    Pass a frozen model for the learned restitution path or None for the
    geometry-only control. Call refine only on failure of the first pass.
    """
    def __init__(self,model,mesh,menu):
        self.coarse = ChainPlanner(None,mesh,menu,"planar")
        self.menu = self.coarse.menu
        self.model = model
        self.session = None
        self.replace_scene(mesh)

    def replace_scene(self,mesh):
        self.coarse.replace_scene(mesh)
        self.mesh = mesh
        self.installed = False

    def rank(self,public,goal):
        return self.coarse.rank(public,goal)

    @torch.inference_mode()
    def endpoints(self,public,ids=None):
        x,g,floor = validate(public)
        if floor:
            raise ValueError("Supply static triangles for all surfaces")
        device = self.menu.device
        x,g = x.to(device).contiguous(),g.to(device).contiguous()
        menu = self.menu if ids is None else self.menu.index_select(0,torch.as_tensor(ids,device=device))
        count,n = len(menu),len(x)
        u = x.new_zeros((8,count,n,3))
        u[:,:,0] = menu.transpose(0,1)
        initial = x[None,:,:13].expand(count,-1,-1).contiguous()
        if self.model is None:
            if self.session is None:
                self.session = TriangleContact(device)
            if not self.installed:
                self.session.install(self.mesh)
                self.installed = True
            result,_ = self.session.step(x,g,initial,u,ticks=144)
        else:
            if self.session is None:
                self.session = ContactSession(self.model,self.mesh,batch=count)
            elif not self.installed:
                self.session.replace_scene(self.mesh)
            self.installed = True
            result = initial
            # Single large batch with changing body counts. Avoid capturing
            # a different full-menu graph the first time each size misses.
            with torch.autocast("cuda",dtype=torch.float16):
                for step in range(8):
                    result,_,_ = self.session.transition(x,g,result,u[step])
        return result[:,:,:3].cpu()

    def refine(self,public,goal,attempted,shortlist=None):
        """Rank a shortlist or the entire menu, excluding already tried actions."""
        endpoints = self.endpoints(public,shortlist)
        if not torch.isfinite(endpoints).all():
            raise ValueError("Nonfinite contact forecast")
        errors = np.linalg.norm(endpoints[:,goal["body"]].numpy()-np.asarray(goal["center"]),axis=1)
        used = set(attempted)
        ids = np.argsort(errors,kind="stable")
        if shortlist is not None:
            ids = np.asarray(shortlist)[ids]
        return list(attempted)+[i for i in ids.tolist() if i not in used]


    def proposals(self,public,goal,*,first=4,shortlist=128,budget=64):
        """Yield disjoint batches of action IDs. Stop on the first verified goal.

        A caller consumes the next batch only when all prior candidates fail.
        No trajectory, action labels or intermediate targets enter the ranking.
        """
        if not 1<=first<=budget<=len(self.menu) or shortlist<0:
            raise ValueError("Invalid proposal budget")
        order = self.rank(public,goal)
        tried = order[:first]
        yield tried.copy()
        if len(tried)==budget:
            return
        if shortlist:
            prefix = self.refine(public,goal,tried,order[first:first+shortlist])
            choices = prefix[first:first+min(4,budget-first)]
            tried.extend(choices)
            yield choices
        if len(tried)<budget:
            yield self.refine(public,goal,tried)[len(tried):budget]
