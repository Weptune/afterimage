"""Batched CUDA proposals, followed by independent cached Rapier verification."""
from dataclasses import dataclass
from threading import RLock
from time import perf_counter
import numpy as np
import torch

from adaptive_budget import calibrations
from baselines import calibrate
from future_menus import menu, evaluate, native, submit_native, collect
from scene_cache import CachedPlanner
from afterimage_wm.candidate_futures import CandidateFutures


def priority(costs, protected=12):
    """One vote per goal per rank. Exact ties retain original proposal order."""
    if not 0<=protected<=costs.shape[1] or not len(costs) or not np.isfinite(costs).all():
        raise ValueError('Invalid candidate scores')
    ranked=np.argsort(costs,axis=1,kind='stable').T
    return np.array(list(dict.fromkeys([*range(protected),*ranked.ravel().tolist()])),dtype=int)


@dataclass
class Result:
    plans: list
    verified: np.ndarray
    costs: np.ndarray
    paths: list
    proposed_costs: np.ndarray
    previews: list
    method: str
    timing: dict

    @property
    def selected(self):
        return self.verified[self.costs.argmin(1)]

    def best(self,goal_index=0):
        local=int(self.costs[goal_index].argmin())
        index=int(self.verified[local])
        return dict(index=index,plan=self.plans[index],trajectory=self.paths[local],
                    cost=float(self.costs[goal_index,local]))


class GPUPlanner(CachedPlanner):
    """The CUDA solver only orders a menu. Every returned winner comes from Rapier.

    Same public impulse packet as CachedPlanner. search() runs calibration, screening
    and verification. For repeated searches on one reset, call prepare() once then
    search_prepared() with its token. Re-register after scene edits.
    """
    def __init__(self, workers=3):
        super().__init__(workers)
        self.lock=RLock()
        self._active=None
        self.gpu=None

    def register(self, world):
        with self.lock:
            self._active=None
            self.gpu=None
            stats=super().register(world)
            t=perf_counter()
            self.gpu=CandidateFutures(self._scene)
            torch.cuda.synchronize()
            stats['gpu']=1000*(perf_counter()-t)
            return stats

    def close(self):
        self.gpu=None
        self._active=None
        super().close()

    def rank(self,row,policy='hybrid'):
        # The inherited 12-plan API also changes the engine's reset.
        with self.lock:
            self._active=None
            return super().rank(row,policy)

    @torch.inference_mode()
    def prepare(self,row):
        with self.lock:
            self._active=None
            if self.gpu is None:
                raise RuntimeError('Register a supported scene first')
            from copy import deepcopy
            row=deepcopy(row)
            packet=row['packet']
            if packet['mode']!='impulse' or len(packet['candidates'])<12:
                raise ValueError('Expected an impulse packet with at least twelve seed plans')
            if not packet['goals'] or len(packet['observations'])!=2:
                raise ValueError('Expected goals and two demonstrations')
            if any(any(g[k]!=packet['goals'][0][k] for k in ('a','b','radius')) for g in packet['goals']):
                raise ValueError('The shared objective evaluator requires the same anchors across goals')
            # The frozen calibrator validates a 12-plan packet. It only fits the demos.
            base=dict(row,packet=dict(packet,candidates=packet['candidates'][:12]))
            self.profile=[]
            programs,losses,replays,_=calibrate(self.engine,self._scene,base,workers=self)
            method=calibrations(losses,replays).first
            self._program=programs[method]
            self._method=method
            self._row=row
            self._active=object()
            return self._active

    @torch.inference_mode()
    def search_prepared(self, token, plans=None, budget=24, protect=True, goal_indices=None):
        with self.lock:
            if token is None or token is not self._active:
                raise RuntimeError('Missing or stale demonstration reset')
            t=perf_counter()
            packet=self._row['packet']
            if goal_indices is not None:
                chosen=[packet['goals'][i] for i in goal_indices]
                if not chosen:
                    raise ValueError('Select at least one objective')
                packet=dict(packet,goals=chosen)
            if plans is None:
                plans=menu(self._row) if len(packet['candidates'])==12 else packet['candidates']
            keep=12 if protect else 0
            if not isinstance(budget,int) or not max(keep,1)<=budget<=len(plans):
                raise ValueError('Invalid verification budget')
            if keep and plans[:keep]!=packet['candidates'][:keep]:
                raise ValueError('Protected proposals must retain the original twelve actions')
            self.profile=[]
            moving=self.gpu.moving
            reset=[self.engine.world['bodies'][i] for i in moving]
            # These seed actions are guaranteed slots, independent of the GPU.
            # Join all worker reads before reusing the synchronous pipes, even
            # when GPU simulation or ranking raises.
            pending=submit_native(self,plans[:keep],self._program)
            begin=perf_counter()
            try:
                previews=self.gpu.simulate(reset,plans,packet['seconds'],self._program)
                simulated=perf_counter()
                predicted=evaluate(packet,previews,moving)
                selected=np.sort(priority(predicted,keep)[:budget])
                ranked=perf_counter()
            finally:
                paths=collect(pending)
            joined=perf_counter()
            paths.extend(native(self,[plans[i] for i in selected[keep:]],self._program))
            costs=evaluate(packet,paths,moving)
            end=perf_counter()
            timing=dict(generation=1000*(begin-t),simulation=1000*(simulated-begin),
                        ranking=1000*(ranked-simulated),seedWait=1000*(joined-ranked),
                        verification=1000*(end-ranked),
                        prepared=1000*(end-t))
            return Result(plans,selected,costs,paths,predicted,previews,self._method,timing)

    def search(self,row,plans=None,budget=24,protect=True,goal_indices=None):
        with self.lock:
            start=perf_counter()
            token=self.prepare(row)
            ready=perf_counter()
            result=self.search_prepared(token,plans,budget,protect,goal_indices)
            result.timing.update(calibration=1000*(ready-start),total=1000*(perf_counter()-start))
            return result
