"""Progressively verify a GPU ordering without re-running any verified action."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from future_menus import evaluate,native
from gpu_planner import priority


@dataclass
class Recommendation:
    checked: int
    total: int
    winners: list
    elapsed_ms: float

    @property
    def exhaustive(self):
        return self.checked==self.total


def refine(planner, token, plans=None, budgets=(24,48,96,256)):
    """Yield native winners as the budget grows. Stop consuming to stop spending.

    The final result equals exhaustive calibrated physics when the last budget
    covers the whole menu. The caller owns the planner and demonstration token.
    """
    if not budgets or budgets[0]<12 or any(a>=b for a,b in zip(budgets,budgets[1:])):
        raise ValueError('Expected increasing verification counts starting at twelve or higher')
    start=perf_counter()
    with planner.lock:
        first=planner.search_prepared(token,plans,budgets[0])
        if budgets[-1]>len(first.plans):
            raise ValueError('Verification budget exceeds menu')
        order=priority(first.proposed_costs)
        saved={int(i):path for i,path in zip(first.verified,first.paths,strict=True)}
        packet=planner._row['packet']
    elapsed=1000*(perf_counter()-start)
    for budget in budgets:
        start=perf_counter()
        with planner.lock:
            if token is not planner._active:
                raise RuntimeError('Scene or demonstrations changed during verification')
            extra=[int(i) for i in order[len(saved):budget]]
            if extra:
                paths=native(planner,[first.plans[i] for i in extra],planner._program)
                saved.update(zip(extra,paths,strict=True))
            # Preserve the native tie-break even as screening order changes.
            ids=sorted(saved)
            costs=evaluate(packet,[saved[i] for i in ids],planner.gpu.moving)
            winners=[]
            for g,index in enumerate(np.argmin(costs,axis=1)):
                i=ids[index]
                winners.append(dict(index=i,plan=first.plans[i],trajectory=saved[i],cost=float(costs[g,index])))
        elapsed+=1000*(perf_counter()-start)
        yield Recommendation(len(ids),len(first.plans),winners,elapsed)
