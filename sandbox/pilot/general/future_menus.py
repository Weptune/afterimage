"""Public action menus and common scoring for GPU screening and native search."""
import numpy as np
from protocol import seed
from objectives import trajectory_costs
from external_sources import ROOT

OUT=ROOT/'batched-futures'
COUNT=256


def expand(packet, key, count=COUNT):
    """Keep the given proposals first. Additional impulses use the external test distribution."""
    proposals=list(packet['candidates'])
    if len(proposals)>count:
        raise ValueError('Count is smaller than the initial menu')
    a,b=np.array(packet['observations'][0]['frames'][0])[:2,:3]
    heading=np.arctan2(b[2]-a[2],b[0]-a[0])
    rng=np.random.default_rng(seed('gpu-menu-v1/'+key))
    for j in range(len(proposals),count):
        angle=heading+1.15*(rng.random()-.5)
        speed=rng.uniform(1.4,4.3)
        up=rng.uniform(1.5,2.5) if j%3==1 else .35*rng.random()
        plan=[[0,float(speed*np.cos(angle)),up,float(speed*np.sin(angle))]]
        if j%2:
            plan.append([60,rng.uniform(-1.3,1.3),rng.random(),rng.uniform(-1.3,1.3)])
        proposals.append(plan)
    return proposals


def menu(row):
    from protocol import digest
    # Identical actions for twins. No hidden settings or target outcomes enter this seed.
    p=row['packet']
    return expand(p,digest(p['candidates']))


def evaluate(packet, paths, moving):
    return trajectory_costs(dict(engine='rapier'),
        dict(seconds=packet['seconds'],demos=packet['observations'],tests=paths),
        packet['goals'],moving)


def submit_native(pool, plans, program):
    """Only the caller holding the planner lock may submit a group of jobs."""
    n=len(pool.processes)
    jobs=[pool.pool.submit(pool.request,proc,plans[i::n],program)
          for i,proc in enumerate(pool.processes) if i<len(plans)]
    return n,len(plans),jobs


def collect(group):
    n,count,jobs=group
    out=[None]*count
    for i,job in enumerate(jobs):
        out[i::n]=job.result()
    return out


def native(pool, plans, program):
    """Distribute even a partial last batch over the original worker pool."""
    return collect(submit_native(pool, plans, program))
