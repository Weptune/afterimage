"""Frozen simulation budgeting for a single goal or a shared batch of goals.

Scores are negative costs, shaped [goals, actions]. Only the callback can spend
another menu. No objective labels, simulator identities or benchmark metadata.
"""
from dataclasses import dataclass
import numpy as np

ARMS=('nominal','analytic','frozen')
POLICIES=('hybrid','two','certified','adaptive','conservative','tight','ratioOnly','marginOnly')
THRESHOLDS={'adaptive':.5,'conservative':.25,'tight':.75,'ratioOnly':.5}

@dataclass(frozen=True)
class Pair:
    first: str
    second: str
    weights: np.ndarray
    separation: float

    @property
    def ratio(self):
        return float(self.weights[1]/self.weights[0])

def calibrations(losses,replays):
    e=np.array([losses[m] for m in ARMS],float)
    if not np.isfinite(e).all() or (e<0).any():raise ValueError('Expected finite nonnegative replay errors')
    order=np.argsort(e,kind='stable')[:2]
    a,b=[ARMS[i] for i in order]
    w=1/np.maximum(e[order]/max(e.mean(),1e-12),1e-12)
    xy=[np.asarray([r['frames'] for r in replays[m]],float)[:,1:] for m in (a,b)]
    if xy[0].shape!=xy[1].shape:raise ValueError('Incompatible replays')
    separation=float(np.linalg.norm(xy[0]-xy[1],axis=-1).mean())
    if not np.isfinite(separation):raise ValueError('Invalid demonstration predictions')
    return Pair(a,b,w/w.sum(),separation)

def regret(scores):
    scores=np.asarray(scores,float)
    if scores.ndim!=2 or scores.shape[1]<2 or not np.isfinite(scores).all():
        raise ValueError('Expected at least two finite action scores per goal')
    gap=scores.max(1,keepdims=True)-scores
    span=gap.max(1,keepdims=True)
    return np.divide(gap,span,out=np.zeros_like(gap),where=span>.01)

def plan(pair,first,policy='adaptive'):
    r=regret(first)
    # If a challenger trails by more than the maximum influence of the
    # second model, it cannot displace the current action under weighted regret.
    gaps=np.partition(r,1,axis=1)[:,1]
    possible=gaps*pair.weights[0]<=pair.weights[1]+1e-12
    if policy=='hybrid':mask=np.zeros_like(possible)
    elif policy=='two':mask=np.ones_like(possible)
    elif policy=='certified':mask=possible
    elif policy=='marginOnly':mask=possible&(gaps<=.05)
    elif policy in THRESHOLDS:
        ambiguous=pair.ratio>=THRESHOLDS[policy]
        different=pair.separation>=.01 or policy=='ratioOnly'
        mask=possible & ambiguous & different
    else:raise ValueError('Unknown simulation policy')
    return mask

def combine(pair,first,second):
    """Preserve the baseline's ranking and deterministic tie break."""
    a,b=regret(first),regret(second)
    if a.shape!=b.shape:raise ValueError('Mismatched candidate menus')
    chosen=[]
    for i in range(len(first)):
        risk=pair.weights@np.stack((a[i],b[i]))
        chosen.append(risk[first[i].argmax()]>risk[second[i].argmax()])
    return np.where(np.asarray(chosen)[:,None],second,first)

def decide(pair,first,simulate_second,policy='adaptive'):
    mask=plan(pair,first,policy)
    if not mask.any():return first,mask
    second=simulate_second()
    return combine(pair,first,second),mask
