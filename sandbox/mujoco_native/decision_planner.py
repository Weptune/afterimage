"""Optional prefix-by-prefix planning from a public MJCF and one observed motor clip."""
from types import SimpleNamespace
from time import perf_counter

import torch

from model import mj, np, require
from motor_estimators import METHODS, SEEDS, calibrated, load_models
from scenario import Search, build_recipe
from worker import controller, state
from afterimage_wm.gen2.decision import DecisionWorldModel, Futures, Policy


def stream(job):
    """Nominal, goal-directed proposals. Never simulate a suffix after commitment."""
    yield job.hold
    job.tried = 1
    while job.tried < job.budget:
        values = job.candidate()
        if values is None:
            return
        recipe = build_recipe(values, job.steps, job.params)
        result = job.assess(recipe)
        job.tried += 1
        if result is not None:
            job.elite.append((result['loss'], values))
            job.elite.sort(key=lambda item: item[0])
            del job.elite[6:]
        yield recipe


def stages(recipe):
    a = np.asarray([recipe['values']] + [change['values'] for change in recipe['schedule']])
    require(len(a) in (1, 3), 'Expected a constant or three-stage direct command.')
    return np.repeat(a, 3, axis=0) if len(a) == 1 else a


def new_job(model, task, budget, seed):
    session = SimpleNamespace(m=model, samples={0: state(model, mj.MjData(model))})
    return Search(session, dict(start=0, steps=task['steps'], mode='direct', kp=42, kd=9,
                                budget=budget, stages=3, rules=task['rules'], seed=seed,
                                strategy='native'), controller)


class DecisionRuntime:
    """Load the frozen model set once. The small decision head runs on CPU by default."""
    def __init__(self, policy=Policy(), head=None):
        self.engines = load_models()
        self.head = (head if head is not None else DecisionWorldModel(policy=policy)).eval()

    @torch.inference_mode()
    def calibrate(self, base, demo, seed=SEEDS[0]):
        require(seed in SEEDS, 'Unknown frozen readout seed.')
        start = perf_counter()
        models = [calibrated(method, self.engines.get((method, seed)), base, demo)[0]
                  for method in METHODS]
        return DecisionPlanner(base, models, self.head, (perf_counter()-start)*1000)


class DecisionPlanner:
    def __init__(self, base, models, head, calibration_ms=0.):
        require(len(models) == 4, 'Expected four public estimates in motor-study order.')
        self.base, self.models, self.head = base, tuple(models), head
        self.calibration_ms = calibration_ms

    @torch.inference_mode()
    def search(self, task, *, budget=49, seed=3181, exhaustive=False):
        """A proposal is a prediction. No hidden model or execution feedback is used."""
        start = perf_counter()
        require(task['steps'] >= 3, 'Three-stage search needs at least three native steps.')
        nominal = new_job(self.base, task, budget, seed)
        jobs = [new_job(m, task, budget, seed) for m in self.models]
        device = next(self.head.parameters()).device
        proposals, history, valid = [], [], []
        scores = np.empty((budget, 4), dtype=np.float32)
        actions = np.empty((budget, 3, self.base.nu), dtype=np.float32)
        touches = np.empty((budget, 4, task['steps']), dtype=bool)
        decision = None
        for recipe in stream(nominal):
            proposals.append(recipe)
            traces = np.zeros((4, task['steps']), dtype=bool)
            results = [job.assess(recipe, contact_trace=trace)
                       for job, trace in zip(jobs, traces, strict=True)]
            if any(result is None for result in results):
                # An unstable rollout consumes budget, but can never be selected.
                history.append(dict(action=len(proposals)-1, status='unstable'))
                continue
            i = len(valid)
            valid.append(len(proposals)-1)
            scores[i] = [min(row['margin'] for row in result['rows']) for result in results]
            actions[i] = stages(recipe)
            touches[i] = traces
            def prefix(a):
                return torch.as_tensor(a[None, :i+1], device=device)
            remaining = budget-len(proposals)
            bank = Futures(prefix(scores), prefix(actions), prefix(touches), len(valid)+remaining)
            decision = self.head(bank)
            lead = int(decision.leader[0, -1])
            stop = bool(decision.stop[0, -1]) and (not exhaustive or remaining == 0)
            history.append(dict(action=valid[i], status='commit' if stop and lead >= 0 else
                                'abstain' if stop else 'explore',
                                leader=valid[lead] if lead >= 0 else None,
                                gainProxy=float(decision.gain_logit[0, -1].sigmoid()) if remaining else 0.))
            if stop:
                break
        ranked = []
        selected = None
        if decision is not None:
            lead = int(decision.leader[0, -1])
            selected = valid[lead] if lead >= 0 else None
            for j in decision.logit[0].argsort(descending=True, stable=True).tolist():
                ranked.append(dict(index=valid[j], recipe=proposals[valid[j]],
                                   margins=scores[j].tolist(), votes=int(decision.votes[0, j]),
                                   score=float(decision.logit[0, j]), scale=float(decision.scale[0, j]),
                                   ambiguity=float(decision.ambiguity[0, j]),
                                   eligible=bool(decision.votes[0, j] >= self.head.policy.quorum and
                                                 decision.logit[0, j].sigmoid() >= self.head.policy.deadline)))
        return dict(status='commit' if selected is not None else 'abstain', verified=False,
                    selected=selected, recipe=proposals[selected] if selected is not None else None,
                    ranked=ranked, history=history, examined=len(proposals), budget=budget,
                    candidateRollouts=4*len(proposals)+max(0, len(proposals)-1),
                    calibrationMs=self.calibration_ms, searchMs=1000*(perf_counter()-start))

