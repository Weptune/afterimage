"""Shared inference-only calibration methods and verified frozen checkpoint loader."""
from copy import copy
import json
import torch

from demo_physics import adapt
from motor_adapter import MotorV2, observe, checked_proposal
from motor_replay import Schedule
from motor_study_data import OUT, CACHE, ROOT, SEEDS
from afterimage_wm.gen2_live.service import REPORT, digest

MODES = ('residual', 'direct')
METHODS = ('linear', 'analytic', *MODES)


def calibrated(method, engine, base, demo):
    if method == 'linear':
        return adapt(base, demo, method)
    schedule = Schedule.held(demo.ticks, demo.commands)
    if method == 'analytic':
        ref, log, support = observe(base, schedule, demo.positions, analytic_only=True)
        return checked_proposal(base, schedule, demo.positions, ref, log, support, 4, False)
    assert method in MODES
    return engine.infer(base, schedule, demo.positions, use_prior=method == 'residual')


def load_models():
    report = json.loads((OUT/'training.json').read_bytes())
    assert report['backbone'] == REPORT['weights'] and len(report['runs']) == len(SEEDS)*2
    models = {}
    engine = MotorV2()
    for r in report['runs']:
        model = copy(engine)
        model.encoder = type(engine.encoder)().cuda().requires_grad_(False).eval()
        name = f"{r['mode']}-{r['seed']}.pt"
        path = CACHE/name if (CACHE/name).is_file() else ROOT/'artifacts/motor-study'/name
        state = torch.load(path, weights_only=True, map_location='cpu')
        model.encoder.load_state_dict(state)
        assert digest(model.encoder.state_dict()) == r['weights']
        models[r['mode'], r['seed']] = model
    return models
