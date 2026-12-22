"""Serial, order-rotated, fresh-world evaluation of decision heads at equal rollout caps."""
import json
import sys
from time import perf_counter

import torch
from blind_search import measure, fingerprint
from decision_planner import DecisionRuntime, new_job, stream
from decision_study_data import (CACHE, CAP, CONVENTIONAL, HEAD_SEEDS, K, OUT, PLANNERS,
                                 SEEDS, SHIFTS, TRAIN, UNSEEN, HELD, case, specs, task)
from motor_estimators import calibrated
from afterimage_wm.gen2.decision import DecisionWorldModel
from afterimage_wm.gen2_live.checkpoint import digest, REPORT

ARMS = ('physics', 'physicsFull', 'frozen', 'trained', 'trainedFull')


def fit_and_plan(runtime, head, base, demo, goal, arm, k):
    tick = perf_counter()
    seed = PLANNERS[k]
    if arm.startswith('physics'):
        model, info = calibrated('linear', None, base, demo)
        assert info['simulations'] == 5
        start = perf_counter()
        if arm == 'physics':
            # Conventional planner adapts directly on the fitted model and stops at first pass.
            job = new_job(model, goal, CAP-6, seed)
            while not job.finished:
                job.batch()
            recipe, count, calls = job.winner, job.tried, job.tried
        else:
            # Same public generator as the decision head. No four-way scoring cost.
            generator = new_job(base, goal, CONVENTIONAL, seed)
            judge = new_job(model, goal, CONVENTIONAL, seed)
            recipe, score = None, float('inf')
            for count, candidate in enumerate(stream(generator), 1):
                result = judge.assess(candidate)
                if result and result['ok']:
                    error = abs(result['rows'][0]['value'] - goal['rules'][0]['value'])
                    if error < score:
                        recipe, score = candidate, error
            assert count == CONVENTIONAL
            calls = count*2-1
        calibration = 5
    else:
        planner = runtime.calibrate(base, demo, SEEDS[k])
        if arm != 'frozen':
            planner.head = head
        torch.cuda.synchronize()
        start = perf_counter()
        result = planner.search(goal, budget=K, seed=seed, exhaustive=arm == 'trainedFull')
        recipe, count, calls = result['recipe'], result['examined'], result['candidateRollouts']
        assert calls == count*5-1
        calibration = 20
    end = perf_counter()
    assert calls+calibration+1 <= CAP
    if arm.endswith('Full'):
        assert calls+calibration+1 == CAP
    return dict(recipe=recipe, candidates=count, calibration=calibration, planning=calls,
                calibrationMs=1000*(start-tick), searchMs=1000*(end-start))


def test_spec(spec):
    _, f, a, i = spec
    block = ('both' if a in HELD else 'family') if f in UNSEEN else 'actuator'
    g = (i//4 + i + (TRAIN+UNSEEN).index(f)) % 2
    return block, g


def evaluate(spec, runtime, heads, seen, index):
    base, truth, demo, xml = case(spec)
    block, g = test_spec(spec)
    goal = task(base, g)
    public, hidden, clip = fingerprint(base), fingerprint(truth), demo.digest()
    assert xml not in seen and clip not in seen
    result = dict(spec=spec, xml=xml, demo=clip, block=block, goal=g, shift=SHIFTS[spec[-1]%4], rows=[])
    for k, head in enumerate(heads):
        offset = (index+k) % len(ARMS)
        for arm in ARMS[offset:]+ARMS[:offset]:
            row = fit_and_plan(runtime, head, base, demo, goal, arm, k)
            start = perf_counter()
            proof = measure(truth, goal, row['recipe'])
            end = perf_counter()
            assert not proof or not proof.get('unstable')
            ok = bool(proof and proof['outcome']['ok'])
            assert fingerprint(base) == public and fingerprint(truth) == hidden and demo.digest() == clip
            row.update(method=arm, seed=k, ok=ok, proof=proof, executeMs=(end-start)*1000)
            result['rows'].append(row)
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    t = perf_counter()
    runtime = DecisionRuntime()
    heads = [trained_head(seed) for seed in HEAD_SEEDS]
    training = json.loads((OUT/'training.json').read_bytes())
    manifest = json.loads((OUT/'inputs.json').read_bytes())
    seen = {r[name] for records in manifest.values() for r in records for name in ('xml', 'demo')}
    # All timing starts after the persistent models warm up on validation data.
    base, _, demo, _ = case(next(specs('validation')))
    for method in ARMS:
        fit_and_plan(runtime, heads[0], base, demo, task(base, 0), method, 0)
    result = dict(device=torch.cuda.get_device_name(), cap=CAP, startupMs=1000*(perf_counter()-t),
                  headWeights=[r['weights'] for r in training['runs']], cases=[])
    print('Warm', result['startupMs'], flush=True)
    partial = CACHE/'test.partial.json'
    CACHE.mkdir(parents=True, exist_ok=True)
    if '--resume' in sys.argv:
        previous = json.loads(partial.read_bytes())
        assert previous['device'] == result['device'] and previous['cap'] == CAP
        assert previous['headWeights'] == result['headWeights'], 'Weights changed. Start a fresh evaluation.'
        expected = list(specs('test'))
        for idx, saved in enumerate(previous['cases']):
            assert tuple(saved['spec']) == expected[idx]
            assert len(saved['rows']) == len(ARMS)*len(HEAD_SEEDS)
        result['cases'] = previous['cases']
        result['resumedAfter'] = len(result['cases'])
        result['previousStartupMs'] = previous['startupMs']
        print('Restored', len(result['cases']), flush=True)
    for idx, spec in enumerate(specs('test')):
        if idx < len(result['cases']):
            continue
        result['cases'].append(evaluate(spec, runtime, heads, seen, idx))
        if (idx+1)%8 == 0:
            tmp = partial.with_suffix('.tmp')
            tmp.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')))
            tmp.replace(partial)
            print(idx+1, spec[1:3], round(perf_counter()-t, 1), flush=True)
    assert [digest(h.state_dict()) for h in heads] == [r['weights'] for r in training['runs']]
    for model in runtime.engines.values():
        assert digest(model.backbone.state_dict()) == REPORT['weights']
    result['sessionSeconds'] = perf_counter()-t
    result['peakMiB'] = torch.cuda.max_memory_allocated()/2**20
    (OUT/'evaluation.json').write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')
    partial.unlink(missing_ok=True)


def trained_head(seed):
    from decision_study_data import WEIGHTS
    report = json.loads((OUT/'training.json').read_bytes())
    chosen, = [row for row in report['runs'] if row['seed'] == seed]
    head = DecisionWorldModel().eval().requires_grad_(False)
    head.load_state_dict(torch.load(WEIGHTS/f'head-{seed}.pt', weights_only=True, map_location='cpu'))
    assert digest(head.state_dict()) == chosen['weights']
    return head


if __name__ == '__main__':
    main()
