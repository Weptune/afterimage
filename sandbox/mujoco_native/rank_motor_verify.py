"""Audit discrimination, threshold decisions and actual adaptive candidate coverage."""
from hashlib import sha256
import json
from concurrent.futures import ProcessPoolExecutor

from rank_motor import (BUDGET, DEST, METHODS, OUT, PLANNERS, SEEDS, inputs, job_for,
                        margin, np, restored, shared)
from scenario import build_recipe


def check_case(args):
    """Cross-check saved continuous scores against the sandbox Search monitor."""
    i, case = args
    base, truth, tasks = inputs(case)
    checks = 0
    with np.load(DEST/'banks.npz') as file:
        scores, actions = file[f'scores_{i}'], file[f'actions_{i}']
    for k, (seed, planner) in enumerate(zip(SEEDS, PLANNERS, strict=True)):
        rows = {r['method']: r for r in case['rows'] if r['seed'] == seed}
        models = [restored(base, rows[method]) for method in METHODS] + [truth]
        for g, task in enumerate(tasks):
            bank = actions[k, g]
            assert bank.shape == (BUDGET, 3, base.nu)
            assert np.isfinite(bank).all() and (bank <= base.actuator_ctrlrange[:, 1]).all()
            assert (bank >= base.actuator_ctrlrange[:, 0]).all()
            if k == 0 and g == 0:
                np.testing.assert_array_equal(bank, shared(base, task, planner))
            for j, m in enumerate(models):
                job = job_for(m, task, planner)
                predicted = scores[k, g, :, j]
                # Every best prediction and a deterministic alternate. On truth also
                # replay every method's top action and first predicted success.
                choices = {int(np.argmax(predicted)), (i+17*k+3*g+7*j) % BUDGET}
                if j == len(METHODS):
                    for column in scores[k, g].T:
                        choices.add(int(np.argmax(column)))
                        if (column >= 0).any():
                            choices.add(int(np.argmax(column >= 0)))
                for slot in choices:
                    result = job.assess(build_recipe(bank[slot], task['steps'], job.params))
                    assert result and result['ok'] == bool(predicted[slot] >= 0)
                    measured = min(margin(rule, r['value']) for rule, r in
                                   zip(task['rules'], result['rows'], strict=True))
                    np.testing.assert_allclose(predicted[slot], measured, rtol=1e-8, atol=1e-8)
                    checks += 1
    return checks


def read():
    raw = (OUT/'evaluation.json').read_bytes()
    frozen = json.loads((DEST/'frozen.json').read_bytes())
    assert frozen['sha256'] == sha256(raw).hexdigest() and frozen['maxAbsError'] < 1e-6
    cases = json.loads(raw)['cases']
    with np.load(DEST/'banks.npz', allow_pickle=False) as f:
        assert len(cases) == 190 and len(f.files) == 5*len(cases)
        for i, case in enumerate(cases):
            scores, masks, steps, visited = (f[f'{key}_{i}'] for key in ('scores','masks','steps','visited'))
            assert np.isfinite(scores).all() and scores.shape == (3, 2, BUDGET, 5)
            for k, seed in enumerate(SEEDS):
                rows = {r['method']:r for r in case['rows'] if r['seed'] == seed}
                for g, duration in enumerate(steps):
                    states = np.unpackbits(masks[k, g], axis=-1, bitorder='little')
                    assert not states[..., duration:].any()
                    contacts = states[..., :duration].astype(bool)
                    ok = np.array([rows[name]['plans'][g]['ok'] for name in METHODS])
                    assert (visited[k, g][ok] >= 0).all()
                    tried = np.array([rows[name]['plans'][g]['trials'] for name in METHODS])
                    yield (case['block'], case['family'], k, scores[k, g], contacts, ok, visited[k, g], tried)


def describe(rows):
    s = np.stack([r[3] for r in rows])
    truth = s[:, :, -1]
    real = truth >= 0
    available = real.any(1)
    mixed = available & ~real.all(1)
    near = abs(truth) <= .25
    contacts = [r[4] for r in rows]
    any_contact = np.stack([c[:, -1].any(1) for c in contacts])
    continuous = np.stack([c[:, -1].all(1) for c in contacts])
    original = np.stack([r[5] for r in rows])
    visited = np.stack([r[6] for r in rows]) >= 0
    counts = real.sum(1)
    summary = dict(banks=len(rows), candidates=int(real.size), successes=int(real.sum()),
                   oracle=int(available.sum()), noSuccess=int((~available).sum()),
                   mixed=int(mixed.sum()), pairs=int((counts*(BUDGET-counts)).sum()),
                   randomExpected=float(counts.sum()/BUDGET), methods={})
    for j, name in enumerate(METHODS):
        z = s[:, :, j]
        positive = z >= 0
        wrong = positive != real
        disagreement = np.stack([(c[:, j] != c[:, -1]).mean(1) for c in contacts])
        has = positive.any(1)
        ix = np.arange(len(rows))
        first = real[ix, np.argmax(positive, 1)] & has
        ranks = np.argsort(-z, axis=1, kind='stable')
        ranked = np.take_along_axis(real, ranks, axis=1)
        hit = ranked[:, 0]
        top = hit & has
        top5 = ranked[:, :5].any(1)
        auc, hard_auc = [], []
        for b in np.flatnonzero(mixed):
            diff = z[b, real[b]][:, None] - z[b, ~real[b]]
            auc.append(float((diff > 0).mean()+.5*(diff == 0).mean()))
            slots = ranks[b, :5]
            labels = real[b, slots]
            if labels.any() and not labels.all():
                top_scores = z[b, slots]
                hard = top_scores[labels][:, None] - top_scores[~labels]
                hard_auc.append(float((hard > 0).mean()+.5*(hard == 0).mean()))
        def errors(mask):
            return dict(total=int(mask.sum()), trueHits=int((real & mask).sum()), errors=int((wrong & mask).sum()),
                        fp=int((positive & ~real & mask).sum()), fn=int((~positive & real & mask).sum()))
        old, possible = original[:, j], visited[:, j]
        early = np.array([r[7][j] < BUDGET for r in rows])
        result = dict(originalSolved=int(old.sum()), originalRecoverable=int((~old & possible).sum()),
                      originalNoHit=int((~possible).sum()), first=int(first.sum()), best=int(top.sum()),
                      originalNoHitEarly=int((~possible & early).sum()),
                      originalNoHitButBankHit=int((~possible & available).sum()),
                      forcedBest=int(hit.sum()), top5=int(top5.sum()), abstentions=int((~has).sum()),
                      top5Mixed=len(hard_auc), top5PairAccuracy=float(np.mean(hard_auc)) if hard_auc else None,
                      abstainedWithHit=int((~has & available).sum()),
                      wrongBestWithHit=int((has & ~hit & available).sum()),
                      meanPairAccuracy=float(np.mean(auc)) if auc else None,
                      gainedByRanking=int((top & ~first).sum()), lostByRanking=int((first & ~top).sum()),
                      all=errors(np.ones_like(real)), near=errors(near), far=errors(~near),
                      none=errors(~any_contact), persistent=errors(continuous),
                      intermittent=errors(any_contact & ~continuous),
                      matchingContact=errors(any_contact & (disagreement == 0)),
                      changedContact=errors(any_contact & (disagreement > 0)),
                      largeContactMismatch=errors(any_contact & (disagreement >= .1)))
        assert result['best'] + result['abstainedWithHit'] + result['wrongBestWithHit'] == summary['oracle']
        summary['methods'][name] = result
    return summary


def report():
    rows = list(read())
    main = [r for r in rows if r[0] != 'imported']
    data = {}
    for key in ('all', 'family', 'actuator', 'both', 'imported'):
        group = main if key == 'all' else [r for r in rows if r[0] == key]
        data[key] = describe(group)
    data['families'] = {f: describe([r for r in main if r[1] == f])
                        for f in sorted({r[1] for r in main})}
    data['seeds'] = {str(seed): describe([r for r in main if r[2] == k])
                     for k, seed in enumerate(SEEDS)}
    return data


def main():
    import sys
    stats = report()
    cases = json.loads((OUT/'evaluation.json').read_bytes())['cases']
    with ProcessPoolExecutor(max_workers=4) as pool:
        checks = sum(pool.map(check_case, reversed(list(enumerate(cases)))))
    result = dict(monitorChecks=checks, banksSHA256=sha256((DEST/'banks.npz').read_bytes()).hexdigest(),
                  results=stats)
    file = DEST/'summary.json'
    if '--check' in sys.argv:
        assert json.loads(file.read_bytes()) == result
    else:
        file.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    for b in ('all', 'imported'):
        print(b, stats[b]['banks'], 'oracle', stats[b]['oracle'])
        for m, x in stats[b]['methods'].items():
            print(m, {k: x[k] for k in ('first', 'best', 'forcedBest', 'top5', 'meanPairAccuracy')})
    print('Monitor checks', checks)


if __name__ == '__main__':
    main()
