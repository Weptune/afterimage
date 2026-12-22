"""Frozen decision checks. No optimizer, parameter updates or fitting on rankings."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import torch

from decision_planner import DecisionRuntime, stages
from motor_study_eval import OUT, METHODS, PLANNER_SEEDS, test_inputs
from rank_motor import DEST as RANKING
from afterimage_wm.gen2.decision import DecisionWorldModel, Futures, decision_losses
from afterimage_wm.gen2_live.checkpoint import digest, REPORT

DEST = OUT.parent / 'afterimage-decision'
BUDGET = 49


def prefix(bank, n, budget=None):
    return Futures(bank.margins[:, :n], bank.controls[:, :n], bank.contact[:, :n], budget or bank.budget)


def unit(head):
    margins = torch.tensor([[.1, .2, -.2, -.3], [-1.]*4, [.01]*4, [-.3]*4, [.9]*4, [1.]*4])
    b = Futures(margins[None], torch.randn(1, 6, 3, 2), torch.zeros(1, 6, 4, 8), 6)
    out = head(b)
    assert tuple(int(x) for x in out.first_stop()) == (5, 4)
    assert int(out.leader[0, 0]) == -1 and int(out.leader[0, 2]) == 2
    assert not out.stop[0, :4].any()
    assert out.ambiguity[0, 2] > out.ambiguity[0, 4]
    assert out.scale[0, 0] > out.scale[0, 4]
    conflicting = b.contact.clone()
    conflicting[:, :, 0] = 1
    assert (head(replace(b, contact=conflicting)).scale > out.scale).all()
    abstain = head(replace(b, margins=-torch.ones_like(b.margins)))
    assert tuple(int(x) for x in abstain.first_stop()) == (6, -1)
    assert tuple(int(x) for x in head(prefix(b, 3, 3)).first_stop()) == (3, 2)
    # Test prefix invariance even with nonzero readouts on an isolated synthetic fixture.
    probe = DecisionWorldModel().eval()
    for layer in (probe.outcome, probe.continue_head[-1]):
        torch.nn.init.normal_(layer.weight, std=.05)
    full = probe(b)
    for k in range(1, 6):
        part = probe(prefix(b, k))
        for key, value in vars(part).items():
            torch.testing.assert_close(value, getattr(full, key)[:, :k], rtol=1e-5, atol=1e-6)
    for invalid in (replace(b, margins=torch.zeros(1, 6, 5)),
                    replace(b, controls=b.controls*float('nan')), replace(b, budget=5)):
        try:
            head(invalid)
        except ValueError:
            continue
        raise AssertionError('Invalid future input accepted.')
    # Synthetic targets only. The held-out banks never enter a training objective.
    for labels in (torch.tensor([[-1., 1., -.4, .2, 1., -.2]]), torch.ones(1, 6), -torch.ones(1, 6)):
        losses = decision_losses(out, labels)
        assert all(value.isfinite() for value in losses.values())
    return dict(prefixes=5, commit=True, abstain=True, invalidInputs=3, syntheticLossChecks=3)


def unpack(file, index, goal):
    # Exclude the fifth (oracle) channel at the data boundary.
    margins = file[f'scores_{index}'][:, goal, :, :4].astype('float32')
    actions = file[f'actions_{index}'][:, goal].astype('float32')
    masks = file[f'masks_{index}'][:, goal, :, :4]
    length = file[f'steps_{index}'][goal]
    touches = np.unpackbits(masks, axis=-1, bitorder='little')[..., :length][..., ::-1].copy()
    return Futures(torch.from_numpy(margins), torch.from_numpy(actions), torch.from_numpy(touches), BUDGET)


def summarize(records):
    result = {}
    for method in records[0]['choices']:
        picks = [r['choices'][method] for r in records]
        n = sum(selected >= 0 for selected, _ in picks)
        hits = sum(int(selected >= 0 and r['truth'][selected])
                   for (selected, _), r in zip(picks, records, strict=True))
        mean = float(np.mean([count for _, count in picks]))
        cost = 5 if method.startswith('decision') else 2
        result[method] = dict(solved=hits, submitted=n, failed=n-hits, abstained=len(records)-n,
                              precision=hits/max(1, n), meanCandidates=mean, meanRollouts=cost*mean-1)
    ambiguity = np.concatenate([r['ambiguity'] for r in records])
    actual = np.concatenate([r['truth'] for r in records])
    predicted = np.concatenate([r['pass'] for r in records])
    chosen = [(r['ambiguity'][pick], r['truth'][pick]) for r in records
              for pick, _ in [r['choices']['decision']] if pick >= 0]
    bands = []
    for low, high in ((0., .25), (.25, .75), (.75, 1.01)):
        mask = (ambiguity >= low) & (ambiguity < high)
        count = int(mask.sum())
        errors = int((mask & (predicted != actual)).sum())
        selected = [hit for score, hit in chosen if low <= score < high]
        bands.append(dict(minimum=low, count=count, errors=errors, rate=errors/max(1, count),
                          chosen=len(selected), failed=int(len(selected)-sum(selected))))
    return dict(banks=len(records), methods=result, ambiguity=bands,
                early=sum(r['choices']['decision'][1] < BUDGET for r in records),
                top5=sum(r['top5'] for r in records))


def evaluate(head, cases, archive):
    records = []
    for i, case in enumerate(cases):
        for goal in (0, 1):
            bank = unpack(archive, i, goal)
            out = head(bank)
            count, selected = out.first_stop()
            short_count, short = head(prefix(bank, 19, 19)).first_stop()
            for k, seed in enumerate(PLANNER_SEEDS):
                choices = dict(decision=(int(selected[k]), int(count[k])),
                               decision19=(int(short[k]), int(short_count[k])),
                               decisionFull=(int(out.leader[k, -1]), BUDGET))
                for name, j in (('analytic', 1), ('residual', 2)):
                    z = bank.margins[k, :, j]
                    first = int((z >= 0).int().argmax()) if (z >= 0).any() else -1
                    choices[name+'First'] = (first, first+1 if first >= 0 else BUDGET)
                    choices[name+'Full'] = (int(z.argmax()) if first >= 0 else -1, BUDGET)
                # Scoring labels are accessed only after decisions are sealed.
                truth = archive[f'scores_{i}'][k, goal, :, 4] >= 0
                top = out.logit[k].argsort(stable=True, descending=True)[:5]
                records.append(dict(case=i, block=case['block'], seed=seed, goal=goal,
                                    choices=choices, truth=truth, top5=int(truth[top.numpy()].any()),
                                    ambiguity=out.ambiguity[k].numpy(),
                                    **{'pass': out.logit[k].numpy() >= 0}))
    return records


def live(head, archive, records):
    from blind_search import measure, fingerprint
    runtime = DecisionRuntime(head=head)
    checks = []
    # Live examples span an unseen actuator, a new family, both, and imported XMLs.
    chosen = {0, 64, 80, 144, 160, 166}
    by_key = {(r['case'], r['goal'], r['seed']): r for r in records}
    for i, (meta, base, truth, demo, _, tasks) in enumerate(test_inputs()):
        if i > max(chosen):
            break
        if i not in chosen:
            continue
        public, clip = fingerprint(base), demo.digest()
        planner = runtime.calibrate(base, demo)
        for goal, task in enumerate(tasks):
            expected = by_key[i, goal, PLANNER_SEEDS[0]]
            idx, count = expected['choices']['decision']
            result = planner.search(task)
            assert result['examined'] == count and result['selected'] == (idx if idx >= 0 else None)
            assert result['status'] == ('commit' if idx >= 0 else 'abstain')
            assert len(result['history']) == count and not result['verified']
            assert all(item['eligible'] for item in result['ranked'] if item['index'] == idx)
            assert [r['index'] for r in result['ranked'] if r['eligible']][:1] == ([idx] if idx >= 0 else [])
            assert result['history'][-1]['status'] == result['status']
            assert result['candidateRollouts'] == 5*count-1
            assert all(h['status'] == 'explore' for h in result['history'][:-1])
            bank = unpack(archive, i, goal)
            for item in result['ranked']:
                j = item['index']
                np.testing.assert_allclose(item['margins'], bank.margins[0, j].numpy(), atol=1e-5)
                np.testing.assert_allclose(stages(item['recipe']), bank.controls[0, j].numpy(), atol=1e-6)
            proof = measure(truth, task, result['recipe'])
            hit = bool(proof and proof.get('outcome', {}).get('ok'))
            assert hit == bool(idx >= 0 and expected['truth'][idx])
            assert fingerprint(base) == public and demo.digest() == clip
            checks.append(dict(index=i, family=meta['family'], goal=goal, count=count, hit=hit,
                               selected=idx, status=result['status'], recipe=result['recipe']))
    assert len(checks) == len(chosen)*2
    training = json.loads((OUT/'training.json').read_bytes())
    for r in training['runs']:
        engine = runtime.engines[r['mode'], r['seed']]
        assert digest(engine.encoder.state_dict()) == r['weights']
    assert digest(engine.backbone.state_dict()) == REPORT['weights']
    return checks


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(11937)
    head = DecisionWorldModel().eval().requires_grad_(False)
    initial = digest(head.state_dict())
    data = dict(policy=vars(head.policy), parameters=sum(p.numel() for p in head.parameters()),
                unit=unit(head), blocks={})
    raw = (OUT/'evaluation.json').read_bytes()
    assert sha256(raw).hexdigest() == json.loads((RANKING/'frozen.json').read_bytes())['sha256']
    cases = json.loads(raw)['cases']
    reference = json.loads((RANKING/'summary.json').read_bytes())
    assert sha256((RANKING/'banks.npz').read_bytes()).hexdigest() == reference['banksSHA256']
    with np.load(RANKING/'banks.npz', allow_pickle=False) as archive:
        records = evaluate(head, cases, archive)
        for key in ('all', 'family', 'actuator', 'both', 'imported'):
            rows = [r for r in records if (r['block'] != 'imported' if key == 'all' else r['block'] == key)]
            stats = summarize(rows)
            original = reference['results'][key]
            for name in ('analytic', 'residual'):
                assert stats['methods'][name+'First']['solved'] == original['methods'][name]['first']
                assert stats['methods'][name+'Full']['solved'] == original['methods'][name]['best']
            data['blocks'][key] = stats
            print(key, stats['banks'], stats['methods']['decision'], flush=True)
        data['live'] = live(head, archive, records)
    assert digest(head.state_dict()) == initial
    data['selections'] = [{key:r[key] for key in ('case','seed','goal','choices')} for r in records]
    DEST.mkdir(exist_ok=True)
    (DEST/'results.json').write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')
    print('Live comparisons', len(data['live']), 'all parameter digests unchanged.')


if __name__ == '__main__':
    main()
