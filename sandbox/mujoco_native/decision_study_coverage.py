"""Offline only. Locate the ceiling imposed by bank size and the frozen voting gate."""
import json
from time import perf_counter
import torch

from decision_planner import DecisionRuntime, new_job, stages, stream
from decision_study_data import CONVENTIONAL, K, OUT, PLANNERS, SEEDS, case, task
from motor_estimators import calibrated
from rank_motor import Runner


def summary(rows):
    return {name: sum(int(row[name]) for row in rows)
            for name in ('hit55', 'hit19', 'hitBeforeStop', 'quorum19', 'quorumBeforeStop',
                         'linear19', 'trained', 'trainedFull')}


@torch.inference_mode()
def main():
    start = perf_counter()
    torch.set_num_threads(1)
    runtime = DecisionRuntime()
    cases = json.loads((OUT/'evaluation.json').read_bytes())['cases']
    records = []
    for i, c in enumerate(cases):
        base, truth, demo, xml = case(c['spec'])
        assert xml == c['xml'] and demo.digest() == c['demo']
        goal = task(base, c['goal'])
        linear = calibrated('linear', None, base, demo)[0]
        conventional = Runner(linear, goal)
        hidden = Runner(truth, goal)
        for k, planner_seed in enumerate(PLANNERS):
            logged = {r['method']: r for r in c['rows'] if r['seed'] == k}
            bank = list(stream(new_job(base, goal, CONVENTIONAL, planner_seed)))
            assert len(bank) == CONVENTIONAL
            actions = [stages(r) for r in bank]
            # Additional rollouts are scored strictly after the timed study has ended.
            predicted = [conventional.run(a, False)[0] for a in actions]
            def choose(n):
                index = max(range(n), key=predicted.__getitem__)
                return index if predicted[index] >= 0 else None
            b = choose(CONVENTIONAL)
            assert (None if b is None else bank[b]) == logged['physicsFull']['recipe']
            for arm in ('trained', 'trainedFull', 'frozen'):
                if logged[arm]['recipe'] is not None:
                    assert logged[arm]['recipe'] in bank[:logged[arm]['candidates']]
            true_hit = [hidden.run(a, False)[0] >= 0 for a in actions]
            assert (b is not None and true_hit[b]) == logged['physicsFull']['ok']
            passes = []
            # Only a true hit can contribute to the diagnostic optimistic ceiling.
            if any(true_hit[:K]):
                judges = [Runner(m, goal) for m in runtime.calibrate(base, demo, SEEDS[k]).models]
                for j, good in enumerate(true_hit[:K]):
                    if not good:
                        continue
                    votes = sum(int(judge.run(actions[j], False)[0] >= 0) for judge in judges)
                    if votes >= 3:
                        passes.append(j)
            n = logged['trained']['candidates']
            full, adaptive = logged['trainedFull']['ok'], logged['trained']['ok']
            assert not full or passes
            assert not adaptive or any(j < n for j in passes)
            short = choose(K)
            records.append(dict(case=i, seed=k, block=c['block'], hit55=any(true_hit), hit19=any(true_hit[:K]),
                                hitBeforeStop=any(true_hit[:n]), quorum19=bool(passes),
                                quorumBeforeStop=any(j < n for j in passes),
                                linear19=bool(short is not None and true_hit[short]),
                                trained=adaptive, trainedFull=full))
        if (i+1) % 32 == 0:
            print(i+1, round(perf_counter()-start, 1), flush=True)
    totals = {b:summary([r for r in records if b=='all' or r['block']==b])
              for b in ('all','actuator','family','both')}
    print(totals['all'])
    (OUT/'coverage.json').write_text(json.dumps(dict(blocks=totals, rows=records), separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
