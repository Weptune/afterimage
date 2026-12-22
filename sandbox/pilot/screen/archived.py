"""Reproduce one archived external episode at 24 and 256 native checks. CUDA only."""
from pathlib import Path
from time import perf_counter
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'general'))
import numpy as np
import torch
from external_run import setup, public, load_panel
from future_menus import OUT
from gpu_planner import GPUPlanner


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    name = 'recast4j-bridge'
    entry, = [e for e in load_panel() if e['id'] == name]
    rows = public(entry)
    row = rows[0]
    with np.load(OUT/(name+'-reference.npz')) as ref, np.load(OUT/(name+'-screen.npz')) as old:
        reference, choices, verified = ref['0cost'], old['0choices'], old['0verified']
    result = dict(episode=name+' / 0', device=torch.cuda.get_device_name())
    start = perf_counter()
    with GPUPlanner() as planner:
        planner.register(setup(None, entry, rows))
        first = planner.search(row, budget=24)
        result['coldMs'] = round(1000*(perf_counter()-start))
        times = {24: [], 256: []}
        for _ in range(5):
            for budget in times:
                t = perf_counter()
                out = planner.search(row, budget=budget)
                times[budget].append(1000*(perf_counter()-t))
                # Native scores must match the archive whichever actions were screened in.
                np.testing.assert_array_equal(out.costs, reference[:, out.verified])
        result['warmMedianMs'] = {str(k): round(float(np.median(v)), 1) for k, v in times.items()}
        assert out.selected.tolist() == reference.argmin(1).tolist()
        # Reset parity. A different request in between must not leak into this one.
        planner.search(rows[1], budget=24)
        again = planner.search(row, budget=24)
        assert again.verified.tolist() == first.verified.tolist()
        np.testing.assert_array_equal(again.costs, first.costs)
    result.update(sameShortlist=first.verified.tolist() == choices.tolist(),
                  shortlistOverlap=len(set(first.verified.tolist()) & set(choices.tolist())),
                  sameScores=bool(np.array_equal(first.costs, verified)) if len(first.verified) == len(choices) else False,
                  exhaustiveMatchesArchive=True, goals=len(reference))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
