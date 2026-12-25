# World model result, 25 December 2026

One run on held-out worlds, after the freeze in `freeze.json` (commit 5d0fc20). 153 goals in 96 worlds: mazes, terrain, curved roads, bridges, tunnels and 16 hand-made examples. None of these families was used for training or tuning.

Goals solved within N real simulator runs, confirmed at 120, 240 and 480 Hz:

| Method | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| Planner in the product | 79 | 90 | 100 | 113 | 114 |
| Random | 26 | 31 | 41 | 57 | 74 |
| Flight and floor only | 87 | 94 | 97 | 103 | 114 |
| Hand-written contact | 114 | 116 | 118 | 121 | 122 |
| Hand-written contact with learned trust score | 115 | 118 | 121 | 123 | 126 |
| Learned contact network | 117 | 119 | 121 | 122 | 124 |
| Learned network with learned trust score | 110 | 116 | 118 | 120 | 122 |

Differences in points, with 95% intervals over worlds:

| Comparison | Same number of runs | Same processor time (0.5, 1 and 2 s) |
|---|---|---|
| Learned minus planner | +14.0 [9.9, 18.4] | +2.8 [-1.1, 6.7] |
| Hand-written minus planner | +12.4 [8.0, 17.0] | +3.9 [0.0, 7.9] |
| Learned minus hand-written | +1.6 [-1.0, 4.4] | -1.1 [-3.7, 1.3] |

## Verdict under the rules in PLAN.md

* **A. Better than the product today: passed**, by both versions.
* **B. Learning matters: failed.** The interval for learned minus hand-written includes zero. The hand-written part does the work.
* **C. Worth the time: passed**, by both versions. The gain at equal time is small, because one real run takes about 18 ms.

The hand-written predictor orders candidates in guided Find one and Node search. The saved network is a research artifact. In a supplementary comparison, adding just the learned trust score to the hand-written predictor gained 1.6 points [−0.5, 3.9] at equal simulation counts and 0.9 points [−1.3, 3.2] at equal processor time. This does not show that learning cannot help, only that this small network on these worlds did not.

Limits: the worlds come from our own generators, all goals are single launches, and worlds with ropes, water, belts, magnets or triggers use the old planner. Times are processor time on one shared cloud machine.
