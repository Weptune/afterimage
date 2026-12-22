# Hidden mechanism prototype

[Adapter tests](GATE_A_REPORT.md) · [Inference](GATE_B_REPORT.md) · [Active tests](GATE_C_REPORT.md) · [Raw results](prototype.json) · [Code](../../../sandbox/mujoco_native/prototype_mechanisms.py)

A quick feasibility check on 22 December 2026, not a study. It covers 108 worlds from nine known machines, four mechanisms and three draws. The humanoid was left out for speed. Thresholds were deliberately placed just outside the first recording, and mass, gravity and friction were known. It shows that the first recording can be uninformative and that a random strong action reveals the mechanism in 45% of cases on average. It says nothing yet about whether a system can find it.

From `sandbox/mujoco_native`, run `python prototype_mechanisms.py OUT.json`.
