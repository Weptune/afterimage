# Does the inspector model select better placements when every planner gets the same choices?

Exploratory follow-up to commit `b80ff5a`. The original comparison measured complete planners. The learned planner optimized continuous displacements and the geometric comparator tried a short list starting at 6 cm. They also used different post-inspection decision rules.

We evaluated 100 fresh opposite-hemisphere scenes (185000–185099), the three original frozen fields, one original frozen inspector, and the standard costs. Every method received the same scene-specific bank of up to 68 yaw and displacement combinations, the same feasibility projection, clamp option and prices. The bank includes 1–4 cm adjustments. After a camera report all controllers ship on “seated” and repair on “jammed” or “unreadable.” For each chosen placement the original evaluator renders both truth states and weights their losses by the benchmark prior. Thus an error rate is an expected rate, and a scene is the statistical unit.

One comparator uses the original linear mapping from ray visibility to inspector reports. A stronger comparator learns a lookup table from the same 2,400 training configurations and the same seated/jammed report pairs as the fields. For each truth state and count of visible rays (0–9) it estimates the three report probabilities with one-half pseudo-count per cell. It queries privileged MuJoCo rays at deployment. The field receives scene coordinates and sizes and avoids these queries.

| Placement scorer | Mean cost | Expected defect rate | Motion cost |
| --- | ---: | ---: | ---: |
| Learned field, mean across three frozen seeds | 0.4891 | 0.17% | 0.2591 |
| Linear rays | 0.5183 | 0.00% | 0.3183 |
| Calibrated rays | 0.4316 | 0.00% | 0.2016 |

Paired mean cost savings for the field were +0.0291 against linear rays (95% scene-bootstrap interval −0.0173 to +0.0637), and −0.0576 against calibrated rays (−0.1196 to +0.0120). Neither interval excludes zero. The calibrated geometry model had the lowest point estimate. This finite-bank comparison isolates ranking with a common recovery rule. It leaves open the value of differentiable optimization, the learned recovery rule and operation without a ray engine.

Reproduce with `python -m mujoco_afterimage.matched_search_audit` from the checkout with the original checkpoints and training rollouts available. The script refuses to overwrite saved results. Individual scene choices, losses, fitted ray frequencies, and paired intervals are in `matched_search_audit.json`.
