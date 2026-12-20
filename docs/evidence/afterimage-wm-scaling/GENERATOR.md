# Twelve mechanisms for the Afterimage scaling study

[Compare the same shot under all twelve laws](mechanisms.html) · [Audit](generator-audit.json) · [Panel balance](panel-balance.json) · [Study matrix](matrix.csv)

Each episode has two variants with identical visible inputs, goals, menu and demonstration commands. Only the physical response differs. Each variant supplies three separate one-second XY traces, then 25 candidate trajectories from a new starting point. Each trajectory has 20 samples. The viewer uses calibration layout zero and never changes the selected action when switching laws.

## What changes

The [simulator](../../../afterimage_wm/scale_physics.py) uses a nominal mass of 1 kg, linear decay of 0.48 per second, and rail restitution of 0.70. Each pair varies a single scalar. Its two values come from the low and high bands below. The low/high order is randomized. Quantiles and side assignments stay fixed across study conditions. The new bands are experimental design choices. The three familiar mechanisms reuse the original ranges.

| Mechanism | Low band | High band | Response |
|---|---|---|---|
| Mass | .78–.92 | 1.18–1.40 | Divide impulse by mass in kg |
| Axis gain | .64–.78 | 1.22–1.36 | Scale X by g and Y by 2 − g |
| Saturating impulse | 1.45–1.85 | 4.5–7 | Divide launch velocity by √(1 + speed²/s²), limiting speed to s m/s |
| Rotated impulse | −.32 to −.17 | .17–.32 | Rotate the impulse once by this many radians |
| Viscous drag | .12–.26 | .92–1.35 | Exponential speed decay at this rate per second |
| Quadratic drag | .04–.13 | .58–.88 | Replace linear drag with acceleration −c‖v‖v |
| Constant wind | −1.5 to −.85 | .85–1.5 | Add constant vertical acceleration in m/s² |
| Center spring | .20–.65 | 3.2–4.8 | Add acceleration toward arena center proportional to displacement |
| Restitution | .28–.46 | .82–.94 | Scale reflected normal speed |
| Tangential loss | .02–.14 | .61–.83 | Remove this fraction of speed parallel to a struck rail |
| Speed-dependent bounce | −.54 to −.34 | .19–.29 | Restitution equals .7 + h × min(normal impact speed / 2.4, 1) |
| Axis-specific bounce | .29–.43 | .83–.97 | X-normal restitution h and Y-normal restitution 1.26 − h |

Linear drag uses its exact displacement integral. Tangential impacts are resolved in time order, including two different rails crossed in one sample. Wind, spring and quadratic drag use symmetric half steps surrounding the drift, with 12 substeps per sample. The audit also simulates at 48 substeps. A rotated launch has a constant direction until collision. The sustained turning force and dry friction from the previous study are excluded.

## What the comparison isolates

**Volume.** A bank of 768 or 3,072 pairs is a prefix of the 12,288-pair bank at fixed panel, diversity and seed. Geometry, impulses, goals, latent quantiles and twin side have separate deterministic streams addressed by split, bank seed and canonical 192-pair block. Volume, capacity and diversity never enter those keys. Fixed 128-example batches contain both variants of 64 shots. Folding the same sequence of IDs gives 16, 4 or 1 appearances per unique trajectory, totaling 614,400 in every run. This measures novelty versus repetition at fixed exposure. More geometry and more coefficient draws increase together.

**Diversity.** Each run includes one, two or four families from each of the three physical categories. Across the four panel rotations, each layout sees the same four applicable mechanisms once each at every diversity level. Only how those examples are grouped across models changes. The audit renders all three levels independently and matches the complete query and demonstration arrays, coefficient, law and impact flags for every layout and side. A given panel does change its mix of laws. Use the paired four-panel average for inference. More diversity at fixed volume also reduces the examples per law. The comparison cannot separate those two effects.

The calibration diagnostic is the utility available from distinguishing the twins. For each goal and objective, subtract the best common-action utility from the mean of the two individual optima. The [panel report](panel-balance.json) shows why a single pilot is insufficient.

| Families | Panel 0 | Panel 1 | Panel 2 | Panel 3 | Equal-panel mean |
|---|---:|---:|---:|---:|---:|
| 3 | .07278 | .06288 | .05837 | .06804 | .065515 |
| 6 | .06730 | .06098 | .06322 | .07055 | .065515 |
| 12 | .06556 | .06560 | .06497 | .06594 | .065515 |

These are simulator properties on 768 calibration pairs per panel. They say nothing yet about model performance. Per-mechanism difficulty varies, with smaller gaps for tangential loss than launch rotation. No weak cases are removed. The audit requires visible divergence, query divergence, meaningful average decision gaps and timestep stability on the separate calibration stream. These checks establish availability of evidence under clean sensors. They do not guarantee that each individual action or objective needs all three demonstrations.

## Full audit results

The audit regenerated 442,368 pair instances across three seeds, four panels, three diversity levels and 12,288 layouts per bank. These reduce to 147,456 distinct layout/mechanism pairs, covering 7,372,800 query trajectories before the repeated diversity matches. All arrays matched exactly after regrouping. The schedule check verified all three prefix volumes, all paired exposures and the planned 348-job matrix. No optimization was run.

Every training pair had at least one demonstration point separated by 8.65 cm or more and at least one query endpoint separated by 13.91 cm or more. The three split namespaces together contained 221,184 distinct starts counting both resets and excluding the intended reuse across panels. On 768 common calibration layouts per law, query contact ranged from 69.7% for the center spring to 88.0% for quadratic drag. The largest mean discrepancy against fourfold finer integration was 0.20 mm for the center spring, with a 2.60 mm 99th percentile and 5.37 mm maximum. The analytic mechanisms are independently checked against closed forms and the original simulator in the [tests](../../../tests/test_gate_scale_generator.py).

## Using the generator

The [bank API](../../../afterimage_wm/build_scale.py) takes a row from the existing CSV. It has no ML dependencies. This example inspects a batch without fitting anything.

```python
import csv
from afterimage_wm.build_scale import Bank, examples

with open("docs/evidence/afterimage-wm-scaling/matrix.csv") as f:
    spec = Bank.from_job(next(csv.DictReader(f)))
public, clips, target = next(examples(spec))
assert public["actions"].shape == (128, 1, 2)
assert clips.shape == (128, 3, 20, 2)
assert target.shape == (128, 20, 2)
```

Use only public arrays and clips as prediction inputs. The loader returns the target separately for supervision. The split namespaces are train, dev and calibration. The training iterator rejects the latter two. Internal rows are pair-major. Never pass row addresses, group names, pair identity, panel, hidden coefficients or goals to predictors, or let them communicate across batch items. The transfer-development and final held-out laws require their own future generator and a separate test lock.

Use `blocks(spec)` for sequential inspection and `materialize(spec)` for random access. The latter holds one bank in RAM, approximately 156 MiB at full volume. The optional exporter writes four distinct archives for inputs, clips, goals and private truth, plus a hash manifest. The workload audit leaves no large archives. The export example below writes one small bank to a new directory.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m unittest discover -s tests -p test_gate_scale_generator.py
& $py -B -m afterimage_wm.audit_scale
& $py -B -m afterimage_wm.report_scale
& $py -B -m afterimage_wm.build_scale --pairs 768 --diversity 12 --panel 0 --seed 601 --out runs/scale-example
```

The previous archive readers work with group key `train/d12/p0` for that example. Keep the expanded source bank separate from any final test draw.
