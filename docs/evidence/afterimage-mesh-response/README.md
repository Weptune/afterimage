# Afterimage · Does explicit collision response improve planning?

[Compare ranks by goal](compare.html) · [Planning and trajectory metrics](results.json) · [Paired rank changes](ranks.json) · [Collision diagnostics](impact.json)

## Findings

**Explicit response ranked working actions first on 9 of 19 test goals and inside the top 16 on 18 of 19.** With the same added loss, the original architecture reached 0 and 13 respectively. The baseline exactly reproduced the earlier evaluation.

| Test planner | First choice | Top 7 | Top 16 | Top 64 | Median first robust rank | Both goals at 16 |
|---|---:|---:|---:|---:|---:|---:|
| Analytic motion | 0 | 3 | 5 | 10 | — | 0/8 |
| Baseline | 0 | 5 | 9 | 13 | 19 | 2/8 |
| Momentum supervision | 0 | 9 | 13 | 16 | 8 | 5/8 |
| Explicit response | 9 | 16 | 18 | 19 | 2 | 7/8 |

At budget 16, explicit response retained all 13 successes from momentum supervision and added five. Compared with baseline, the increases were City 2/4 to 4/4, Hall unchanged at 1/1, Quarters 3/7 to 6/7 and Town 3/7 to 7/7. The last Quarters goal needed rank 36. All eight matched pairs were solved by rank 64.

| Development planner | First choice | Top 7 | Top 16 | Top 64 | Median first robust rank |
|---|---:|---:|---:|---:|---:|
| Analytic motion | 1 | 2 | 5 | 14 | — |
| Baseline | 3 | 6 | 11 | 16 | 37.5 |
| Momentum supervision | 4 | 11 | 14 | 20 | 15.5 |
| Explicit response | 11 | 19 | 20 | 21 | 3 |

Development results show a less decisive advantage at the largest budget. Relative to momentum supervision, explicit response gained three goals and lost two at 64. Seven of the 28 development goals stayed unsolved.

**Independent verification.** The standard evaluator matched every count. A [fresh simulator replay](../../../sandbox/pilot/unfamiliar/replay-response.mjs) also executed the sorted plans until the first three-rate success or 64 tries, without using cached winners to decide when to stop. All 141 model–goal first-success ranks through 64 matched, including failures. On the 19 test goals this required 582 plan checks for baseline, 376 for momentum and 86 for explicit. That is an 85% reduction in checks from baseline, with each check running all three rates. The [replay log](replay.json) records the first successful plan and per-rate endpoint distances. Neural inference and elapsed search time are outside this count.

## What changed physically?

| Test metric | Baseline | Momentum | Explicit |
|---|---:|---:|---:|
| Median transfer direction error | 70.0° | 45.7° | 26.5° |
| Median predicted / true transfer magnitude | 35.3% | 77.3% | 93.1% |
| Median transfer vector error | 1.37 N·s | 1.24 N·s | 0.76 N·s |
| Largest velocity response in correct step | 233/832 | 570/832 | 605/832 |
| Mean endpoint error on 1,457 hits | 61.1 cm | 62.1 cm | 46.1 cm |
| Mean endpoint error across all schedules | 33.6 cm | 36.4 cm | 30.8 cm |
| Both-body trajectory error | 24.1 cm | 26.3 cm | 24.2 cm |
| Pair detection average precision | 68.5% | 70.4% | 54.2% |
| Pair detection F1 | 64.3% | 66.9% | 55.0% |
| Mean absolute timing error on true hits | 70.2 ms | 75.8 ms | 109.0 ms |

The transfer rows use 1,395 test impacts with at least 0.25 N·s of net target response, compared against matched simulations with ball-to-ball collisions disabled. Magnitude is a median ratio, not a percentage of correct predictions. The response-step subset requires at least 300 ms after the impact. Both figures and the contact classifier use the [previous definitions](../afterimage-mesh-impact/README.md).

The explicit variant improved target motion following a hit and ranked useful actions much earlier. Its event outputs became less reliable for classifying and timing contacts. They now also scale the response, but this comparison cannot establish why detection degraded. Ranking used predicted endpoints alone. Keep the verifier for decisions and avoid treating a predicted contact as proof. A useful next test is to freeze this model and evaluate it on newly sourced imports with a measured end-to-end time budget.

## Experiment

Three independent 5,028,328-parameter runs use the [same locked width-416 pilot](../afterimage-mesh-training/README.md). All three begin from the same weight tensors. The baseline rerun also reproduces the previous 5M checkpoint tensor for tensor. Each run gets 48 procedural meshes, 192 starts, 24,576 trajectories and 7,746 pair hits. Training uses seed 473, the same six permutations, 128 branches per update, 1,152 AdamW steps, BF16 autocast, peak learning rate 0.0003, 64 warmup updates, cosine decay and global gradient clipping at 1. The final checkpoint is used without selection. The records for [baseline](baseline.json), [momentum](momentum.json) and [explicit response](response.json) include initial parameter hashes, batch order, data digest, training histories and checkpoint hashes.

* **Baseline** uses the [existing objective](../../../afterimage_wm/train_mesh_comparison.py) for trajectories, spin, pair events and static contact. Predicted event logits are readouts only.
* **Momentum** uses the baseline network and adds one [supervision term](../../../afterimage_wm/train_response.py). At each of eight steps, subtract the target velocity of the no-action branch from that of each alternative, then multiply by the target's mass. Fit this vector to the same difference in the stored simulator traces. The reference action is present in each batch and never contacts the other ball. Smooth L1 uses a transition at 0.25 N·s. The loss weight is one, plus four for steps where the reference transfer changes by more than 0.25 N·s, plus two when its magnitude exceeds 0.25 N·s. The target measures net action-induced momentum, including effects of the environment. It cannot isolate the instantaneous pair impulse.
* **Explicit** keeps exactly that extra supervision and adds a [two-sphere response](../../../afterimage_wm/collision_response.py) to the transition. Existing pair logits supply a soft timing estimate and the sigmoid of the peak logit gates impulse strength. The estimated onset mixes 75% swept sphere entry time with 25% probability-weighted bin time. Sphere centers give a contact normal. A smooth proximity gate reduces distant interactions. Relative closing speed, inverse masses and restitution give the normal impulse. Contact slip including spin determines a friction-limited tangential impulse. Apply equal and opposite pair impulses, update spin, then integrate the change over the remaining time. The existing learned residual and gravity remain active. Only the added pair term enforces linear momentum balance. No parameter or simulation query is added.

Comparing momentum with baseline tests the supervision change. Comparing explicit with momentum tests the added response under that supervision. This three-arm design cannot separate a response-only effect without the extra loss. The response assumes two dynamic homogeneous spheres. No motor, articulated body or moving mesh was added to the pilot.

## Scoring and scope

The [original scorer](../../../afterimage_wm/score_mesh_comparison.py) predicts every one of 3,553 schedules for the same four starts on each of ten imported worlds. For each goal it sorts by predicted 3D endpoint distance, using schedule index to resolve ties. A goal counts if one of the first K actions reaches the 14 cm region at 1.2 s under all three corrected solver rates, 120, 240 and 480 Hz. The contact classifier threshold maximizes development F1 separately per arm and has no role in ranking. [Delivery v2](../../../sandbox/pilot/unfamiliar/delivery-v2/README.md) independently verifies the saved shortlists. The [impact diagnostic](../afterimage-mesh-impact/README.md) is run separately after ranking and uses simulator corrections only for diagnosis.

City, Hall, Quarters and Town were excluded from fitting. Their 19 goals share 11 retained initial states, including eight pairs of goals. The earlier diagnostics on these worlds motivated this design, so this is a comparison on a reused test panel. One seed and four worlds are insufficient for a general superiority claim. The six development worlds have 28 additional goals. No editor checkpoint was replaced.

## Reproduce

Prepare the [width comparison](../afterimage-mesh-training/README.md) and [impact replay inputs](../afterimage-mesh-impact/README.md) first. In the repository root, the commands below regenerate this experiment's local files and evidence.

```powershell
.\.venv\Scripts\python.exe -B -m afterimage_wm.check_response
.\.venv\Scripts\python.exe -B -m afterimage_wm.train_response
.\.venv\Scripts\python.exe -B -m afterimage_wm.score_response
node sandbox/pilot/unfamiliar/check-mesh-planning.mjs --response
node sandbox/pilot/unfamiliar/replay-response.mjs
.\.venv\Scripts\python.exe -B -m afterimage_wm.view_response
```

The checkpoints and saved predictions are under `runs/mesh-response-v1`. The three state dictionaries have identical shapes. Use `train_response.build(arm)` with the matching arm name when loading a checkpoint. Using the baseline class for the explicit weights would silently omit the response.

