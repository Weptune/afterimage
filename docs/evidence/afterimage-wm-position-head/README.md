# Experiment A · Can a position head recover useful decisions from a frozen world model?

**The new head improved the original planner by 293 exits on the new layouts. It finished 172 exits behind the small supervised predictor and 29 behind the earlier ridge decoder.** The main limitation is generalization of the learned position estimate. There is no measured advantage over applying the same head to the initial image features with the push supplied.

[Interactive comparison](comparison.html) · [Detailed results](summary.json) · [Training and selection record](locked.json) · [Evaluation hashes](predictions.json) · [Head implementation](../../../afterimage_wm/position_head.py)

## Results after model selection

The earlier 64 layouts were already used for [Milestone 1](../afterimage-wm-puck-position/README.md) and the [diagnostics](../afterimage-wm-position-trace/README.md). The new 64 layouts use a separate seed, 18121602. Only this latter set was previously untouched. Both evaluation sets have 256 distinct decisions. Each selected aim is executed at −5, 0 and +5 mm. A model cannot change its choice between offsets. The two sets differ in solvability.

| Policy | Earlier exits / 768 | New exits / 768 | New success | New lateral MAE |
|---|---:|---:|---:|---:|
| Original world-model planner | 201 | 227 | 29.6% | — |
| Center | 263 | 253 | 32.9% | — |
| Calibrated image rule | 505 | 455 | 59.2% | — |
| New head on combined grid | 395 | 431 | 56.1% | 31.49 mm |
| **New head on branch difference** | **541** | **520** | **67.7%** | **21.06 mm** |
| Same head on initial DINO | 563 | 548 | 71.4% | 20.88 mm |
| Same head on reference grid | 564 | 554 | 72.1% | 21.13 mm |
| Earlier spatial ridge decoder | 556 | 549 | 71.5% | 18.96 mm |
| Calibrated linear fit | 647 | 679 | 88.4% | 6.32 mm |
| Small supervised predictor | 655 | 692 | 90.1% | 3.56 mm |
| Best available aim in hindsight | 670 | 705 | 91.8% | — |

The paired 95% intervals use 10,000 whole-layout bootstrap draws. On the new set the branch head gained 38.2 percentage points over the original planner (+31.6 to +44.5). It trailed the small predictor by 22.4 points (16.4 to 28.5) and the earlier spatial ridge decoder by 3.8 points (1.2 to 6.4). Its comparison with initial DINO was −3.6 points (−8.1 to +0.8). These comparisons are for the fixed models and same simulator distribution. No new architecture or efficiency claim follows.

### Where the gap comes from

- The branch head reached 3.16 mm lateral error on training data, 17.65 mm on development, 17.64 mm on the earlier evaluation and 21.06 mm on the new layouts. Its new forward X error was 10.09 mm and mean 2D error 25.48 mm. Only 87/256 lateral estimates were within 10 mm, versus 252 for the small predictor.
- On normal strokes it achieved 482/576 versus 576/576 for the small predictor. On short strokes it achieved 38/192 versus 116/192. It selected optimal aims on both sides of 58/112 geometry contrasts and 61/100 push contrasts, versus 104 and 91 for the small predictor.
- Exchanging position estimates between different starts with identical commands reduced exits to 25/768. Using the fitted push-only term gave 116/768. The branch head uses visual distinctions even though it lacks precision.

## What changed

The epoch-20 B1.6 pilot and DINOv2 ViT-S/14 stayed frozen. Cached features and weights were verified against their SHA-256 records. Only the position heads were fitted. The primary head reads the hidden branch grid minus its home-command reference immediately before the follow-up shot. It uses the fixed camera and home command to sample nine neighboring tokens around the nominal start. No measured puck coordinates, RGB detector outputs or simulator results enter its forward pass. The small supervised predictor uses a calibrated RGB puck detector, which gives it a different input representation.

Each head fits a linear term on three first-push command coordinates and learns a visual correction to predict hidden X and Y in millimeters. It aims at the nearest of 25 nominal offsets to predicted Y. This changes both supervision and shot selection relative to the original outcome planner. The measured gain includes both changes. The original planner remains available.

The fits use 256 situations on the original 64 training layouts. Two designs, four feature sources and five initializations produced 40 heads. Each received 300 full-batch AdamW steps. We chose the design by mean absolute lateral error of the five-model branch ensemble on the 16 development layouts. A shared token projection gave 20.25 mm. The selected flattened 3,456 → 32 → 2 head gave 17.65 mm with 110,690 trainable parameters per seed. We applied the same design to every control, with separate fitted weights. All five selected seeds are saved here. Individual branch heads scored 510–524 exits on the new set. The original Milestone 1 weights were reloaded unchanged.

### Standalone inference

The main comparison preserves the original 51-candidate batch shapes, reading the common branch state before the second shot. The standalone path runs only the first push and delay, with one branch per situation. The two paths produced identical grids in the matched-shape check on the first new layout. Using one branch changed 7/256 rounded choices and gave **518/768** exits at 21.05 mm MAE. The two paths are close but not bit-identical. No timing claim was tested.

```python
from afterimage_wm.position_head import imagined_prefix, load_heads, recommend
heads = load_heads("docs/evidence/afterimage-wm-position-head", "delta", "wide")
# net is the frozen B1.6 pilot in eval mode. Use the first image's DINO grid
# [batch,196,384], home [batch,2] and push through delay [batch,time,2].
branch, reference = imagined_prefix(net, z0, home, first)
xy_mm, aim_mm = recommend(heads, branch, reference, home, first)
```

## Reproduction

Run from the project root with the B1.6 data, earlier traces, pilot, local DINO and Milestone 1 weights. Use a new output folder. All 64 new families were independently replayed. We verified the backbone hash before and after training and evaluation. All 61 gate tests passed.

```powershell
$out = 'runs/gate-b16-position-head-reproduction'
.\.venv\Scripts\python.exe -B -m afterimage_wm.build_position_holdout --root "$out/holdout"
.\.venv\Scripts\python.exe -B -m afterimage_wm.fit_position_head --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.eval_position_head --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.score_position_head --out $out
.\.venv\Scripts\python.exe -B -m afterimage_wm.view_position_head --out $out
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py'
```
