# Afterimage · Gate B1.5 development benchmark

17 December 2026 · phase 1 · based on `04a0d27` · no training, fitting or checkpoint updates

**Decision.** The revised test distinguishes visual geometry, action choice and contact versus successful exit. The saved models do poorly at choosing a second shot on these new scenes. Keep this as a development benchmark and the calibrated RGB control as a baseline. A larger run on the original task would not address the observed problem.

![Action selection results and example layout](decisions.png)

## What counts as success

For a stationary hidden puck, recommend a second shot that brings it out the far side of the bridge. Evaluate 25 nominal offsets from −120 to +120 mm in steps of 10 mm. Each shot is executed at −5, 0 and +5 mm relative to its aim. Adjacent shots share an endpoint, giving 51 unique commands per decision. A model chooses the aim with the highest average predicted exit score over its three executions. Ties go to the closest to center, then the lower offset. Score the realized fraction of exits at the selected aim. A method that aims at a specified offset is evaluated with the same errors.

The puck must end at least 20 pixels visible with its center more than 13 cm past the bridge center along +x. Substep contact is scored separately. The end state is synchronized before reading position and segmentation. This score measures the consequences of a selected action. Direct comparisons to B1's pair classification accuracy or the previous 1,800-shot contact test would be misleading.

## Development results

16 independent layout draws, four crossed contexts per layout, one existing model seed (1729). The same 64 decisions are evaluated twice. **Imagined** supplies the first image, home control and proposed actions only. **Observed** supplies images 0 through 6 and their controls, then rolls out the silent delay and second shot. Each history has a private zero-action reference. Both protocols use the same actual push commands and shot menus. A single action-only GRU result applies to both.

| Method | Imagined success | Observed success |
|---|---:|---:|
| Best available, simulator hindsight | 100.0% | 100.0% |
| Calibrated RGB geometry | 81.8% | 81.8% |
| Always aim at center | 43.8% | 43.8% |
| Lane rule, ±70 mm | 40.6% | 40.6% |
| Saved action GRU | 32.8% | 32.8% |
| Dense with slots | 40.1% | 31.8% |
| Dense without slots | 42.2% | 32.3% |
| Strict reset with slots | 41.7% | 27.1% |
| Active-only with slots | 38.0% | 24.0% |
| Persistent without slots | 31.8% | 23.4% |
| **Persistent with slots (Afterimage)** | **34.4%** | **39.6%** |
| Same checkpoint, slots erased before second shot | 27.6% | 30.2% |

The camera control locates the orange puck from frame zero, projects its centroid onto the table using the known camera, and estimates a straight-line trajectory from the lateral waypoint and puck radii. It uses apparatus-specific constants, including the fixed bridge-to-home displacement. Its color threshold was widened during development after a bright image caused detection failure. It never reads simulator poses or hidden positions. This is a specialized benchmark control, not evidence of general camera transfer.

Afterimage's imagined mean success was 34.4% (layout bootstrap interval 24.5–43.8%). The gap to the RGB control was −47.4 percentage points (paired interval −58.3 to −37.0). The gap to dense with memory was −5.7 points (−13.0 to +1.6). The sample does not resolve the relative quality of these two neural architectures. Erasing memory lowered imagined success by 6.8 points, with an interval spanning zero. Erasure leaves other state, including the reference, intact. All intervals are descriptive 95% percentile intervals over 10,000 resamples of complete layouts. No independent final test split has been opened.

## How the test distinguishes causes

Two visible initial puck positions are crossed with two first pushes. The starting positions change laterally while all commands, camera, illumination, distractors and home stay fixed within a geometry comparison. Push comparisons share their starting image. Power, speed, positions and lighting vary continuously across families. Delay lengths are 4, 6, 8 and 12 steps, four families each. All four contexts share the same 25-shot menu. The generator filters only for valid observable entry, first contact, hidden stationary delay and matching pixels before shot scoring. No family was rejected in this run.

| Diagnostic | Change starting position only | Change first push only |
|---|---:|---:|
| Matched comparisons | 32 | 32 |
| Different sets of nominal exits | 32 | 32 |
| No shared optimal aim | 32 | 24 |
| Reusing the other context's chosen oracle shot gives zero exits, both directions | 60/64 | 47/64 |
| Afterimage changed its chosen aim in imagined mode | 11/32 | 32/32 |
| Afterimage changed its chosen aim in observed mode | 5/32 | 9/32 |
| Highest possible success with a single shared choice within each pair | 53.1% | 69.3% |

The maximum over any two fixed aims, with a hindsight oracle picking the better one for each context, was 70.8%. Restricting that oracle to ±70 mm gave 49.5%. All 64 decisions had a fully reliable solution. There were no impossible scenes in this draw, so abstention remains untested. Of 3,264 unique simulator outcomes, 1,204 involved contact and 932 yielded exits. There were 272 contacts without an exit. Both-hit and both-miss examples were retained.

On average across nominal aims, changing only visible geometry moved the imagined model's predicted exit scores by just 0.77 percentage points in absolute value. Its average score at the recommended aim was 99.7% versus 34.4% realized success. These scores are badly overconfident here. Model weights were learned on the narrower two-lane task. This result cannot isolate whether the cause is the representation, training distribution, readout or dynamics.

**Example from layout 01.** With push 1, the optimal range moves from −120 through −80 mm to −30 through +20 mm when the visible starting puck moves about 12 mm. Afterimage selects +20 and +10 mm respectively. The RGB control selects −80 and −10 mm. With push 2, Afterimage selects +90 mm in both contexts. Only the second works.

## Reproduce

Run from the repository root in the project Python environment with cached DINOv2-Small source and weights, MuJoCo and local `runs/gate-b1/ckpts`. No network fetch, optimizer or training step is used. The generator requires an empty destination. Change the root consistently for a fresh run.

```powershell
$root = 'runs/gate-b15/reproduction'
.\.venv\Scripts\python.exe -B -m afterimage_wm.build_gate_b15 --root $root --families 16 --seed 151217
.\.venv\Scripts\python.exe -B -m afterimage_wm.eval_gate_b15 --root $root --erase
.\.venv\Scripts\python.exe -B -m afterimage_wm.score_gate_b15 --root $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.plot_gate_b15 --root $root
.\.venv-cpu\Scripts\python.exe -B scripts/check_gate_b15.py --root $root
.\.venv\Scripts\python.exe -B -m afterimage_wm.replay_gate_b15 --root $root
```

Generation took 23 s and about 4 MB. Frozen encoder and probe setup plus encoding took about 4 s. All model evaluations together took about 138 s of inference-loop time on this RTX 3050, excluding load time. These are batch audit costs, not interactive latency measurements. The full development output is about 4.7 MB. Each prediction file records weight hashes, model timing and columns in its JSON sidecar. No future labels are needed for inference.

The independent replay starts from reset for every command. All 3,264 outcomes and final coordinates agreed with the cached cut-state runs, with zero maximum coordinate difference. All 544 sampled silent frames passed segmentation and exact RGB checks. The NumPy checker reconstructed 1,408 method decisions. The earlier A.5 and B1 verifiers still pass. The optional checkpoint test in `tests/test_gate_b15.py` checks order and unavailable frames on development layout 01.

## Files and next decision

- [Per-method scores and paired intervals](summary.json)
- [Successful and optimal shot offsets in mm](intervals.csv)
- [Every chosen shot, outcome and regret](choices.csv)
- [Dataset parameters, validity checks and input hashes](dataset.json)
- [Archived inputs, simulator truth and raw checkpoint predictions](dev-results.zip)

Use the extracted directory with the verifier to check archived scores without launching any model. The archive excludes weights. Independent fresh families should be reserved for any later comparison. Before architecture changes, the next useful experiment is to isolate how much starting-position information survives the visual encoder and how much reaches the predicted exit scores. The calibrated RGB baseline is a demanding reference for that test. No training has been scheduled.
