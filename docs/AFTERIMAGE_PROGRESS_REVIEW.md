# Afterimage progress review · 18 December 2026

**Keep the simulator, the intervention tools and the idea of sharing work across imagined futures. Stop optimizing layout 08. I would not rent GPUs for a larger version of the current training recipe.** The strongest evidence so far concerns how a trained network makes a decision in one scene. We have little evidence of useful planning across scenes, and no demonstration of a competitive speed advantage at equal accuracy.

[Open the recorded comparison](evidence/afterimage-wm-joint-stability/compare.html) · [Read the experiment report](evidence/afterimage-wm-joint-stability/README.md) · [Inspect the development measurements](evidence/afterimage-wm-joint-stability/development.json) · [Browse earlier project evidence](AFTERIMAGE_EVIDENCE_MAP.md)

## What changed my assessment

We ran three changes with the same architecture. Each had two imagined executions and one observed execution, compared with three saved controls. In all nine new fits, the weights came from the same parent. Repeats used the same seed, so we can assess repeatability under numerical variation only. We evaluated update 100 in every run, including the failures.

| Policy or checkpoint | New aiming positions on layout 08 | Standard menu on 16 other layouts |
|---|---:|---:|
| Original imagined run previously highlighted for 12/12 | 11/12 | 54/192 |
| One-third learning rate, imagined run 2 | 12/12 | 53/192 |
| Input projection and attention only, imagined run 1 | 12/12 | 36/192 |
| Parent model in imagined mode | — | 66/192 |
| Always aim at center | — | 70/192 |
| Calibrated geometry from the image and command | 10/12 | 119/192 |
| Best available shot with simulator hindsight | 12/12 | 166/192 |

Each decision is executed with three small aiming errors. A local 12/12 means four decisions in one scene. The 192 executions on development come from 64 decisions grouped into 16 layouts. The layouts have been used for development before. The two columns use different aim menus. Compare methods within a column. The two new local winners also scored 12/12 on the standard menu in layout 08, so the weakness carries over when the menu is held fixed.

- **Learning.** The model can use both starting position and proposed push to recommend a successful shot at previously unused coordinates. A lookup of four preferred aim regions could also pass this local test. We have no evidence that it learned a transferable collision law.
- **Consistency.** No approach sustained all four correct choices on both exact menus over the final five checks. A lower learning rate had the most perfect checks. Training input and attention alone got 101/120 exits on new aims in the final window, versus 99/120 at the lower rate. Those checks repeatedly test the same four situations. No reliable winner emerged. Every final observed model solved just two of four situations on the full exact menu.
- **Mechanism.** Across all eight final imagined models, swapping spatial differences between the two pushes moved 32/32 choices to the other push's recommendation. Exits fell from 72/96 to 18/96. Swapping private memory slots changed 0/32 choices. These interventions locate a decision pathway in this scene. Even the worst-performing fit followed the donor, so the pathway alone cannot explain success.
- **Generalization.** All twelve local fits scored below the parent in the corresponding mode. Specializing to one layout can predictably hurt transfer. The more serious evidence comes from the earlier 64-layout pilot, which beat center by only one execution out of 192, and the eight-layout failure even on its own training examples.

## How much is a scale problem?

The current 5.5-million-parameter model can represent a solution for this one scene. We have no controlled size sweep, so we cannot estimate how much additional capacity would help. The strongest reason to delay scaling is that the current training signal can reward distinguishing two histories without teaching the model which shot will work in a new layout. More compute could fit that distinction even better while leaving the decision problem intact.

A small team can still test a narrow architectural hypothesis. [LeWorldModel](https://arxiv.org/abs/2603.19312) reports useful results with a model of about 15 million parameters. That is evidence that small-scale world-model research is possible on some tasks. It gives no estimate of the GPU hours or expected accuracy for Afterimage.

Before investing, I would run a cheaper diagnostic on the existing multi-layout data. Ask a small supervised predictor to estimate the hidden puck's position after the push using the same permitted image and command inputs. Simulator positions would be training targets only. Measure position error on development layouts and whether using the estimate actually improves shot selection over the calibrated rule. Compare with a version given the true position at the cut as a diagnostic ceiling. If even the ceiling fails, inspect other physical variables and the shot scorer first. If only the learned estimate fails, isolate perception and dynamics. A successful predictor would give the architecture a serious low-cost competitor and a measurable intermediate target.

## What was actually built

The concrete feature is a simulator-backed test of an action-conditioned latent world model. A person can ask what happens to the best follow-up shot when the first push changes while the puck is hidden. The scoring code commits to the model's choice, then looks up exits under perturbed execution in an independently generated simulator replay. Today's interactive comparisons are recorded decisions. The live, fresh-scene version remains unproven.

The model runs one dense reference trajectory per history. It uses that reference for attention, updates 32 of 196 spatial tokens per branch, carries the branch's spatial differences across steps, and also maintains private memory slots. This is a real implementation. It still materializes full spatial grids and performs full-grid operations in each branch. Updating 32 tokens does not mean the full workload is 32/196 of dense.

### Which evidence should we trust?

- **Early speed result.** In the [B1 timing study](evidence/afterimage-wm-gate-b1/README.md), 256 parallel 19-step rollouts took 650 ms versus 1,992 ms for our dense memory model on the laptop GPU. At 16 branches the sparse implementation took 287 ms versus 124 ms dense. These implementation timings do not establish a speed advantage for a 25-aim planner starting from a camera frame. The early benchmark also had a [command-sign shortcut](evidence/afterimage-wm-gate-b15-diagnostics/README.md) that solved all 192 paired imagined training trajectories.
- **A better measurement.** The [revised benchmark](evidence/afterimage-wm-gate-b16/README.md) crosses starting positions, actions and aim. It separates hitting the puck from bringing it out. This made real failures measurable. The [data pilot](evidence/afterimage-wm-gate-b16-pilot/README.md) and [eight-layout training](evidence/afterimage-wm-gate-b16-eight-ranked/README.md) did not produce reliable decisions. In the latter, zero of 13 necessary geometry contrasts were solved even on the training examples. With privileged actual terminal features, the [earlier readout](evidence/afterimage-wm-gate-b16-eight/README.md) solved 12/13. That implicates the rollout.
- **A causal result.** For one [selected imagined fit](evidence/afterimage-wm-mechanism/README.md), exchanging spatial differences across pushes reversed every recommended shot. Exchanging private slots preserved them. This identifies a route by which action history influences decisions in that fit. It does not prove the representation stores metric position or that it generalizes to new dynamics. The route differed from the old shortcut-heavy benchmark.

## What the field already has

The following is a targeted comparison with existing papers. A distinct implementation can still provide a useful engineering contribution. These results come from different tasks, hardware and evaluation protocols.

| Prior work | Existing overlap | What Afterimage would need to show |
|---|---|---|
| [ProbeShare](https://arxiv.org/abs/2611.24229) | Uses probe rollouts shared among nearby action candidates. | A persistent state per branch improves decisions when a small action change flips contact, at equal total inference time. |
| [Scope-WM](https://arxiv.org/abs/2609.33218) and [DDP-WM](https://arxiv.org/abs/2602.01780) | Concentrate model computation in relevant parts of the scene and update the rest more cheaply. | A gain over a competitive sparse baseline from sharing across branches, isolated from generic token reduction. |
| [MemJEPA](https://corl2026-memory.github.io/papers/051.pdf) and [Counterfactual Latent World Models](https://arxiv.org/abs/2609.05834) | Memory for planning under occlusion and counterfactual supervision that distinguishes similar-looking states. | A measured advantage over compact recurrent prediction, including situations that require both geometry and action history. |
| [Differential sparsity in planning](https://arxiv.org/abs/2611.22483) | Organizes candidate sequences around shared references for hardware efficiency. | An advantage on ordinary GPUs for the specific planning workload. |

This search does not settle priority for the exact combination. The broad ideas of efficient planning, remembering occluded objects, comparing counterfactual futures and sharing computation across candidates already have precedents.

## Where I would spend the next experiment

**Test whether preserving a separate state for each imagined future helps precisely when nearby actions have different consequences.** Use the simulator to label nearby action pairs that straddle a hit/miss or exit boundary. Include smooth regions too. Withhold all labels from planning, keep the scene split fixed, and lock decisions before scoring.

1. Compare a compact recurrent predictor, a dense model, a simple interpolation baseline using a few probe rollouts, and the shared-reference model with and without persistent spatial differences. The interpolation control alone cannot establish a win over the published ProbeShare implementation.
2. Use independent layouts, matched input histories, the same candidate budgets and several independent training runs. Measure success and regret on all scenes, including the boundary subset. For histories involving a proposed push, include a check that swapping the branch state moves decisions in the donor direction.
3. Report latency from image to decision, incremental cost per additional candidate, peak memory and the accuracy–latency curve. Measure at the actual menu size and at larger populations. Cache the identical prefix for all eligible methods. Test against the calibrated image rule wherever it applies.
4. Use the [existing project targets](AFTERIMAGE_NEXT_PLAN.md) as proposed go/no-go criteria. A practical advantage needs a gain over the strongest simple baseline on new scenes. An efficiency claim needs comparable success with a meaningful speedup against a competitive model. Separate training layouts, development and a final untouched evaluation. If a cheap planner matches the decisions at lower latency, retire the claim for this workload.

The most compelling demo would let a visitor choose a scene, change a push by a few millimeters, compare a predicted band of successful aims with the previous band, and execute either shot. Reveal simulator truth after both recommendations are locked. Show failures, live timing and a rolling score. A model that only memorizes one scene cannot support this promise.
