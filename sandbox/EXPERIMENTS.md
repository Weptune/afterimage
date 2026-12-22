# Experiments and benchmarks

These need the full repository. In a sandbox-only clone run `git sparse-checkout disable` first. Run the commands from the `sandbox` folder after the [setup](README.md). Several of them replace the saved results under `docs/evidence`, so check `git status` afterwards.

## Planning with incomplete physics

The [incomplete-physics experiment](../docs/evidence/afterimage-incomplete-physics/README.md) gives frozen V2 and two conventional estimators one shared motor demonstration per hidden model. Run `npm run benchmark:incomplete` for the experiment or `npm run check:incomplete` for independent replay of the saved evidence.

The [frozen V2 diagnostic](../docs/evidence/afterimage-v2-diagnostic/README.md) traces the context encoder, varies motor pulse duration and swaps mass estimates in native search. Run `npm run diagnose:v2` to reproduce it on CUDA or `npm run check:diagnosis` to replay the saved interventions on CPU.

The saved numbers were recorded on Windows. On Linux the replays give the same solved counts with errors around 1e-12. `check:diagnosis` compares that error exactly, so it stops on Linux after the replay.

## Search on imported models

The [scenario tests](../docs/evidence/afterimage-scenarios/README.md) cover 12 prompts on eight DeepMind Control models. The [search comparison](../docs/evidence/afterimage-scenario-v2/README.md) runs 24 goals with three seeds on eight more. Run `npm run test:scenarios` or `npm run benchmark:scenario-v2`. The second one needs the [V2 setup](GUIDE.md#compare-v2-in-the-editor).

## Unfamiliar worlds

The [physics transfer benchmark](pilot/diverse/README.md) crosses unfamiliar world layouts with hidden physical effects. Run `npm run benchmark:diverse` for the reference data, non-learning controls, replay checks and an offline trajectory viewer at `sandbox/test-output/diverse-v1/review.html`.

The [unfamiliar-world benchmark](pilot/unfamiliar/README.md) is a separate offline tool for testing imported meshes, moving targets and multi-action plans. It includes a local command for user-supplied collision meshes and an optional GPU profiling script.

[Delivery v2](pilot/unfamiliar/delivery-v2/README.md) tests two-step plans on ten imported worlds. Run `npm run benchmark:delivery` after the unfamiliar-world setup to generate an interactive replay of matched development goals.

## Motor estimation, ranking and decisions

Run `npm run check:motor` for the [experimental motor context encoder](../docs/evidence/afterimage-motor-v2/README.md). It uses known controls, optional applied loads and one demonstration to estimate mass, gravity and sliding friction. The neural corrections are untrained. The current estimates come from physical probes and the interactive planner still uses the original methods.

The [four-way training study](../docs/evidence/afterimage-motor-study/README.md) compares two trained readouts against conventional and analytic estimation on held-out mechanisms and actuators. Run `npm run check:motor-study` for saved evidence, `npm run benchmark:motor-study` for a new evaluation with the trained checkpoints, or `npm run train:motor-study` to regenerate the training inputs and retrain all six readouts. The last two commands replace their corresponding study outputs.

The [frozen ranking diagnostic](../docs/evidence/afterimage-ranking/README.md) compares the same 49 actions under all four estimates and hidden physics. Run `npm run check:ranking` to check the saved scores or `npm run diagnose:ranking` for a fresh frozen evaluation on CUDA and five CPU workers.

The [experimental decision planner](../docs/evidence/afterimage-decision/README.md) ranks action sequences, estimates ambiguity, and chooses whether to explore, commit to a proposal or abstain. Run `npm run check:decision` for frozen replay and live MuJoCo tests. This Python API is opt-in. The browser keeps its existing planner.

The [decision head training study](../docs/evidence/afterimage-decision-study/README.md) compares the trained planner with conventional search at the same simulation cap on held-out mechanism families and actuators. Run `npm run check:decision-study` to replay saved submissions, `npm run benchmark:decision-study` to replace the measured results, or `npm run train:decision-study` to regenerate labels and replace the three decision heads.

## Action proposals and cross-engine transfer

The [shared action proposal planner](PLANNING.md) is available in the local browser under **Action proposals · experimental** in both search menus. It ranks 4,096 approximate futures and verifies a shortlist in the active simulator. Use `npm run test:planning` to exercise the adapters and browser imports. Use `npm run check:proposal` to replace the [MuJoCo profiling report](../docs/evidence/afterimage-proposal/README.md). Neither command trains the model.

The [cross-engine training benchmark](../docs/evidence/afterimage-cross-engine/README.md) pairs identical launch tasks in MuJoCo and Rapier, holds out 18 imported worlds and measures replay-verified success under a common simulation budget. [Explore the completed comparison offline](../docs/evidence/afterimage-cross-engine/results.html). Run `npm run build:transfer` for labels, `npm run benchmark:transfer` for untrained development comparisons and `npm run check:transfer` for replay. Only `npm run train:transfer` fits and replaces the nine local checkpoints. Use `npm run evaluate:transfer` to time the frozen models or `npm run verify:transfer` to audit a saved run. The browser planner is unchanged.

## Generalization

[Generalization benchmark](../docs/evidence/afterimage-general/README.md) tests unfamiliar environments, mechanisms and objectives separately in Rapier and MuJoCo. [Explore its coverage](../docs/evidence/afterimage-general/coverage.html).

[GPU launch previews](../docs/evidence/afterimage-launch-preview/README.md) compares previewed shortlists with guided physics on bundled scenes. Run `npm run check:gpu-laptop` on a CUDA laptop, `npm run benchmark:screen` for the comparison alone or `npm run test:screen` for the editor.
