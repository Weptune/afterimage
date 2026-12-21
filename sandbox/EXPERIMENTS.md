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
