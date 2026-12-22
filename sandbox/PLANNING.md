# Shared action proposals

The local sandbox offers **Action proposals · experimental** in both search menus. The same [model](../afterimage_wm/gen2/proposal.py) and [planning code](../afterimage_wm/gen2/planning.py) generate and rank bounded control sequences on the local machine. That mode uses zero neural corrections, a local linear response and diverse sampling. **Guided + frozen scorer · experimental** in the Rapier editor uses the existing mixed-source launch checkpoint. Neither mode updates weights.

## Try it

Use the [sandbox setup](README.md) with the project Python environment and PyTorch. Run `npm start` in `sandbox`. The proposal worker prefers CUDA and can use CPU if CUDA is unavailable. A cold start can take several seconds. The standalone offline HTML keeps its existing searches.

- **Rapier and imported 3D worlds** — Open a saved world or import GLB, glTF, OBJ, FBX, STL, PLY, DAE or 3MF. Use **Open world** for fixed triangle scenery and add a dynamic ball, or **Add object** for a movable convex collider with volume. Choose **Explore futures**, select a launch object, enter a goal such as “Travel at least 1 m”, then select **Action proposals · experimental** and run the search. Try “Hit the bumper” with [Slide.afterimage](examples/Slide.afterimage). Only simulated launches appear as paths. The selected result must match a second replay before application.
- **MuJoCo** — [Open the sweep arm](http://127.0.0.1:4176/#mujoco) or load an actuated MJCF with its assets. Choose **Actuator controls**, set three stages and select **Action proposals · experimental** under the prompt. Try the existing sweep-arm prompt with 96 trials. The current cursor frame is the branch point. A successful recipe must pass the native timeline replay. A failed or cancelled search leaves the timeline intact.

| Property | Rapier editor | MuJoCo editor |
|---|---|---|
| Action | One launch in speed, heading and vertical velocity | Three held actuator vectors |
| Probe observations | Three positions and goal errors from a frozen snapshot | Three tangent displacements and goal errors from the cursor |
| Proposal count | 4,096 | 4,096 |
| Trials | 16, 32 or 128 including probes and original | 2–129 including hold, plus probes |
| Native probes | 1 + 2 per varying control, usually 7 | 1 + 6 per basis direction with one possible stronger retry, up to 73 |
| Verification | Rapier at 120 Hz with the editor's collision events and predicates | MuJoCo at the model's timestep with the native scenario monitor |

With 32 Rapier trials and three varying controls, Action proposals measures seven probes, reserves one original launch and verifies up to 24 new launches. Each probe is itself a selectable, replayable launch. **Find one** stops on the first passing change, even during measurement. MuJoCo cursor search places successful probe controls at the front of the native verification queue. The separate hold and replay checks still apply. Probe counts and trial budgets differ across engines.

### Guided scoring on imported worlds

The [action generator study](../docs/evidence/afterimage-cross-engine/generator.md) tests a separate learned generator with frozen scorers. [View results by world and seed](../docs/evidence/afterimage-cross-engine/generator-results.html). It is an offline benchmark and leaves the editor defaults intact.

Choose **Guided + frozen scorer · experimental** under **Search method**. At 32 trials it checks the original, 15 guided launches and up to seven probes. It builds up to 96 distinct refinements around the best observed paths and keeps nine for native verification. The split adapts to the chosen budget and number of active axes. Only normalized controls and numeric observations go to the local Python service. The server loads `artifacts/cross-engine/mixed-12071.pt` and checks it against the training record. A score cannot certify a win. Find one can bypass inference entirely. If ranking fails, the editor keeps the native trials already measured.

The [frozen comparison](../docs/evidence/afterimage-cross-engine/guided.md) uses a 23-launch limit plus replay and all three mixed seeds. From `sandbox`, run `npm run benchmark:guided` with the existing transfer caches and checkpoints or `npm run check:guided` to verify saved winners and statistics. Neither command trains a model.

The [missed-launch study](../docs/evidence/afterimage-cross-engine/miss.md) fine-tunes separate scorer checkpoints for the last five checks. The [interactive results](../docs/evidence/afterimage-cross-engine/miss-results.html) compare them with the original scorers and physical search on 23 imported meshes. Browser defaults and the frozen scorer remain unchanged.

## Extend the planner

The simulator owns imports, control units, snapshots, goal interpretation and replay. The common planner fits finite differences, samples controls, forecasts three observations and picks a diverse shortlist. It never evaluates a simulator-specific success predicate.

For Python, implement the two methods of [Backend](../afterimage_wm/gen2/planning.py). See the [standalone linear example](mujoco_native/check_planning.py) and the [MuJoCo adapter](mujoco_native/proposal_planner.py).

```python
from afterimage_wm.gen2.planning import ProposalEngine
from proposal_planner import MuJoCoBackend  # sandbox/mujoco_native on sys.path

engine = ProposalEngine(device="cuda")
result = engine.plan(MuJoCoBackend(base, task), count=4096, limit=16)
```

1. Capture one immutable state in `prepare(device)`. Build a reference and sample signed pulses using `sample_response`. Use 1–6 orthonormal directions in normalized control space, 1 or 3 active command stages, and 1–6 goal channels. The command midpoint is zero, with bounds −1 and +1. Errors have shape [rules, 3]. A two-sided tolerance uses absolute error ≤ 1. A one-sided goal uses error ≤ 1. Tangent motion has shape [3, state dimensions]. Direction features have shape [directions, rules, 8], with six actuator descriptors followed by horizon in seconds and a continuous-goal flag.
2. In `verify(ids, commands, exhaustive=...)`, map [candidates, stages, controls] back to the original units. Test in order from the exact same state. Replay the winner independently. Return `verified`, `checks`, `replays` and `selected` with the original candidate ID, plus any native recipe or evidence. A proposed action alone cannot certify a solution.
3. For an external runtime, use the [Rapier adapter](src/proposal.js) as an example. The local worker accepts a version 1 numeric packet with a reference, basis, features, stages, equality flags, amplitude, seed, proposal count and shortlist limit. Samples are ordered by direction, then stage, then positive and negative pulse. Each contains errors and relative motion or null for instability. The response contains normalized commands and candidate IDs with `verified=false`. The browser retains the world, mesh buffers and authoritative replay. Single-launch plans cannot use later control slots.

## Validation and limits

Run `npm run test:planning` in this directory. The [browser test](planning.test.mjs) checks an ordinary Rapier scene, a saved glTF scene with a bumper goal, small import fixtures for all eight formats, launching a GLB object, an impossible MuJoCo goal, a successful sweep and a branch from a nonzero tick. The Python check compares all 96 saved MuJoCo validation choices, rejects invalid packets and exercises the same interface without importing either simulator.

These are compatibility and replay checks. The import fixtures use simple travel goals and do not establish prediction accuracy on arbitrary geometry. The Rapier adapter uses approximate distances to initial targets for guidance. Actual moving targets and event order are checked by the native solver. MuJoCo restricts the proposal space to at most six directions. Neither adapter recovers unobserved physics, scripts or controls from geometry or video.
