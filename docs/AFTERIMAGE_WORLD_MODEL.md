# Afterimage · A world model for searching unfamiliar rigid-body scenes

**Decision.** Build an action-conditioned graph simulator over live 3D bodies. Use it to forecast trajectories and ordered contacts for many possible actions. Keep action generation separate from prediction, use a goal evaluator to compare futures, and replay shortlisted actions with the environment's own simulator. Start with the 268K-parameter reference on the 4 GB laptop GPU.

**Status.** The [live state adapter](../sandbox/pilot/world-model-state.mjs) and [primitive reference](evidence/afterimage-rigid-design/README.md) now have a [mesh extension](../afterimage_wm/mesh_rollout.py) with shared static geometry and sequential impulses. The [initial RTX 3050 measurements](evidence/afterimage-mesh-rollout/README.md) used random weights. The [controlled training pilot](evidence/afterimage-mesh-training/README.md) trained four widths on procedural meshes. The 5.03M model shortlisted robust plans for 13 of 19 held-out goals at budget 64, with no first-choice solves. The editor still uses its existing physics and search. A learned proposal policy and closed-loop controller remain future work.

The [5M collision-response comparison](evidence/afterimage-mesh-response/README.md) reused that evaluation panel. Adding explicit pair impulses and momentum supervision raised verified top-16 planning from 9/19 to 18/19. Ball-contact F1 fell from 64.3% to 55.0%. This two-sphere prototype remains offline, with exact solver verification.

## The user-facing contract

A creator loads a world and asks which actions lead to an outcome, including prohibited contacts and timing constraints. Afterimage finds a small set of distinct, verified examples, shows what changed and lets the creator edit the scene and search again. A useful demo has two versions of the same machine. Reverse a moving part, leave the goal unchanged, and watch the recommended action and verified contact sequence change.

The first release targets fully observed 3D rigid bodies with known colliders and actuation. There is no requirement for a fixed target, a floor, or a stationary prop. A new mesh arrangement, an unfamiliar material combination and an unknown rule are three different tests. Positions alone cannot reveal hidden scripts, a motor controller or a change in gravity. An import that only contains geometry needs physical defaults or additional metadata. An environment with inaccessible behavior needs observations, a callable simulator or an explicit unsupported result.

## Why separate generation, prediction and verification?

| Observation | Design consequence |
|---|---|
| The [original planner](../sandbox/pilot/STAGES.md) returned identical first rounds in all 96 motion pairs. Every successful shot failed in the reversed world. | Query live velocities, angular motion and material state for every body at every decision. Preserve object identity internally without giving the network names or slot numbers. |
| [Candidate audit](evidence/afterimage-rigid-design/README.md) found a strict solution in the original bank on 12/64 bank-first layouts and 0/64 openings. | A ranker can never select a missing launch. Measure proposal coverage independently and generate new actions. |
| A simple moving closest-approach rule solved 188/192 new variants with refinement, versus 129/192 for the old hybrid. | Keep this inexpensive method as a baseline and possible fast path. Spend learned computation where subsequent contacts, occlusion or delayed actions change the decision. |
| With the intermediate goal and intervention time supplied, using the live state gave 64/64 successes versus 1/64 for a stale first suggestion. | Restore the full state at decision boundaries. Run a separate benchmark in which neither the intermediate goal nor timing is given. |

```mermaid
flowchart TD
    S[Live world and permitted actions] --> A[Body states and collider features]
    G[User goal] --> C[Ordered event and state constraints]
    A --> P[Motion prior and diverse action proposals]
    C --> P
    P --> M[Shared 3D dynamics model]
    A --> M
    M --> F[Body trajectories and pair contact times]
    F --> R[Score outcomes and preserve route diversity]
    C --> R
    R --> V[Replay selected actions in the source simulator]
    C --> V
    V --> O[Verified futures or best misses]
    V -->|Intermediate state or failed attempt| A
```

## 1. Physical state and actions

At each decision, the adapter supplies a full simulator snapshot for exact branching and a public feature view for inference. In the probe the latter has shape `[N,28]`, in SI units.

| Body channels | Contents |
|---|---|
| 0–2, 3–5 | Position and linear velocity in world coordinates |
| 6–9, 10–12 | Unit quaternion XYZW and world angular velocity |
| 13–15, 16, 17 | Collider dimensions, dynamic flag, inverse mass |
| 18–19, 20–22 | Friction, restitution, principal moments of inertia |
| 23–27 | Shape indicators for sphere, box, cylinder, cone and ramp |

Global inputs are a gravity vector and the presence of the sandbox floor at Y = 0. The dynamics model never receives the task, witness action, goal, benchmark seed, file name, stable object ID or future outcome. IDs only align snapshots, actions and event predicates. The adapter reads current poses and velocities from Rapier. The prototype expects one centered primitive collider per body and does not encode joint limits, inertia frame offsets, variable floor materials or a sleep flag. Unsupported mesh geometry raises an explicit error unless the user selected a box collider.

The primitive reference takes a mask plus a replacement velocity `[B,N,3]` for B futures, matching the editor. The mesh extension accepts center-of-mass impulses `[B,T,N,3]` in N·s. Each command changes the current velocity by impulse times inverse mass at its decision boundary. A selected fixed body stays fixed. Lever arms and motors require separate actuator semantics.

The [mesh adapter](../sandbox/pilot/unfamiliar/mesh-inputs.mjs) supplies the fixed triangle collider separately from moving primitives. A session encodes a sparse field of local surface offsets, planes and material once. Every branch samples it at the start, midpoint and end of each predicted ballistic arc. The prototype assumes one uniform material for the mesh. Moving mesh hulls, automatic cache invalidation and learned accuracy remain open. Use the exact collider for verification.

## 2. The shared transition model

**Working reference.** The [PyTorch probe](../afterimage_wm/rigid_probe.py) supports a variable number of unpadded bodies. The batch axis represents alternative futures of the same world. It embeds invariant body properties once, applies the commands, and repeats a shared transition eight times at 250 ms per interval. Internal state accumulates in FP32. Dense layers use FP16 on the GPU.

**Delivery v2 variant.** Eight 150 ms steps cover 1.2 seconds. The 18-tick interval aligns with every command slot at 120 Hz. Each step has four 37.5 ms event bins. The static contact head covers the mesh and optional floor together. The 250 ms and 62.5 ms figures below refer to the original primitive reference.

For every ordered pair, recompute relative position and velocity after each transition. A cue can travel entirely through another object's bounding volume between endpoint samples. Include its closest linear approach over the interval as an explicit feature.

```text
r = position[j] - position[i]
v = velocity[j] - velocity[i]
t_near = clamp(-dot(r,v) / max(dot(v,v), epsilon), 0, dt)
closest = r + t_near * v
gap = norm(closest) - radius[i] - radius[j]
```

The edge carries eleven values, namely r, v, closest, normalized time and gap. Radius is a broad-phase bound. A shared directed message combines the two body embeddings with this edge. Sum incoming messages with square-root normalization. Two width-96 attention blocks exchange global context, without slot embeddings. The reference reuses [the scaling study's Block](../afterimage_wm/profile_scale.py). It encodes orientation and spin even for objects that are unrelated to the prompt.

Predict corrections to ballistic position, velocity, angular velocity and orientation. Update rotations by a normalized quaternion increment. A symmetric pair head emits four contact logits per interval, and a separate head predicts floor contact. Each two-second branch returns eight 13-component states per body and 32 event bins per pair. A second action is applied to the new state at a decision boundary. Exact execution uses the full simulator snapshot, preserving hidden solver state.

**What is still approximate.** Two contacts in one 62.5 ms bin can have ambiguous order. The network also lacks a hard conservation constraint. In the next iteration, split intervals around high-probability impacts, predict time within the bin and estimate paired impulses and contact points. Apply equal and opposite internal impulses, update spin using the inertia tensor, and represent external forces separately. Compare that decoder against the simpler residual head before keeping the extra complexity. Do not certify contacts from predicted distance alone.

**Symmetries.** The current probe checks object reordering, horizontal translation and independent action batching. It does not enforce rotational equivariance. For production, compute relative quantities in local body frames with explicit gravity and floor normals, rotate predicted increments back to the world and make sphere features independent of arbitrary spin-frame orientation. Canonicalize equivalent quaternion signs. Test simultaneous rotations of scene, gravity, floor and action. A gravity-aligned floor limits which transformations remain equivalent.

## 3. Proposing and selecting actions

The following is the proposed controller. The [closest-approach diagnostic](../sandbox/pilot/world-model-motion.mjs) is implemented separately from the editor.

1. Compile a goal to entity bindings, required and forbidden events, deadlines and optional final-state predicates. Encode ordering as a progress state that advances only on a valid event. The exact verifier and the search must agree on which routes count. A shot that hits the goal by clipping the forbidden gate must leave the search running.
2. Start a 128-action batch with 32 low-discrepancy samples over the legal bounds, 32 velocity-aware encounters, 32 perturbations of previous promising paths and 32 free choices from a goal-conditioned proposal module. Reassign unused groups to broad exploration. The counts are starting design choices. Include existing geometry candidates without requiring a named rail or a template label.
3. For the learned module, condition on the set of bodies, allowed actuators and unfinished predicates. Predict a mixture over controlled body, intervention time and normalized continuous command. Sample multiple modes. Include a no-action choice and preserve broad samples so a bad proposal network cannot remove entire classes of routes. First measure the best available success in the generated pool using offline simulator hindsight.
4. Predict futures without the goal, then score multiple goals against the same states and contact bins. Rank by predicted progress, completion, violation risk and action cost. Keep diverse contact orders and one high-uncertainty alternative. For uncalibrated, unsupported or safety-critical events, use exact rollouts. Initial uncertainty estimates should use held-out calibration and model disagreement, not a raw logit as a guarantee.
5. Retain the original limit of 16 exact futures including the unchanged world for one decision. Verify seven alternatives, then use two rounds of four if needed. For sequences, keep a small beam of distinct intermediate states, sample a next actor, command and decision time, and refresh from verified snapshots before committing. Charge every exact branch to the budget. Compare methods at the same **total** budget and wall time. Replay the final action sequence from the original state.

A new goal should not change the physical future for an identical action. A changed velocity should change relevant proposed encounters even before the first exact trial. These are distinct tests.

## 4. Local execution

The full [measurements and instructions](evidence/afterimage-rigid-design/README.md) use the local 4 GB RTX 3050 Laptop GPU. These are warm CUDA Graph times for forward inference only.

| Model | Bodies | Futures × 2 seconds | Median | Peak PyTorch allocation |
|---|---:|---:|---:|---:|
| 268K | 8 | 128 | 5.4 ms | 25 MiB |
| 268K | 16 | 128 | 11.2 ms | 43 MiB |
| 268K | 32 | 128 | 33.0 ms | 113 MiB |
| 268K | 64 | 32 | 28.5 ms | 109 MiB |
| 268K | 8 | 512 | 16.9 ms | 47 MiB |
| 1.94M | 8 | 128 | 13.5 ms | 37 MiB |

Use the small model first. The 8-body eager median was 41.7 ms, so capturing repeated shapes matters. Measure graph capture and transfer separately. The first integration target is an optional local native inference process with one persistent model and bounded graph cache. Keep the HTML-only Rapier path functional without that process. Browser GPU performance and training memory are unmeasured. On a CPU-only device the exact search and motion baseline remain useful.

The dense reference scales quadratically in body count. At 32 bodies the 128-branch forward pass alone already approaches the previous [warm editor latency](../sandbox/pilot/SCENE.md) on easy cases. Bypass learned rollout when the cheap route already passes. For larger scenes, partition static geometry, cache it across branches and chunk action batches. Next test swept bounds over relative motion and a sparse list of plausible contacts. Keep the full dense calculation as an accuracy control. If estimated work or memory exceeds the device budget, reduce the batch or route to exact search. Never drop a fast or distant body solely by current distance.

## 5. Reuse decisions

| Earlier work | Carry forward | Leave behind or revalidate |
|---|---|---|
| [Transfer models](../afterimage_wm/transfer_models.py) | Relative directed messages, shared object weights, matched direct and recurrent heads | Fixed XY schema, object count assumptions and old checkpoints |
| [Scaling pilot](evidence/afterimage-wm-scaling/RESULTS.md) | Attention implementation, inference profiling, separate capacity and diversity controls | The 72-token input and assumptions that parameter count alone delivers transfer |
| [Early geometry](evidence/afterimage-wm-early-geometry/README.md) | Preserve metric precision through every predicted state | A visual backbone on a scene with exact simulator state |
| [Cascade study](evidence/afterimage-wm-cascade-geometry/README.md) | Ordered-contact tests and a parallel direct trajectory baseline | An assumption that recurrence improves decisions |
| [Hidden physics](evidence/afterimage-wm-hidden-first/README.md) and [turn trace](evidence/afterimage-wm-turn-trace/README.md) | Optional demonstration context, swapped clips and strength-response diagnostics | Treating correct direction as correct magnitude. The old context module has incompatible 2D inputs. |
| [Earlier sparse rollouts](AFTERIMAGE_PROGRESS_REVIEW.md) | Share scene encoding across candidate branches and benchmark the full workload | Reusing post-contact states across diverged branches without verification |
| [Sandbox](../sandbox/pilot/STAGES.md) | Rapier, candidate planner, twin fixtures, exact replays, route and intervention controls | Assuming the current goal grammar covers moving targets or arbitrary sequences |

Graph simulation and contact-aware interaction models have established precedents in [Graph Network-based Simulators](https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html), [rigid contact dynamics](https://proceedings.mlr.press/v205/allen23a.html) and [FIGNet](https://arxiv.org/abs/2212.03574). The research question worth testing is whether sharing static scene work across many branches while updating motion-dependent interactions can improve **verified solves per second on unseen worlds**. No novelty or state-of-the-art claim follows from this design.

## 6. What would count as generalization?

**Before fitting.** Freeze new generator seeds, object/mesh identities, physics ranges and goal compositions. Keep mirrored worlds and every action from a scene in the same split. Treat all current reports, including the fresh 192-motion panel, as development evidence. Exclude action witnesses, solver contacts after the cut, file paths, benchmark IDs and goal labels from model inputs. Expose the legal action interface separately. Save failures and the original launch. Check that shuffled IDs, names and colors cannot reveal the answer.

**Future data plan.** Build a common schema from 120 Hz simulator traces. Include rest, misses, grazing impacts, spin, unequal masses, multiple independently moving bodies, rotating blockers, free flight, unstructured clutter and scenes with no designated relay. Generate matched counterfactual trajectories by varying one velocity, material, shape or action at a time. Record all pair contact transitions and target states, including orientation. Split known rigid mechanics from unknown force laws. When a source cannot supply material values, provide a missingness flag and short observed trials. Compare known-state, missing-state and swapped-context conditions on the same worlds.

**Future fitting plan, not run.** First compare direct prediction of the full horizon against recurrent physical updates at similar parameter count and compute. Use normalized robust position and velocity losses, sign-invariant rotation error, angular velocity loss and class-balanced pair/floor event loss. Include multi-step free-running prediction and matched action differences to measure response magnitude. Keep the goal-conditioned proposal objective separate from dynamics. A frozen dynamics checkpoint should answer new goals without retraining. Never select solely by position error.

| Held-out test | Control and pass condition |
|---|---|
| Novel object counts, shapes and layouts | Compare with direct prediction, current geometry and exact search. Report errors by horizon, body count and shape. Keep whole mesh families unseen. |
| Motion and timing | Reverse one velocity while holding everything else fixed. Report first-seven solves, both-twin solves, velocity-swap failures and event-time error. Compare with moving closest approach. A changed logit alone earns no credit. |
| Composition | Hold out entire mechanism orders, including bank then transfer and opening then transfer. Report available solutions in 128 proposed actions, strict success and oracle-to-search gap separately. |
| Autonomous intervention | Withhold the subgoal and decision time. Compare one launch, stale state, prescribed two-step controller and autonomous sequence search. Charge equal total simulator steps. |
| New physics | Hold out force families. Compare no context, correct observations, swapped observations and an identification baseline. Report when the input is insufficient. |
| Consumer deployment | Measure cold and warm click-to-replay median and p95, failures included, GPU peak and calibration by scene size. Include all CPU work, data movement, verification and retries. |

**Proposed release gate.** On sealed scenes, require a paired 95% lower confidence bound above zero for strict solve improvement at equal simulation budget, or a measured latency reduction of at least 20% with solve-rate loss bounded to at most two percentage points. Require separate reporting for moving objects, unseen topology and no-floor scenes. Resample by world or twin pair, repeat learned comparisons across seeds and retain the CPU path on strata with regressions. These are proposed engineering thresholds, not measured results.

The [unfamiliar-world benchmark](../sandbox/pilot/unfamiliar/README.md) checks unhinted timing, reversed velocities, swapped imported colliders and terminal delivery. The [solver audit](../sandbox/pilot/unfamiliar/ACCURACY.md) reduced timestep drift and exposed a mismatch between the original goal generator and current dynamics. Keep the historical labels separate. Check action coverage and stability before using simulated plans as training targets.

