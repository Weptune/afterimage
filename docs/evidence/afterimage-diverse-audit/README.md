# Frozen Afterimage audit against diverse-v1

**The largest blockers are the state representation and the path from a demonstration to the dynamics.** The current contact predictor can forecast a useful subset of sphere interactions on triangle meshes. It cannot ingest any of the new environment families intact. Even with perfect weights, a deterministic predictor receiving the same world and action in two settings cannot choose different actions for them.

[Results by law, scene and condition](summary.json) · [Benchmark](../../../sandbox/pilot/diverse/README.md) · [Forward audit](../../../afterimage_wm/audit_diverse.py) · [Independent scoring](../../../sandbox/pilot/diverse/audit.mjs) · [Hypothesis comparison](../../../sandbox/pilot/diverse/audit_laws.mjs)

## What actually ran

The subject is the latest experimental Python/CUDA world model on the RTX 3050 Laptop GPU. The interactive sandbox uses Rapier for playback, with a separate optional shot ranker. No weights were fitted, updated or replaced. The 5,028,328-parameter response checkpoint and its archived dependencies passed their original hash checks. I loaded the final 120,290-parameter material encoder, checked its recorded hash and ran its original example. The archive and both weight identifiers are in the results.

1. The [original residual model](../../../afterimage_wm/rigid_probe.py) encodes body state, motion, a shared surface and swept pair geometry. It predicts changes in translation, velocity, rotation and spin with an explicit pair response. The multi-body wrapper extends its decoder beyond two spheres.
2. The [continuous contact path](../../../afterimage_wm/triangle_contact.py) retains the frozen event network. Its learned pair confidence scales restitution at sphere impacts. A [120 Hz CUDA integrator](../../../afterimage_wm/triangle_contact.cu) handles gravity, triangle contact, tangential friction, spin and sphere impacts. It bypasses the original learned motion residual. The learned output cannot directly apply wind, magnetic attraction or arbitrary changes to free flight.
3. The [material encoder](../../../afterimage_wm/material_context.py) expects six observations of three balls from a horizontal 4.4 N·s demonstration, including a drop, plus a hint identifying the unknown material group. It emits friction and restitution. It has no native input for the 18-sample, two-impulse demonstration here. Even granting a material hint, **0/400 main-test clips** passed validation. No padding, resampling or synthetic drop ball was used.

## Coverage before accuracy

There are ten test families with two layouts and ten hidden effects each. A pair comprises two settings of the same effect. The 40 structurally eligible pairs represent 80 requests and 640 scored trajectories, with just 32 distinct context-free action and layout combinations. Repeated layouts across effects are correlated.

| Families | Moving state and scene support |
|---|---|
| Relay, traffic | Three or four spheres and one fixed triangle surface. Both eligible. |
| Chute | Single moving body and additional static boxes. The validator requires at least two spheres. |
| Slalom, spinner | Single moving box or cylinder, plus additional static colliders. |
| Gate, bridge | Articulated boxes, fixed supports and hinges. |
| Cradle | Spherical bodies with pivots and mounts. The constraint graph is missing. |
| Pallet | Moving boxes need oriented contacts, torque and resting support. |
| Interceptor | Moving box, local acceleration zone and feedback controller. |
| Separate cable, membrane, tearing and ripple probes | No representation for evolving edges, breakage or field state. Zero of eight pairs supported. |

**No full native submission is possible.** The test decks need 97 X cells at 12.5 cm pitch, one beyond the default 96. I allocated 112 × 96 × 96 without changing resolution or weights. The experiment supports five of eight action schedules directly. A second command at tick 60 falls between 18-tick network updates. For the other three actions and the demo I split the step at that tick and restarted the event clock. Partial-step reads provide positions every 10 ticks without feeding intermediate rotations back into full steps. This also extends the usual 1.2 s evaluation to 1.5 s. Native single-action endpoints matched the existing CUDA graph exactly. The physics-only paths matched an independent 10-tick schedule at every sample, including the second impulse. No commands were rounded.

## Separating simulation error from unknown physics

First, compare against **nominal** Rapier using identical visible physics, rather than against the hidden settings. This asks whether the dynamics engine itself reproduces the reference solver. Mean 3D actor endpoint error at 1.5 s follows.

| Distinct single-impulse trajectories | Original learned residual | Continuous contact with frozen confidence | Same integrator without neural confidence |
|---|---:|---:|---:|
| Relay and traffic, 20 | 79.9 cm | 14.1 cm | 12.6 cm |
| Three repeat-use imported meshes, 15 | 370.9 cm | 8.9 cm | 8.9 cm |

Across all 32 main trajectories, 24 had a predicted sphere impact. Confidence changed 24 endpoints. Mean error rose from 10.0 to 12.5 cm. Across all 24 external trajectories there were zero predicted sphere impacts and zero changes. External agreement therefore provides evidence for the triangle solver only. These small panels cannot establish broad superiority. The original-to-continuous comparison changes both integration and decoding. Only the confidence toggle isolates the learned contribution.

## Hidden settings on the same supported worlds

Each method below gets the same 40 pairs. A paired goal requires a successful first choice in **both** settings. For the 30 certified pairs the successful action sets are disjoint and the same choice must remain successful at 120, 240 and 480 Hz. FDE measures actor endpoint distance against the 120 Hz reference across all 40 pairs.

| Method | Mean FDE | Both solved |
|---|---:|---:|
| Nominal Rapier | 0.998 m | 0/30 |
| GPU contact, physical coefficients | 1.012 m | 0/30 |
| GPU contact, frozen confidence | 1.010 m | 0/30 |
| Frozen confidence plus external demonstration matching | 0.760 m | 11/30 |
| GPU physical coefficients using those same selected settings | 0.742 m | 13/30 |
| GPU physical coefficients with its own matching | 0.747 m | 13/30 |
| Rapier with the same four-effect menu | 0.724 m | 16/30 |
| Rapier with six familiar effects | 0.344 m | 22/30 |

The frozen path solved 25/60 individual settings. The zero paired score is a consequence of indistinguishable inputs. By the triangle inequality, the mean error for a common forecast of two endpoints is at least half their distance. This gives a **0.852 m lower bound** across this subset for any deterministic clip-blind predictor. Larger weights cannot remove it. The measured 1.010 m includes both this ambiguity and simulator error. These contributions need not add linearly.

The external matcher is a diagnostic wrapper, independent of the trained encoder. It tries nominal physics plus two fixed values per candidate property, selecting by actor trajectory error on the demonstration alone. It receives neither the correct setting nor the goal. The four-effect GPU wrapper improved FDE from 0.529 to 0.186 m on gravity, mass, friction and restitution. On the six remaining effects it went from 1.331 to 1.143 m. On the separate three imported meshes, frozen prediction achieved 1.082 m and 0/23 paired goals. Matching reached 0.793 m and 11/23. Those meshes have appeared previously in this project.

## Full-suite architecture diagnostic

Keeping Rapier and the matching rule fixed isolates the effect of expanding the candidate dynamics. These are simulator controls, **not checkpoint scores**. The table uses all 200 test pairs, including unsupported layouts.

| Candidate effects | FDE | Both solved | Both environment and effect held out, solved |
|---|---:|---:|---:|
| Friction and restitution | 0.803 m | 25/155 | 3/30 |
| Add gravity and mass | 0.565 m | 75/155 | 8/30 |
| Add crosswind and drag | 0.319 m | 104/155 | 10/30 |
| Privileged control with all four test formulas added | 0.108 m | 147/155 | 28/30 |

The last row has advance knowledge of turning, partial immersion, softened attraction and speed limiting. The active formula and scalar remain hidden. This shows that the observed motion often distinguishes the right behavior when a suitable response exists. It is **not evidence of zero-shot discovery**. Extra candidates can also confuse selection. Familiar-layout, familiar-effect solves fell from 44/47 to 43/47. A broader menu increases computation. This audit makes no latency comparison.

## Recommended architecture changes, in order

1. **Make the entire rigid suite executable.** Carry local shape, pose, mass, full inertia, materials, static colliders, joint anchors, fields and controller edges through one scene interface. Preserve all objects and use the existing sandbox solver for unsupported mechanisms first. Add variable body masks, spatially local contact pairs and exact command timestamps. Keep static geometry cached across action branches. Report solver fallback separately. Test all 20 layouts before learning anything.
2. **Infer the hidden change from motion.** Encode each tracked body's position history, time gaps, action events and errors relative to the nominal rollout. Aggregate over the observed bodies and time with masks. Keep global gravity, per-object mass, per-surface material and local forces separate. Retain the old material head for its valid protocol. Share inferred context across futures. Allow multiple plausible settings when the demonstration is ambiguous.
3. **Give context a way to affect every step.** Apply per-body residual acceleration and torque before contact resolution. Condition them on position, velocity, nearby geometry, body relations and inferred context. Keep known contact and joint constraints explicit. A velocity-dependent turn needs a state-dependent force, even when there is no contact. Enforce paired impulses for internal interactions. Distinguish external work from internal energy changes.
4. **Measure transfer honestly.** On development data compare blind, correct-clip and swapped-clip predictions, plus identical integration with learned terms disabled. Compare against the six-effect control under equal wall time, including setup and calibration on the 3050. Track trajectory and secondary-body errors, paired solves, stable subsets, coverage and peak memory. Freeze code and weights before using new offsets or private imports. The current public test has been inspected.
5. **Extend beyond rigid bodies separately.** The stress suite needs node and edge state, irreversible link masks and field updates with appropriate conservation tests. A shared observation and action interface is useful now. Evidence for a single learned solver across these domains is still missing.

## Reproduction

From the repository root with the existing Windows CUDA environment and both benchmark panels built, run the following. If necessary, regenerate the standard panels first with `npm --prefix sandbox run benchmark:diverse -- --external`. That command replaces the generated benchmark files. The audit uses the default output directory.

```powershell
$base = 'sandbox/test-output/diverse-v1'
.\.venv\Scripts\python.exe -B -m afterimage_wm.audit_diverse
node sandbox/pilot/diverse/predict.mjs "$base/external" nominal "$base/audit/external-nominal.jsonl"
node sandbox/pilot/diverse/predict.mjs "$base/external" match "$base/audit/external-match.jsonl"
node sandbox/pilot/diverse/audit_laws.mjs
node sandbox/pilot/diverse/audit.mjs
```

The forward script uses only public queries and geometry. The scorer joins the results with the private answers, checks input and benchmark hashes, and verifies that the six-effect bank reproduces the saved Rapier control endpoints. The summary includes counts, grid sizes, per-family breakdowns, controls and the native timing checks. Intermediate arrays remain under the ignored benchmark directory.
