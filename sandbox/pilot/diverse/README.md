# Afterimage physics transfer benchmark

The [frozen checkpoint audit](../../../docs/evidence/afterimage-diverse-audit/README.md) measures scene coverage, exact action timing, the contribution of learned impact confidence, and how much a demonstration helps with hidden effects.

The task is to predict what a new action will do after one short observation of an unfamiliar world. The evaluator uses the forecasts to choose actions for goals hidden during prediction. The current system provides precise state observations. Visual perception, user intent parsing, rotations as prediction targets and real-world validation are outside this experiment.

[Open the local review](../../test-output/diverse-v1/review.html) after building. The viewer includes test outcomes. Keep it away from model development. Read the [protocol](protocol.mjs), [world generator](arenas.mjs), [physics reference](engine.mjs) and [scorer](metrics.mjs) for the executable specification.

## Run locally

Use the sandbox dependencies with Node 24. From the sandbox folder run `npm run benchmark:diverse`. Add `-- --external` to include three existing imported scenes from the [unfamiliar benchmark cache](../unfamiliar/README.md). No downloads, training, checkpoint changes or GPU are required by the default command. Use `npm run check:diverse` to recheck the core files. The build runs up to four independent workers. Override with `DIVERSE_WORKERS`. The generated directory is `test-output/diverse-v1`. Rebuilding replaces generated benchmark files there. Choose a different directory with `DIVERSE_OUT`.

Each split contains public inputs, a world table, scorer-only answers, a manifest with source and file hashes, and a report. Benchmarks are inspectable local files. For a blind evaluation give the predictor only **worlds.json** and **inputs.jsonl** in a clean directory. Keep the answers, code that generates hidden settings, reports and viewer separate. The built-in scripts assume trusted local code. They cannot enforce isolation from a malicious predictor.

## What is unseen?

| Group | Environment families | Hidden effects |
|---|---|---|
| Reference | Chute, slalom, impact relay, spinning cylinder, crossing traffic | Gravity, restitution, mass, crosswind, linear drag, friction |
| Development additions | Seesaw, fork | Horizontal tether, forward thrust |
| Test additions | Hinged gate, suspended cradle, stacked cargo, tracking interceptor, articulated bridge | Velocity-dependent turning, partial immersion lift and drag, softened attraction or repulsion, speed-dependent braking |

The reference set is the only pool intended for future fitting. No fitting was done here. Each split uses independent layout seeds. Each reference family contributes two new instances per split. Development crosses seven families with eight effects. Test crosses ten families with ten effects. The same scene appears under every law within its split. The action menu, observation time and scoring rates stay fixed. All trajectories, hidden twins and commands of one source stay together. Different scenes involve different shapes, body counts and constraints. This measures transfer across scene families without isolating any single geometric property.

Every procedural scene uses a distinct generated OBJ collision deck loaded through the sandbox importer. Geometry variation includes ridges, grades, recesses and width, plus changes to objects and mechanisms. A plane substitution at 120 Hz retains the bodies and systems to check the contribution of terrain. Shape coordinates and mesh triangles are visible. Material values, masses and gravity in the input are **nominal**. The true override or additional force stays hidden. Gravity acts globally. Other hidden effects apply to the driven body. The two settings of a pair differ in one scalar only.

The external panel uses cached terraces, hall and quarters. These are repeat-use assets, so they provide a separate portability check. To test one fresh self-contained OBJ or uncompressed GLB, set `DIVERSE_MESH` to its absolute path and `DIVERSE_OUT` to a new directory. Run `node pilot/diverse/build.mjs external` and `node pilot/diverse/evaluate.mjs external`. The imported mesh is fit to 10 m and two spheres use the first valid sampled placement. An unsupported or unplaceable world fails explicitly. The importer does not infer joints or object semantics.

## Forward evaluation

The [Python adapter](forecast.py) takes an importable module exposing `predict(request)`. Load frozen weights once in that module and run inference without updates. Each call gets an independent world, eight action plans, fps, frame count and a calibration plan with a single observed trajectory. Identity keys stay outside the model call. A second run with `--blind` drops the calibration field. Use a fresh output filename for each run.

```powershell
# Run from sandbox. Replace stationary with the frozen predictor's module name.
$dir = 'test-output/diverse-v1'
python -B pilot/diverse/forecast.py "$dir/dev" stationary "$dir/example.jsonl" --blind
node pilot/diverse/evaluate.mjs dev "$dir/example.jsonl" "--report=$dir/example-report.json"
```

Other languages can write JSON lines with `id` copied from the query and `paths` shaped **[8 actions, 18 times, dynamic body count, 3 XYZ coordinates]**. Output positions in meters in world coordinates. Order moving bodies by filtering the world table on dynamic. Body zero receives the impulses. Native system references are stringified table indices, with ground reserved for the fixed triangle mesh. Position, size, initial velocity and world spin use SI units. Rotation is XYZ Euler degrees. Scale local mesh vertices by body size divided componentwise by mesh size, then rotate and translate. Each frame samples the state after 1/12 second, ending at 1.5 seconds. Frame-zero commands precede integration. Frame six commands arrive at 0.5 seconds. Each action starts from the original world. The demonstration is a separate shot outside this menu.

The evaluator rejects missing, duplicate, foreign, malformed or nonfinite predictions. Query order is sorted by a content hash that includes the clip. Never condition on IDs or order. The scorer reads a complete prediction file before assigning results. A world model unable to handle the observations or interventions should report unsupported coverage. Dropping mechanisms or silently substituting a simulator invalidates a full-suite score.

For future claims, freeze the adapter, weights, baselines and thresholds before generating an additional test panel. Set `DIVERSE_TEST_OFFSET` to an unused starting integer, `DIVERSE_SEEDS` to the number of instances per family and `DIVERSE_OUT` to a new directory. Offsets 0 and 1 are already public. Changing the offset gives fresh instances within the same families. Reserve independently authored mechanisms and private worlds for stronger claims. Treat worlds as the independent groups when estimating uncertainty. Repeated shots or laws on the same world are correlated.

## Scoring and controls

- **Forecasting** uses all cases. ADE averages driven-body distance error over samples. FDE uses the last sample. The report separates two-impulse FDE and secondary-body ADE. Scores first average within each twin pair, then across eligible pairs, skipping missing metrics. Counts for eligible queries and pairs are reported separately.
- **Numerical checks** rerun every query at 120, 240 and 480 Hz. Stable means both actor endpoints shift at most 10 cm from 120 Hz at either finer rate. The main error uses 120 Hz and the stable error reports that subset. This tolerance does not establish physical accuracy or stability of all other bodies.
- **Demonstration dependence** requires peak clip separation of 5 cm at 120 Hz, stable endpoints and at least 20 cm of endpoint separation between twins at every rate. Report the vector error in predicted endpoint change and the fraction with positive dot product against the true change. Copying the clip can get direction right while missing magnitude. The ablation flag requires at least 10 cm of trajectory change in either twin when the mesh is replaced with a plane.
- **Planning** selects a shared target from midpoints of the two sets of 120 Hz action endpoints. Candidate radii are 20, 35 and 50 cm. Every action must remain at least 2 cm inside or outside the boundary with the same verdict at every rate. Both twins must have solutions and their winning sets must be disjoint. Choose the largest minimum margin. The scorer chooses the forecast closest to this target, breaking ties by menu order. Top-1 measures per-setting wins. **Both** requires solving both settings. A deterministic context-free predictor must score zero on Both. This is a selected finite-menu test. It does not measure unrestricted search or feedback control.
- **Controls** include constant motion with impulses, replaying the demo, adding the nominal impulse difference to that replay, full nominal Rapier, and a fixed bank of 12 familiar settings plus nominal. The bank selects the smallest demonstration path error and reruns the chosen simulator for the queries. It has access to the real solver and exact visible mechanisms. It never proposes a held-out force law. Its CPU budget is unconstrained. No control is a learned model.
- **Checks** verify hashes, exact source separation and roster coverage, equal visible world for each pair, action exclusion, oracle and swapped forecasts, blind forecast failure on paired goals, malformed submissions and independent replay of a sentinel from every cell. The build also repeats a query from each hidden setting after other branches.

## Separate stress probes

[continuum.mjs](continuum.mjs) supplies a spring cable with hidden stiffness, a damped membrane, a network with irreversible strain-triggered link failure, and a linear height wave grid with hidden propagation speed. Each has two instances. The driver is a central node or cell. For waves, impulses move volume between neighboring cells and boundaries reflect. The verifier checks total height conservation and that weak and strong fracture clips break different numbers of links. The counterpart of the plane ablation removes neighbor coupling. Secondary-body error covers the other unpinned nodes. Use forecast metrics for this panel. Its few goal certificates do not support a planning comparison. These are simplified numerical systems, with no self-contact, general fracture mechanics or full fluid simulation. They run outside the interactive sandbox.

## Initial local results

The primary test has 200 pairs, 400 visible requests and 3,200 action rollouts. The three simulation rates provide numerical checks on the same actions. The table compares non-learning controls. All 155 certified targets require the action to change across settings.

| Test condition | Pairs | Nominal FDE | Matched FDE | Matched stable FDE | Both settings solved |
|---|---:|---:|---:|---:|---:|
| Fresh layout, familiar families | 60 | 0.770 m | 0.106 m | 0.064 m | 44/47 |
| Unseen environment family | 60 | 0.761 m | 0.098 m | 0.066 m | 42/42 |
| Unseen effect | 40 | 1.011 m | 0.627 m | 0.575 m | 8/36 |
| Both unseen | 40 | 1.007 m | 0.661 m | 0.642 m | 10/30 |

Of 1,600 paired actions, 1,016 passed the stability check, 846 also met the demonstration and outcome separation checks, and 412 of those also responded to terrain substitution. Only 35/160 slalom and 37/160 pallet actions passed the endpoint stability check. Treat precise conclusions in those families cautiously. The external panel yielded 23 certified goals from 30 pairs. The numerical stress panel added eight pairs. None of the results establishes trained model transfer, performance on arbitrary imports or real-world accuracy.

[Machine-readable main report](../../test-output/diverse-v1/test/report.json) · [External report](../../test-output/diverse-v1/external/report.json) · [Stress report](../../test-output/diverse-v1/stress/report.json)
