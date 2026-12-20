# Frozen V2 import evaluation

The [protocol](protocol.json) and [placements](worlds.json) were written before forecasting. All queries remain in the main results. The optional two-way replay chooser was added as an exploratory comparison after inspecting the first ten imports. No training, optimisation of weights, threshold fitting or editor changes were performed.

## Inputs

- Five meshes were newly sourced from [BabylonJS Assets](https://github.com/BabylonJS/Assets/tree/881909ba06e6fb040ff7cd3df7f218e1bab7472e/meshes). [Source hashes and exclusions](sources.json) include four additional Draco-compressed files skipped before placement. The five files come from one repository and may share parts or styles with other assets.
- Twenty meshes from [earlier planner work](../../../sandbox/pilot/unfamiliar/sources.json) and the [delivery panel](../afterimage-fresh-delivery/sources.json) include environments from Godot, Three.js, PlayCanvas, BabylonJS and Khronos. All 25 passed an exact vertex/index mismatch check against the 240 training meshes regenerated from the training manifest. Earlier tests have used the six held-out laws. This is a new pairing of laws and imports, without a claim of blind external validation.
- We used the sandbox importer with fit-to-world scaling. Each authored scene becomes a single fixed triangle collider, friction 0.30, restitution 0.28, no extra floor. All dimensions refer to sandbox metres. Appearance, scripts and game semantics are excluded. The neural input samples up to 512 triangles while Rapier uses the full collider. Surface normals and geometry can reflect rendering shortcuts in the source file.
- Three seeded placements per import use geometric clearance, without filtering based on motion. They cover a raised ball, a box with a moving cylinder and a ball aimed toward two movable targets. Body order varies. The setups also change launch positions and directions, so setup differences do not isolate shape or contact causally. A target arrangement need not generate a hit.
- Each placement has a known-physics control and 12 separate hidden interventions at fixed strengths, listed in the protocol. Only gravity acts globally. Other interventions affect the driven object. The reference forces use the [procedural benchmark equations](../../../sandbox/pilot/gen2-data/physics.mjs). For example, magnet attraction targets a fixed coordinate and the bungee engages beyond 1.35 m. These simplified laws do not imply that imported scenery has intrinsic magnetism, water or ropes.
- Per condition the model observes one 1.5 s impulse demonstration with exact linked 3D positions at 12 Hz, nominal scene features, the applied impulse and its nominal replay. It receives no query action or true hidden parameter during conditioning. Four different interventions begin at the same reset state. The fourth includes a second impulse at 0.5 s. This tests short-horizon prediction given known state and controls. There is no video reconstruction, control search, sensor noise, or independently measured physical ground truth.

## Forecasts and checks

The [inference worker](../../../sandbox/pilot/v2-imports/predict.py) calls the [live service](../../../afterimage_wm/gen2_live/service.py) in evaluation mode. The [runner](../../../sandbox/pilot/v2-imports/run.mjs) uses editor scene features, the same field function, and Rapier snapshots. It asserts exact sample equality to ordinary sandbox rollouts for each placement's nominal, drag and wind demonstration and the double-impulse V2 prediction under nominal conditions. The reference and forecast use the same solver at 120 Hz. Every reference is also run at 240 Hz as a numerical sensitivity check. This cannot validate either solver against real motion.

| CSV key | Forecast |
|---|---|
| physics | Unmodified Rapier with the nominal settings. Exact on the known control by construction. |
| prior | V2's non-neural two-sample estimate of mass and constant acceleration when the initial motion looks ballistic. |
| v2 | Frozen 5.24M V2 including that same prior and its learned corrections. |
| null | V2 given the nominal trajectory as its observation, removing the mismatch signal. |
| select | Choose physics, prior or V2 once per demonstration by lowest driven-body replay error, in that order on ties. Evaluate on four new actions. |
| simple | Exploratory chooser restricted to physics and prior, with the same rule. |

[Queries](queries.csv) contain mean Euclidean driven-body position errors over 18 samples, endpoint errors and mean other-body position errors in metres. Empty other-body values indicate solo runs. Mesh and hit indicate solver contacts of the driven body with the environment and another body. Drift compares reference endpoints at 120 and 240 Hz. Demo errors use the same position metric. Each row pairs all forecasts.

[Summary](summary.csv) averages within each source world then equally across represented worlds. Intervals are 2.5th and 97.5th percentiles of 10,000 paired resamples of whole worlds, seed 3181. Positive physics_minus_v2 indicates lower error for V2. Wins count worlds with a reduction above one micrometre. The within25 columns report fractions of endpoints within 25 cm. Stable requires at most 10 cm of endpoint drift on the query, both_stable also checks the demonstration. Silent and visible demo slices are exploratory, with nominal mean errors below one micrometre and at least 10 cm respectively. Per-law intervals are descriptive without multiple-testing correction. Worlds are a convenience sample and related assets may make intervals optimistic.

## Reproduction on this workspace

Requires the existing frozen checkpoint, training geometry manifest, sandbox dependencies, Node 24, CUDA PyTorch, NumPy and Matplotlib. From the repository root, use PowerShell 7. The fetch commands are only needed for missing source caches.

```powershell
.\.venv\Scripts\python.exe -B sandbox/pilot/unfamiliar/fetch.py
.\.venv\Scripts\python.exe -B sandbox/pilot/v2-imports/fetch.py
node sandbox/pilot/v2-imports/worlds.mjs
node sandbox/pilot/v2-imports/run.mjs *> sandbox/test-output/v2-imports/run.log
.\.venv\Scripts\python.exe -B sandbox/pilot/v2-imports/analyze.py
.\.venv\Scripts\python.exe -B sandbox/pilot/v2-imports/plot.py
```

Geometry and raw trajectories stay in the local ignored cache. Completed worlds resume by source and run hash. The worker verifies the existing weights before prediction and fails if absent. No checkpoint generation step is needed or invoked.
Run ` .\.venv\Scripts\python.exe -B sandbox/pilot/v2-imports/example.py ` to recheck the apartment counterexample and rebuild its plot.
