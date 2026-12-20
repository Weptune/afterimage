# Afterimage V2 · demonstration-conditioned rigid dynamics

This prototype targets a 4 GB RTX 3050 Laptop GPU. Given a scene, a short tracked demonstration and alternative actions, it produces one reusable description of the dynamics. The same description drives a parallel neural proposal model and a Rapier solver. Use the solver for actual forecasts until proposal accuracy has been established. The Python and Node components are an experimental backend. The offline editor is unchanged.

**No training or checkpoint updates took place.** The 684,304 neural parameters are initialized, with output corrections disabled by default. A separate random-output test exercises the connections. Only analytic estimators and full-clip comparison currently adapt behavior.

[Original audit](../afterimage-diverse-audit/README.md) · [Scene encoding](../../../afterimage_wm/gen2/scene.py) · [Neural architecture](../../../afterimage_wm/gen2/model.py) · [Inference](../../../afterimage_wm/gen2/runtime.py) · [Physical execution](../../../sandbox/pilot/gen2/solver.mjs)

## Information flow

```mermaid
flowchart LR
    W[Visible scene] --> G[Scene graph and surface tokens]
    W --> R[Nominal replay of demonstration]
    D[Tracked positions and known impulses] --> C[Temporal encoder]
    R --> C
    G --> C
    C --> H[Per-world and per-body parameters]
    H --> P[Reusable force and torque function]
    P --> A[GPU trajectory proposals]
    G --> A
    U[Candidate actions] --> A
    U --> V[Rapier branches]
    P --> V
    W --> V
    A -. future shortlist .-> V
    V --> S[Forecast and timestep check]
```

The dotted link is deliberately inactive. The untrained proposal model never discards actions. All eight plans are replayed in the current scores. Calibration sees only the public scene, the demonstration commands and the observed positions. It never receives hidden values, goal coordinates, instance IDs or candidate outcomes. One demonstration can support several plausible rules. A new action can expose ambiguity that the demonstration cannot resolve.

## Architecture contract

1. **Prepare once per scene.** A variable number of body and field tokens carry 28 values each, including shape, position, dimensions, orientation, velocity, spin, nominal material and gravity. Directed 16-channel edges carry joint type, both local anchors, hinge axis and follow control. Dense relative geometry messages are practical at the current counts. Up to 512 area-sampled mesh patches supply centroids, normals, area and material. The neural branch summarizes the mesh. Rapier retains every original triangle. Reinstall on any scene edit.
2. **Observe once per demonstration.** Simulate the same shot with nominal dynamics. At each time and tracked body use 19 inputs comprising observed position, displacement, observation error, finite-difference velocity, error rate, applied impulse and elapsed time. Two 128-wide transformer layers with four heads summarize each object's history. Combine it with the scene representation and cross-body context. A second impulse at 0.5 s is at physical tick 60. No rounding to the previous 150 ms clock.
3. **Compile a transferable dynamics function.** A global head adjusts gravity. Each moving body receives a positive mass, bounded friction and restitution, six constant offsets and two small weight matrices. A 14-component vector contains a constant, current and relative position, velocity, angular velocity and speed. A 16-unit tanh layer maps this state to an external acceleration and torque field. The generic dependence on position and motion permits state-dependent responses without a fixed label per possible force. Neural corrections are bounded and total per-axis acceleration and torque are clipped to 32 m/s² and 10 N·m. The field cannot directly represent arbitrary pairwise forces, changing hidden internal state, time delays or a changing topology.
4. **Branch on the GPU.** The differentiable draft advances each candidate in 18 observation intervals. A dynamic pair graph and a local query over the cached mesh features predict velocity and spin corrections. Alternatives share geometry and context, never messages or recurrent state. Use fixed-shape CUDA graphs for repeated queries. This is a center trajectory approximation with a spin proxy. It does not explicitly integrate orientation or enforce hinges and collisions. Its initial predictions are unsuitable for planning.
5. **Resolve on the CPU.** Transfer the small program once. A persistent Node process creates real mass-dependent inertia through Rapier, restores a clean snapshot for each branch and applies centered impulses, field forces, torques, known zones and controllers before integration. The field is re-evaluated on the actual state every tick. The solver integrates rotations, box and cylinder contacts, stacks, spherical pivots and hinges. It accepts exact integer 120 Hz command ticks and 120, 240 or 480 Hz integration. The benchmark and draft act on the observation grid. Reject unsupported data instead of silently dropping constraints.

### What the untrained prototype does today

For a free-flight start, let e₁ and e₂ denote the first two observed positions minus nominal replay. At observation spacing d, estimate acceleration as (e₂ − 2e₁) / d². Remove the discrete acceleration contribution from the first position error to estimate the velocity jump. Its component along the push estimates a change in inverse mass. Ignore candidates with implausible acceleration, mass ratio, unexplained transverse speed or a second impulse in the next interval. This calculation assumes a clear start. Early contact can invalidate it. Even a gravity difference can be confused with local vertical acceleration.

The optional selector replays seven explanations on the full demonstration. These are nominal dynamics, the computed program, two friction values, two restitution values and a velocity-dependent alternative. The latter projects the estimated acceleration onto early velocity and applies the result through the same nonlinear field. The smallest average 3D observation error across all tracked bodies wins. No optimizer, gradient step or law label is involved. The four material probes use the original comparison values. The velocity candidate uses the same function evaluator with analytic coefficients. No test-only formula is injected. Scoring every legal action is more expensive than the eventual shortlist design.

## Engineering verification

[Scene parity](parity.json) · [RTX 3050 measurements](profile.json) · [Development](development.json) · [Selection](selection.json) · [Frozen configuration](precommit.json) · [Fresh instances](fresh.json)

- All 47 rigid layouts across reference, development, main test and three cached imports passed. The bridge reproduced 376 nominal branches, 47 calibration shots and 94 higher-rate delayed-action replays. An additional 235 changes to gravity, mass, bounce, friction or lateral acceleration matched the reference trajectory exactly. These check execution against the same underlying engine. They provide no real-world accuracy guarantee.
- Both implementations of the nonlinear field agreed within 0.000001 on random states. Changing only the clip changed both the draft and the final trajectory in the random wiring checks. This establishes information flow only.
- Supported scenes follow the rigid benchmark contract. There is one baked fixed mesh with explicit geometry, one or more moving bodies, and no implicit floor. Mesh orientation must be baked. Body references use table indices. The benchmark does not require free-form editing, unknown object correspondence or missing frames. The non-rigid stress probes remain excluded.
- The new design reuses the live sandbox solver and scene conventions. The original frozen sphere predictor and specialized three-ball encoder remain separate. Their weights are unchanged. The old contact kernel cannot represent the full benchmark, so no sphere approximations are substituted for unsupported bodies.

## Local performance

The following are warm medians in milliseconds. Proposal timings replay a captured GPU graph with program and inputs already resident. They exclude capture, setup, calibration and solver execution. Solver timings include one nominal clip, one random nonzero program prediction, CPU transfer and eight serial 3D rollouts. They exclude scene installation and the optional seven-way selection.

| Fixture | Install | Encode clip and export | 256 drafts | 512 drafts | Clip + 8 solver paths |
|---|---:|---:|---:|---:|---:|
| Cargo stack | 3.3 | 6.6 | 11.2 | 18.0 | 178.7 |
| Articulated bridge | 3.2 | 4.3 | 9.1 | 14.5 | 82.8 |
| Interceptor | 2.9 | 4.1 | 3.0 | 5.0 | 57.6 |
| Imported mesh, 63,720 triangles | 198.8 | 3.8 | 4.7 | 5.7 | 136.4 |

Peak PyTorch allocation was 117.4 MiB and peak reservation 292 MiB during these measurements. CUDA driver, renderer and CPU/WASM memory are separate. These are inference figures, with no training memory estimate. Dense draft interactions scale quadratically in moving body count. The largest tested moving set has seven bodies. Large uploads need tiled surface encoding, spatial neighbor lists and a bounded graph cache before making larger-scale claims.
## Results without training

The simple free-flight estimate solved 56/80 paired development goals. It missed every friction and bounce pair. I added the clip selector after inspecting these misses. The selector solved 77/80, missing every tether goal. The six-effect reference matcher solved 65/80. The selector took 63.3 ms median on development for the demonstration comparison and eight query rollouts with scene and nominal calibration replay already cached. This timing uses the analytic programs, so it excludes the cost of running a nonzero neural field on every body. The development scores informed design.

I froze code hashes and layout offsets before generating 20 further layouts at offsets 202612 and 202613. The test families and their qualitative effects had been seen during earlier audits. No mesh digest overlapped the previous benchmark panels. The new panel contains 200 hidden-setting pairs, 400 requests and 3,200 action trajectories. The scorer first checks trajectories, then selects actions for 145 certified targets. A paired win requires choosing an action for each setting that wins at all three rates, with disjoint winning action sets. Goal information stays outside the predictor. Scores below compare the existing six-effect matcher and V2's untrained selector with the same Rapier backend. Average final position error covers every pair.

| Environment and effect | Reference error | V2 error | Reference paired wins | V2 paired wins |
|---|---:|---:|---:|---:|
| Both familiar, fresh instances | 0.164 m | 0.058 m | 39/45 | 43/45 |
| New environment | 0.105 m | 0.040 m | 36/36 | 35/36 |
| New effect | 0.689 m | 0.638 m | 11/37 | 21/37 |
| Both new | 0.657 m | 0.679 m | 13/27 | 16/27 |
| **All** | **0.350 m** | **0.293 m** | **99/145** | **115/145** |

V2 reduced mean endpoint error on 15/20 layouts. It gained 26 goals and lost 10. Swapping each pair's predicted trajectories, equivalent here to exchanging the clips with all other inputs fixed, reduced paired success to 1/145. This verifies dependence on demonstration evidence. Nominal physics without the demonstration scored 0/145. The three integration rates agreed within 10 cm on 971/1,600 paired actions. Average stable-subset errors were 0.292 m for V2 and 0.329 m for the matcher.

[Paired resampling](paired.json) uses 4,000 bootstrap draws over entire layouts. The exploratory 95% intervals for V2 minus reference are −10.1 to −2.0 cm in error and +2.8 to +19.0 percentage points in paired success. Each family has just two layouts. In the hardest cell the intervals span zero for both outcomes. Turning remains a pronounced failure with 1.20 m mean error and 3/11 paired goals. The two methods have different compute budgets. This is a useful non-learning control on simulated data, not a claim about the performance of a trained network or arbitrary physical laws.

## Future learning plan

No part of this plan has run. The public development and current test results should become regression fixtures. Keep independent, privately generated layouts and new mechanism families for future evaluation.

1. **Distill observable transitions.** Generate reference-only worlds with independent physical parameters and multiple actions per setting. Train the draft on nominal interactions first, including short and long trajectories, secondary motion and timing of contacts. Supply true simulation states only as training targets. Mask bodies outside the current scene. The current module handles one variable-size scene per call and batches actions within that scene.
2. **Learn from interventions.** Hold the world constant across hidden settings. Give the temporal encoder one clip. Score its inferred program on different actions, including actions with changed direction and delayed impulses. Supervise known parameters and external accelerations where reference generation provides them. Train the state-dependent field on pre-contact states along diverse trajectories, including free motion and motion after impact. Use matched pairs to supervise the difference between predicted outcomes. Balance losses per world and separately report the hardest mechanisms. Avoid rewarding an arbitrary parameter guess when several fields explain the clip.
3. **Use the right gradient path.** PyTorch field evaluation and draft transitions support differentiation. The exported program and Rapier calls do not. Use differentiable draft rollout errors and direct parameter or force supervision for learning. Check full physical execution separately. Reject a model that exploits mistakes in the draft or ignores the clip. Require correct, missing and exchanged clip controls. Evaluate whether learned coefficients outperform the physical selector alone with the same candidate count.
4. **Budget deployment separately.** Profile training memory before fixing batch size. On the 3050 use one scene per batch, chunk action sets and accumulate across worlds if needed. Keep full precision for state updates. Test mixed precision for learned features separately. Compare action recall at fixed shortlist sizes and full verified solves per wall second, with cold and cached geometry. Enable GPU pruning only after measured recall justifies it. A future uncertainty head should retain several plausible programs or request a more discriminating demonstration when the clip is ambiguous.

## Reproduce

Use the project virtual environment from the repository root. The original benchmark files under sandbox/test-output/diverse-v1, including the external panel, must be present. Rebuilding the underlying benchmark is separate from this audit. The following commands write generated evaluation inputs, predictions and reports. They never start training.

```powershell
node sandbox/pilot/gen2/check.mjs
.\.venv\Scripts\python.exe -B -m afterimage_wm.gen2.profile
.\.venv\Scripts\python.exe -B -m afterimage_wm.gen2.dev
$gen = "sandbox/test-output/gen2"
node sandbox/pilot/diverse/predict.mjs sandbox/test-output/diverse-v1/dev nominal "$gen/nominal.jsonl"
node sandbox/pilot/diverse/predict.mjs sandbox/test-output/diverse-v1/dev match "$gen/match.jsonl"
node sandbox/pilot/diverse/evaluate.mjs dev "$gen/nominal.jsonl" "$gen/prior.jsonl" "$gen/selected.jsonl" "$gen/match.jsonl" --report=docs/evidence/afterimage-gen2/development.json
.\.venv\Scripts\python.exe -B -m afterimage_wm.gen2.fresh
node sandbox/pilot/gen2/compare.mjs
```

The frozen verification command checks the original hashes before reusing those seeds. For a changed implementation, issue a new evaluation under a fresh protocol and preserve the old results. [Runtime.forecast](../../../afterimage_wm/gen2/runtime.py) accepts a public request with the resolved world object. Pass `select=True` to run the full demonstration selector. Without a calibration clip it uses the nominal solver.
