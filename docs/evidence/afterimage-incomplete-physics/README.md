# Can one demonstration improve planning with missing physical information?

The [follow-up diagnostic](../afterimage-v2-diagnostic/README.md) tests where mass correction fails and how much it matters to the planner.

**Frozen V2 calibrated faster than the two demonstration-based conventional estimators, but both solved more goals.** With native search V2 reached 78/180, compared with 102 for the quick estimator and 106 for the more thorough one. The same pattern held with fast screening. Retain conventional estimation as the benchmark for future work.

[Fixed prompts, source hashes and settings](protocol.json) · [Native summary](native-summary.json) · [Native actions and observations](native-runs.json) · [Screened summary](coarse-summary.json) · [Screened actions and observations](coarse-runs.json)

## Results

Each method got 180 attempts per search mode. A success requires the single submitted plan to meet the goal in the hidden simulator. No plan counts as a failure. Every submitted action was independently replayed, including ones that failed. There were 864 submissions for native search and 798 with screening. Terminal joint coordinates and velocities matched exactly, and all goal checks agreed.

| Method | Native successes | First goal | Goals/s solved | Screened successes | First goal | Goals/s solved |
|---|---:|---:|---:|---:|---:|---:|
| Nominal physics, ignores demo | 80 (44.4%) | 40.5 ms | 5.04 | 79 (43.9%) | 27.9 ms | 8.63 |
| Quick conventional calibration | 102 (56.7%) | 70.8 ms | **5.43** | 94 (52.2%) | 50.6 ms | 8.48 |
| Thorough conventional calibration | **106 (58.9%)** | 159.7 ms | 3.85 | **96 (53.3%)** | 135.2 ms | 4.81 |
| Frozen V2 with demonstration | 78 (43.3%) | 62.0 ms | 4.55 | 83 (46.1%) | 45.4 ms | 8.36 |
| V2 with nominal motion substituted | 74 (41.1%) | 63.4 ms | 4.33 | 80 (44.4%) | 45.7 ms | 7.97 |
| Correct physics supplied for reference | 150 (83.3%) | 31.8 ms | 8.64 | 140 (77.8%) | 27.5 ms | 15.49 |

**Timing.** First goal is the median of each timed search plus the full measured calibration cost for its clip and one hidden execution when a plan was found. The model is already resident. The separate first GPU calls took 3.55 and 3.09 seconds including loading. Throughput divides successes by elapsed compute across all attempts including misses, charging calibration once per six queries sharing the same demonstration. Each calibration was measured once per clip per mode. Times cover Python-side calibration, solver search and execution. They exclude collecting the common clip, parsing prompts, import, HTTP, rendering and offline validation. This is a local compute comparison, not browser latency. Measurements used MuJoCo 3.17.0 on CPU and PyTorch inference on the RTX 3050 Laptop GPU. Peak PyTorch allocation for V2 was 31.94 MiB.

Among the 73 native trials both quick calibration and V2 solved, V2 was faster for 62. With calibration reused, native median search plus execution took 40.5 ms for V2 and 34.0 ms for quick calibration. V2's time advantage largely comes from estimating physical parameters in one network call instead of running several probe simulations.

**Paired comparisons.** Native search with quick calibration succeeded in 29 cases V2 missed. V2 alone succeeded in five. The difference was −13.3 percentage points for V2, with an exploratory 95% interval of −20.6 to −6.7 points from 20,000 resamples of whole imported models. The corresponding difference versus thorough calibration was −15.6 points (−28.3 to −2.8). For screened search those differences were −6.1 and −7.2 points. Only ten base models were sampled, and multiple seeds of one task are correlated. Three seeds are repeated searches, not three new worlds.

Two humanoid knee conditions could be solved by holding the initial controls. Excluding their six trials leaves 174 cases. Native results were 99 for quick calibration, 100 for thorough calibration and 75 for V2. The main result holds either way.

## Did the demonstration change predictions?

| Method | Median position error on a different motor command |
|---|---:|
| Nominal physics | 5.94 cm |
| Quick conventional calibration | 4.05 cm |
| Thorough conventional calibration | 2.96 cm |
| Frozen V2 | 8.50 cm |
| V2 with nominal motion substituted | 8.77 cm |

Errors are the median over 30 hidden models of the root mean squared 3D distance across moving link centers and 18 sample times. The second command was evaluated only after every search for that model had finished. It supplied no feedback.

Replacing the actual demonstration with nominal motion changed the V2 submission in only 13/180 native trials, including any change between a plan and no plan. The real demonstration added six successes and lost two. The most revealing result came from uniform mass changes. Every link was made about 30–38% lighter or 41–53% heavier. The largest V2 change on any link in any of those ten conditions was below 0.30%. The median of those ten maxima was 0.098%. The network scarcely corrected mass, although the demonstration contained useful motion information.

This tests a transfer limitation of the current adapter and frozen checkpoint. The [original network](../../../afterimage_wm/gen2/model.py) uses a ballistic mass estimate for known instantaneous impulses. These clips use sustained actuator controls. Both estimators see the same commands and traces, but the network sees motor effects through nominal simulated motion and has no trained motor-command input. Its impulse channels stay zero and the ballistic prior is disabled. An informative clip alone did not close that gap. This study cannot determine whether more parameters would help.

## Experimental design

- **Imported models.** Ten Gymnasium 1.4.0 MJCFs outside the previous scenario-search evaluation, including articulated locomotion, cart poles, swimmer, pusher and reacher. The files were available for earlier importer parity tests. These are new physical variants and search tasks, not a claim that every model file was previously unseen. The [panel](../../../sandbox/mujoco_native/blind_panel.py) uses default initial poses and two hand-authored goals per model. These goals do not represent the official Gymnasium tasks.
- **Hidden conditions.** A common mass multiplier, an extra payload on one substantial link, and mixed per-link mass, gravity and sliding-friction changes. Inertia scales with mass. Parameters are withheld. Some properties have little effect on planar or noncontact motion. Three variants per model give 30 distinct hidden configurations. The original imported XML supplies the public, imperfect model.
- **Demonstration.** One 1.5-second, six-part motor sequence per configuration, with 18 samples of all moving link centers of mass at the nearest native ticks. Commands were drawn before the goal searches and shared across variants of each file. There is no sensor noise. Every estimator got the same initial model, command schedule and positions. The immutable clip digest is checked across methods and search modes. Query actions start from reset.
- **Estimators.** The [quick estimator](../../../sandbox/mujoco_native/demo_physics.py) runs the nominal command plus three finite differences for global mass, gravity and friction, solves a small linear system once and checks the proposed correction. It retains the best demonstration match among five simulations. The thorough estimator tries two fixed resolutions of positive and negative physical changes to those parameters and up to three individual link masses, keeping the best demonstration match. It uses 21–25 simulated replays of the same recorded command. Neither receives extra real observations. V2 uses the [frozen property adapter](../../../sandbox/mujoco_native/v2_adapter.py), one nominal replay and one inference. Its checkpoint hash was checked against the original study. No training or weight updates ran.
- **Search.** The [harness](../../../sandbox/mujoco_native/blind_search.py) runs the existing solver on each calibrated model. Every arm uses the same 49-proposal cap including hold, three control stages and three seeds. Native search tests proposals at the authored timestep. Screened search ranks up to 12 at a coarser timestep and checks the top quarter at full resolution. The model is calibrated before either search. The full-resolution planner sees only estimated physics. Adaptive proposals can diverge as predicted outcomes change. Method order rotates. The first plan predicted to pass is committed without a retry. The informed reference uses correct parameters but remains subject to the finite search budget.
- **Verification.** The [independent checker](../../../sandbox/mujoco_native/verify_blind.py) reloads original files, restores the hidden parameter draws, regenerates every demo and replays every submitted schedule. Its goal measurements are separate from the search monitor. All full-resolution executions were stable. The screened thorough estimator encountered 140 unstable humanoid drafts. These could hurt its rankings. None was used to certify a plan.
- **Correction.** A lower bound for neural log-mass features leaked into the simulated mass of a tiny, noncolliding pusher goal marker. The adapter now applies the inferred ratio to its physical mass. Only this model had a moving link below the threshold. Both searches and every arm were rerun for that model. Its solve counts were unchanged. The checker enforces the frozen head's mass-ratio bound.

## Reproduce

Use the project Python environment with Gymnasium 1.4.0, MuJoCo 3.17.0, NumPy, CUDA PyTorch and the [bundled V2 checkpoint](../../../artifacts/gen2-live/v2-5m.pt). From `sandbox`, run `npm run benchmark:incomplete` for the two serial comparisons. Run `npm run check:incomplete` to verify the stored evidence without GPU inference. The benchmark is an offline experiment. It does not change the default planner in the interactive sandbox.

