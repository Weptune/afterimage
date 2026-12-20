# Multi-object collision chains on the RTX 3050 Laptop GPU

[Interactive replay with prediction overlay](replay.html) · [Timing and success](summary.json) · [Physical checks](checks.json) · [Model forecasts](predictions.json)

**The guarded hybrid solved 53 of 56 goals at 4.00 verified solves per second including setup.** It beats the earlier single-impact analytic planner. The strongest method here is the new planar GPU physics search. It solved the same 53 goals at 5.37/s. The learned component has yet to earn its cost on these chains.

## Benchmark

Each approach receives the same state, target and action menu. Rankings never receive reference solutions or intermediate targets. The verifier tries at most 64 of the original 3,553 schedules. A solution must finish within 14 cm of the goal after 1.2 s. The cue must reach the target through the required number of distinct contacts in chronological order. At 120, 240 and 480 Hz the same sequence of bodies must connect cue to target. Removing any one of its relays must cause a miss at every rate. The verifier tracks first arrival and forbids same-substep propagation. In the mesh test it also requires at least a 22 cm miss when a flat floor replaces the imported geometry.

| Planner | Standard, 21 | Higher bounce, 3 | Mesh required, 13 | Moving relay, 19 | Total | Verified/s incl. setup |
|---|---:|---:|---:|---:|---:|---:|
| [Previous analytic motion](motion.json) | 17 | 2 | 6 | 10 | 35 | 2.75 |
| [Neural ranking of all plans](neural.json) | 21 | 2 | 7 | 18 | 48 | 1.11 |
| [Interleaved neural and planar ranking](hybrid.json) | 21 | 3 | 9 | 19 | 52 | 3.53 |
| [Guarded hybrid](guarded.json) | 21 | 3 | 10 | 19 | 53 | 4.00 |
| [GPU planar physics](planar.json) | 21 | 3 | 10 | 19 | 53 | **5.37** |

The standard and high-bounce cases share a timing run. Mesh and moving tests each run separately. Rates pool the first pass of each run, charging each process for loading the model if used, scene setup, ranking, all verification calls and failed queries. The three starts per planner include solver launch. Python imports, offline panel creation, original asset conversion and result logging are excluded. The full neural method ran once. The other methods ran three times with identical solve counts. This is a small engineering benchmark on one laptop. The earlier two-body throughput numbers used a different task and verification cost.

**How much did learning contribute?** The guarded hybrid tries the first four GPU physics proposals, then uses the network to help reorder the remaining 60 only when needed. This preserves every candidate in the physics shortlist. It invoked the network on 12/56 goals. Compared with planar search alone, it needed fewer checks on two goals, more on six and the same number on the rest, for 498 versus 494 total checks. Mean full neural ranking time was 506 ms versus 1.48 ms for the GPU screen. The hybrid's median loaded query, including verification, was 76 ms. Peak allocated PyTorch memory for the guarded hybrid was under 150 MiB, excluding driver and solver memory.

**Limits of transfer.** The worlds are the [prior imported assets](../afterimage-fresh-delivery/sources.json) held out from model training. The layouts and goals are new, but the assets were used for earlier evaluation. Offline generation places relays along simulated paths to construct known-solvable tasks. This favors chain layouts on local support surfaces. The panels record every unsuccessful placement cell. Eight of ten imported worlds yielded goals. This does not measure the fraction of arbitrary user requests that can be solved. The first hybrid and planar results informed the guarded fallback and additional diagnostics, so treat this as development evidence.

The standard benchmark yielded no certified five-contact cases at the original restitution. The three eight-body examples use 0.60 restitution instead of 0.28. The mesh requirement was tested separately on three- and four-body cases. All three guarded misses were mesh-dependent, in Apartment, Village and VR Gallery. The replay labels the independently constructed solution for each miss. The remaining 53 replays show actual selected plans.

## Prediction accuracy

The purple overlay shows the model's eight target positions on the replayed plan. It is computed after scoring, including for queries the GPU physics approximation solved before neural inference. On these 56 selected plans, median final target error relative to 120 Hz simulation was **24.1 cm** for the network and **9.3 cm** for planar physics. The network was within 14 cm of the simulated endpoint on 7/56 examples, compared with 30/56 for planar physics. Neither hit that error tolerance on the 13 mesh-dependent plans. These are conditional errors on successful action sequences, not a random sample of all futures. The planner can rank an action favorably even with poor absolute endpoint accuracy.

## Implementation

* [MultiBodyRollout and MultiSession](../../../afterimage_wm/multibody.py) preserve the 5,028,328 frozen parameters. All dynamic bodies exchange messages and attend to each other. For three to eight spheres a chronological impulse decoder recomputes pairwise arrival times after each impact, including collisions within the same 150 ms neural step. Network event confidence modulates restitution. Friction, spin and equal-and-opposite impulse updates are explicit. Simultaneous impacts share an impulse budget. The bounded loop handles up to one contact round per body per step. It is an approximation and does not solve arbitrary dense resting stacks.
* The public session keeps a shared, replaceable mesh field and captures a graph per body count and floor mode. It uses general PyTorch attention for larger graphs. The specialized two-body inference path remains available separately. The frozen two-body forward regression, graph replay, causality, permutation, momentum, separating-contact and same-step five-impact tests passed. This implementation supports dynamic spheres on static imported meshes. Other moving object shapes and articulated bodies remain outside scope.
* [ChainPlanner](../../../afterimage_wm/chain_planner.py) supports direct neural ranking, [GPU planar search](../../../afterimage_wm/chain_screen.cu) and both hybrids. The planar approximation integrates rolling and impacts on a horizontal plane, ignoring static mesh walls. [Live Rapier](../../../sandbox/pilot/unfamiliar/chain-world.mjs) checks the complete imported geometry. The old analytic heuristic models just one planar impact, so the new GPU screen is the relevant competing baseline.

## Reproduce

Use the existing Windows CUDA 12 environment, sealed checkpoint and imported mesh cache. From the project root run these sequentially. Scoring replaces the corresponding timing artifacts. The benchmark and viewer are opt-in and do not modify sandbox defaults.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -m afterimage_wm.freeze_delivery
node sandbox/pilot/unfamiliar/chain-build.mjs
node sandbox/pilot/unfamiliar/chain-build.mjs --elastic
node sandbox/pilot/unfamiliar/chain-build.mjs --geometry
node sandbox/pilot/unfamiliar/chain-build.mjs --moving
& $python -B -m afterimage_wm.check_chains
foreach ($method in 'motion','planar','hybrid','guarded','neural') {
    $passes = if ($method -eq 'neural') { 1 } else { 3 }
    & $python -B -m afterimage_wm.benchmark_chains $method --repeats $passes
    & $python -B -m afterimage_wm.benchmark_chains $method --repeats $passes --geometry
    & $python -B -m afterimage_wm.benchmark_chains $method --repeats $passes --moving
}
& $python -B -m afterimage_wm.report_chains
& $python -B -m afterimage_wm.chain_predictions
node sandbox/pilot/unfamiliar/chain-replay.mjs
```

