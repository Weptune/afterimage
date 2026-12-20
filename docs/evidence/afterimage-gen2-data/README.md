# V2 procedural physics scaling study

**Status — generator, loader and evaluation checks complete. No fitting run started.** The [matrix](matrix.json) describes 540 prospective runs. The [inventory](inventory.json) confirms that 36 have their training and validation data on disk. The separate final test panel has not been generated. This study does not yet answer whether larger models generalize better.

[Design](../../../sandbox/pilot/gen2-data/design.mjs) · [Physics](../../../sandbox/pilot/gen2-data/physics.mjs) · [Generator](../../../sandbox/pilot/gen2-data/build.mjs) · [Loader](../../../afterimage_wm/gen2_data/loader.py) · [Checks](check.json) · [Pilot scores](pilot.json) · [Previous width study](../afterimage-gen2-scale/README.md)

## Controlled comparisons

Each job fixes the number of updates at 12,000 with 20 clips from one layout per update. The total is 240,000 clip exposures. This controls the exposure budget. Wider models still require more compute. Record wall time, peak memory, inference latency and optimization stability alongside accuracy.

| Question | Change | Hold fixed |
|---|---|---|
| Does width help? | V2 widths 128, 384, 768, 1792 (about 684K, 5.24M, 20.19M, 107.62M parameters in the previous study) | Exact bank, prefix, passes, order seed, evaluation cases |
| Do more interventions help? | 1, 5 or 25 distinct command passes on the same 240 layouts | Meshes, bodies, physical laws, strengths and state probes |
| Do more independent situations help? | 240, 1,200 or 6,000 layouts with one pass each | Family balance, roster, command distribution, updates |
| Does physical diversity help? | 6, 12 or 24 mechanisms | Width, count, layout identities, command sequences, nominal replays, state probes and strength quantiles |

The three clip budgets are **4,800, 24,000 and 120,000** per bank. The two ways of increasing volume share their smallest condition. At the larger budgets, compare 1,200 × 1 against 240 × 5, and 6,000 × 1 against 240 × 25. New layouts bring newly sampled physical parameters too. Only the repeated-command arm holds the exact hidden situations fixed. Counts denote clip records. Different worlds can share a command, and some twins have indistinguishable observations.

Each 120-layout block balances primary mechanism counts separately within each of the five families and within single-effect and two-effect cases. Each layout has ten pairs. Eight vary one effect alone. Two vary one effect while a second stays fixed. Twin settings are sampled from opposite ends of the parameter range and their order is randomized. Parameter extrapolation within a known law is outside this test.

The 24 fitting mechanisms form four groups of six. A six-law roster uses one group, a twelve-law roster uses two adjacent groups with wraparound, and the full roster uses all four. Each mechanism occurs equally often at a given diversity level across rotations. Average the four rotations at 6 and 12 before comparing diversity levels. The initial p0 sample alone confounds diversity with law identity. At fixed volume each individual law gets less coverage as diversity increases.

The resulting design has 4 widths × 5 data conditions × 9 rosters × 3 seeds (3181, 6287, 9011). The same data are reused across widths and seeds. Use the same training objective and checkpoint rule, and decide any width-dependent learning-rate policy using fitting and validation only. The previous large model was sensitive to learning rate. Report fixed-schedule and tuned runs separately if both are used.

## What counts as unseen

- Training and validation use separate procedural OBJ meshes from chute, slalom, relay, spinner and traffic. Gate, cradle, pallet, interceptor and bridge are reserved for transfer. The meshes go through the sandbox importer. These are generated arenas with tracked objects, not a representative sample of arbitrary uploaded worlds.
- **Vortex, buoyancy, magnet, speed governor, bungee and speed-dependent lift** are excluded from every training and validation roster. The first four were used in earlier project evaluations. Bungee and speed-dependent lift extend that set. All six are visible to developers in the pilot. A fresh test split changes the layouts, strengths and commands while keeping those law families.
- Twelve unordered pairs of familiar effects are reserved in both orders. These probe composition separately from a new single mechanism. The scorer counts familiar controls and compositions only when the actual fitting roster contains the relevant mechanisms.
- For each evaluation layout the shared panel contains 24 controls, 6 withheld laws and 12 withheld combinations. Use the **both** cell (new family and held-out law) for the primary comparison. Also report **new-law** on familiar families. These two subsets match across all nine rosters. Other cells can change membership, so compare them on common laws or report them separately. A pooled score across different rosters would be misleading.
- Each twin sees the same nominal scene, two-impulse demonstration plan and eight alternatives (five single and three double pushes). Only the observed 1.5-second trajectory can distinguish the settings. Public requests contain 18 samples at 12 Hz, the plan, actions and nominal world. The evaluator keeps hidden programs, target paths, pair metadata and objectives out of the predictor interface. Use opaque IDs only to join results. Test each request independently.
- The solver varies global gravity or the driven body's properties, accelerations and torques. It recomputes the fields every physics tick, with component bounds of 32 m/s² and 10 N·m. Other bodies respond through the normal scene systems and contacts. The experiment concerns this range of rigid-body behavior.

## Pilot validation

The generated sample uses 240 training meshes shared across three p0 rosters (one extra command pass for 24 laws), 120 separate validation meshes across those rosters, and ten pilot meshes. There are 19,200 fitting and 7,200 validation clip records. The pilot has 420 pairs and 839 distinct requests. One pair produced identical inputs, so it has a single stored request and no strict goal. The scorer retains both sides.

An informative pair needs a visible difference of at least 5 cm in the demonstration and an action producing at least 20 cm endpoint separation at every simulation rate, with at most 10 cm drift from the 120 Hz reference. There were 410 visible and 369 informative pairs. The strict planning test independently requires a visible demonstration and a common target sphere with disjoint winning actions. The hit or miss decision must agree at 120, 240 and 480 Hz with at least 2 cm clearance. A solve requires choosing correctly for **both** settings.

| Pilot cell, full roster | Strict solves by frozen analytic estimator | Forecasts exchanged between twins |
|---|---:|---:|
| Familiar family, familiar law | 44/85 | 1/85 |
| Familiar family, held-out law | 12/24 | 1/24 |
| Familiar family, held-out combination | 16/45 | 0/45 |
| New family, familiar law | 37/79 | 0/79 |
| New family, held-out law | **9/22** | **0/22** |
| New family, held-out combination | 15/39 | 0/39 |
| Total | **133/294** | **2/294** |

Exchanging forecasts is equivalent here to exchanging the demonstration trajectories because the other public inputs match. This control shows the estimator uses the demonstration. The pilot has just one layout per family. It cannot establish a reliable scaling trend. The coincidental count of 294 goals is unrelated to the previous benchmark's 294 goals.

All 30 pairs in the primary cell were informative. **Bungee produced zero strict goals** in either family group. Keep the strict denominator visible. An exploratory secondary metric added after inspecting coverage measures whether each twin chooses the nearest action to a common point, even when a hit is impossible. Different winners must be guaranteed by the measured cross-rate drift bounds with a 2 cm margin. The estimator got 113/301 overall, 9/27 in the primary cell and 0/4 on bungee in new families. These counts can overlap strict cases. Never add them to the solve count. Use endpoint and counterfactual displacement errors on the full eligible sample alongside planning.

Before comparing trained systems, lock a larger final panel size, seeds, scoring and selection rules. Report per-law coverage and paired uncertainty over whole layouts with all twins, actions and seed results kept together. Keep the pilot out of final scores.

## Reproduction without training

Run from the project root with the sandbox dependencies and project Python environment installed. Tested with Node 24. The following commands recreate the sample on a fresh root. The build commands resume verified blocks. The predictor refuses to overwrite existing forecasts, so skip that line when rechecking the saved sample.

```powershell
$dir = 'sandbox/pilot/gen2-data'
$data = 'sandbox/test-output/gen2-data-v1'
$py = '.\.venv\Scripts\python.exe'
node "$dir/build.mjs"
node "$dir/check.mjs" --designOnly
foreach ($d in 6,12,24) {
    node "$dir/build.mjs" --split train --d $d --p 0 --layouts 240 --workers 4
    node "$dir/build.mjs" --split valid --d $d --p 0 --layouts 120 --workers 4
}
node "$dir/build.mjs" --split train --d 24 --layouts 240 --passes 2 --workers 4
node "$dir/build.mjs" --split pilot --layouts 10 --workers 4
node "$dir/inventory.mjs" --report "$data/inventory.json"
& $py -B -m afterimage_wm.gen2_data.check
& $py -B -m afterimage_wm.gen2_data.predict --split pilot
node "$dir/evaluate.mjs" --split pilot --predictions "$data/pilot/analytic.jsonl" --report "$data/pilot.json"
node "$dir/check.mjs" --report "$data/check.json"
```

The design check covers 450 roster blocks through 6,000 layouts. The full check validates the sample, inherited laws, deterministic replay, all 30 trajectory perturbations, probe labels, shared panels and held-out nearest-action certificates. The Python check runs 300 frozen conditioning calls. The inventory checks every materialized bank, including future rotations, for checksum errors, geometry overlap, mismatched versions and missing prefixes. It does not decode private answers.

### Expanding one bank

Select `--p 0` through `--p 3` at 6 or 12 mechanisms. At 24 use only `--p 0`. Build the two largest arms separately so they share the initial blocks. Multiplying 6,000 layouts by 25 passes in one command would request a much larger experiment outside the matrix.

```powershell
node "$dir/build.mjs" --split train --d 24 --p 0 --layouts 6000 --passes 1
node "$dir/build.mjs" --split train --d 24 --p 0 --layouts 240 --passes 25
```

At the observed compression rate, the two arms together need roughly 0.58 GB per full roster and about 5 GB for all nine, before forecasts or checkpoints. Use `--out` for the Node tools and `--root` for Python on another volume. Generate entire blocks of 120 layouts for train/valid and 10 for pilot/test. Use one writer per bank. Changed generator signatures require a fresh output root.

### V2 integration

`examples` reads nested prefixes, `draws(job)` streams a deterministic update schedule, and `tensors(row)` separates the nominal scene, conditioning inputs and supervision. Condition on observed trajectory, nominal replay and demonstration commands together. Each pair has its own command sequence. Batch all three arguments together when adapting the old fixed-command training loop. The targets include actor properties, gravity, state probes, field values, alternative commands and actor endpoints. Evaluation uses `requests` to supply only public observations. No trainer or checkpoint was modified.

