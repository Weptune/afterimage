# Afterimage · Measuring scale under a consumer GPU budget

[Run matrix](matrix.csv) · [Measured forward passes](local-forward.json) · [Planning arithmetic](budget.json) · [Design and validation code](../../../afterimage_wm/scaling_plan.py) · [Forward-only prototype](../../../afterimage_wm/profile_scale.py)

**18 December 2026. All eight local runs finished and replayed successfully.** [Results](RESULTS.md) · [Pilot guide and transfer controls](PILOT.md) · [Preflight record](preflight.json) · [Explore the mechanisms](mechanisms.html) · [Generator and audit](GENERATOR.md). No GPU rental or final test draw took place. This plan measures scaling within one architecture. A separate comparison will be needed to establish an architectural advantage.

## Question and estimands

Given the same three one-second demonstrations, how much better can a frozen model choose actions in new physical worlds when we independently change capacity, the number of unique experiences, or the variety of training mechanisms? Which change improves decisions most per GPU-hour, under an interactive inference budget?

| Factor | Low | Middle | High | Controlled comparison |
|---|---:|---:|---:|---|
| Transformer parameters | 104,808 | 904,232 | 4,862,376 | Vary width 32 / 96 / 224. Match the data, schedule and training recipe. |
| Unique paired layouts | 768 | 3,072 | 12,288 | Same generator, family mixture, support budget and updates. Smaller banks are prefixes. |
| Distinct training mechanisms | 3 | 6 | 12 | Same number of examples, starts, commands, tasks and dynamics categories. Rotate which mechanisms are included. |

**Volume** means more distinct paired episodes drawn from the same distribution. It increases unique layouts and coefficient draws together. At fixed exposure it trades repeats for novelty. **Diversity** means breadth of physical mechanisms at fixed experience count. It deliberately excludes camera appearance, map topology, number of objects and objectives. Broader mixtures have fewer examples per mechanism. The volume × diversity interaction tests the cost of that dilution. Size at fixed exposure also changes compute. Report that separately from quality at fixed cost.

### Run order and cost controls

| Stage | New runs | Cumulative | Purpose |
|---|---:|---:|---|
| Pilot | 8 | 8 | All low/high combinations for one seed and one panel. Check feasibility, useful gradients, controls and metrics. |
| Remaining corners | 88 | 96 | Replicate all eight combinations over four mechanism panels and three paired seeds. Estimate main effects and interactions. |
| Interior | 228 | 324 | Fill the 3 × 3 × 3 design only if curvature or the interaction patterns affect a decision. |
| Optional large models | 24 | 348 | Add 19.36M and 52.15M at the largest data and diversity setting only. Compare against the same 12 blocks at 4.86M. |

The last two stages are independent options after the corners. The 19M and 52M points cannot identify their interactions with volume or diversity. The eight pilot jobs count only if the protocol is unchanged. If implementation, learning rate, dataset or scoring changes after the pilot, regenerate and repeat the affected block under a new design ID. Never combine successful jobs from different recipes.

Use a practical effect of +0.01 in utility on the 0–1 scale, chosen before fitting. Advance to the large widths if size at high volume and diversity clears that threshold on the development comparison, its paired interval excludes zero, and the direction is stable across the three seeds. If only diversity helps, expand training coverage first. If the best larger model is still improving at the last update, check optimization length before calling a plateau. If none improve, examine whether source fit, evidence use or the held-out task is limiting before spending on scale. Full results should include nulls.

## Fixed task and model

Keep the [hidden-physics contract](../afterimage-wm-hidden-physics/README.md). One disk, four rails, identical visible twins, three matching XY demonstrations at 20 Hz, a distinct query reset, 25 candidate impulses, 20 XY forecast steps, five objectives and two goal sets. Forecasters receive no goals, family identifiers, coefficient labels, twin IDs or future query states. Use the same scoring rule with no test-time gradient steps. The former 103K direct and rollout models are historical references only. A 105K transformer changes architecture and must be the new small anchor.

Use one dense, bidirectional pre-norm transformer with eight layers, 32 channels per head, 4× GELU feedforward expansion, no dropout, fixed 72-token sequence, and learned positions. Only model width and its corresponding number of heads change. The [tokenizer](../../../afterimage_wm/scale_tokens.py) allocates 60 tokens to three traces, five to visible bodies, one to reset displacement, one to the query impulse and five to four-frame output blocks. Each input has 16 numeric slots with a fixed schema per token type. Use relative XY, finite differences, known impulses, time and visible geometry. Fix units and normalization globally. Randomize support order once per episode, identically across runs. Predict all 20 XY displacements in parallel. This directly tests a general architecture before spending on specialized recurrence.

The pilot uses AdamW with FP32 parameters and moments, BF16 autocast, peak learning rate 0.0003, betas (0.9, 0.95), weight decay 0.01, gradient norm clip 1, 240 warm-up updates and cosine decay to 0.00003. Use Smooth L1 on displacement × 4 with beta 0.10. Final update is primary. Keep loss and held-out development snapshots at 300, 1,200, 2,400 and 4,800 updates. Fix precision, kernels and effective batch across widths where possible. A common learning rate may favor one width. If necessary run a separate equal-budget learning-rate sensitivity check on development data and label it separately.

## How the comparisons stay paired

Every update uses 64 paired layout/action draws, both twins per draw. At 4,800 updates every run sees 614,400 supervised trajectories. A microbatch of 32 individual examples with four gradient accumulation steps gives the same effective batch of 128. Never split twins across an accumulation boundary. Only step the schedule and optimizer once per effective batch.

| Paired layouts | Distinct query trajectories | Repeats | First full pass |
|---:|---:|---:|---:|
| 768 | 38,400 | 16 | 300 steps |
| 3,072 | 153,600 | 4 | 1,200 steps |
| 12,288 | 614,400 | 1 | 4,800 steps |

The [schedule generator](../../../afterimage_wm/scaling_plan.py) folds each large-bank trajectory ID onto the smaller banks, keeping its action index and mechanism assignment. Preserve the generated action ordering at each pair ID. Use deterministic, separate random streams keyed by bank seed, pair ID and purpose for geometry, menu, trial order, goals, latent quantile and twin order. Coupling keys must exclude width, panel, volume and diversity. Map the same quantile through each mechanism's frozen parameter range. Do not generate cases by filtering for a particular model's failures. The first-pass snapshots are descriptive checks, since training exposure and learning-rate phase differ.

### Balanced physics mixtures

The source family pool is below. Each cell changes one response while other parameters stay nominal. The first column is the familiar bank. All nine additional laws are implemented in the [source simulator](../../../afterimage_wm/scale_physics.py).

| Category | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Impulse response | Mass | Axis-dependent gain | Saturating launch speed | Fixed launch-angle offset |
| Continuous force | Viscous decay | Quadratic drag | Constant wind | Spring toward arena center |
| Wall contact | Restitution | Tangential speed loss | Speed-dependent restitution | Axis-dependent restitution |

For each of four panels the 3-family bank takes one column, the 6-family bank adds one column, and the 12-family bank includes all columns. Each family gets the same number of layouts within its bank. The added column rotates with seed. The six two-column combinations each appear twice across the twelve blocks. For every fixed layout index across all four panels, each mechanism in its category appears once at **every** diversity tier. The eight pilot jobs alone lack that protection.

Within each seed use one initialization per width across all data cells, one base layout bank, and a common order. Panel rotations share geometry. The three seeds jointly vary initialization and data draws. Report their spread without claiming 12 independent random seeds. To decompose initialization versus dataset variance later, cross the three initialization seeds with the three bank seeds on a small subset.

Before fitting, freeze all new mechanics, unit tests and parameter bands. On a separate simulator-only calibration draw check paired public identity, distinct support commands, measurable divergence, sufficient excitation of contacts, numerical convergence and nonzero common-action gaps for each family. Match broad speed, contact-frequency and displacement ranges where feasible. Publish these distributions and family-level results since changing which mechanisms are sampled can change intrinsic difficulty. Check that rotated impulse and sustained curl are physically distinguishable over time.

## Evaluation and analysis

- Use disjoint source-development layouts for optimization checks. Reserve separate transfer-development equations for stage decisions, for example time-varying wind and a nonlinear spring. Keep their parameter bins and layouts separate from training and final test. Lock all selected checkpoints and comparisons before one final draw. If intermediate decisions use a test equation, relabel it exploratory.
- Dry friction and signed curl are useful **legacy diagnostics** with new layouts. Both have already influenced this project's thinking. For the primary new-law test propose four additional withheld families, such as a spatial vortex, a softened off-center repulsive field, discrete velocity kicks on crossing a hidden strip, and an oblique wall reflection that transfers normal speed into tangential speed. Confirm identifiability from three demonstrations before freezing these tests. Use a separate stream with 256 matched pairs per law shared by every model. If a law cannot be observed, report that separately as an ambiguity challenge. Do not select tests after seeing model scores.
- Use one common evaluation distribution across all cells. For secondary tests, distinguish evaluation on the fixed 12-law pool from evaluation on mechanisms actually seen in each individual cell. Rotated small panels may never train on mass or drag. Do not silently label these familiar. Also report out-of-range coefficients and new combinations, motion error over time, and transfer to changed arena aspect ratios.
- Primary outcome is macro realized utility minus the best common-action ceiling, averaged equally over the four fixed fresh laws. Report each law, fraction of attainable gap recovered, matched minus twin-swapped evidence, and trajectory error with the blind floor. A stringent adaptation claim requires both positive excess over the ceiling and evidence sensitivity. Include the benefit and failure cases of replay, the legacy equation estimator and a stronger fixed estimator that knows only the available source families. Train blind controls for shortlisted sizes as a separately budgeted follow-up. Record failures and unsupported inputs.
- On the 96 corners compute each high-minus-low effect holding the other two factors fixed, then average those four differences. Compute pairwise differences of those differences and the three-way contrast. Only compare paired cells within the same seed and panel. At 324 runs add adjacent-level contrasts and curvature. Report point estimates, all seed means and leave-one-panel-out sensitivity. For paired layout intervals resample whole twin pairs within each law 10,000 times using identical indices for all cells. Preserve both goals and all objectives. These intervals are conditional on the trained runs and laws. Use simultaneous bootstrap intervals across the seven prespecified factorial contrasts for confirmatory claims. Do not fit or extrapolate a universal power law from three scales.
- Fixed exposure answers what capacity buys given the same data stream. Separately plot quality against measured training GPU-seconds on a single GPU type and against inference p95 latency and peak memory. Compare saved checkpoints at shared measured budgets where ranges overlap. If a strict compute-matched claim matters, run fresh equal-time schedules with the same number of hyperparameter trials per width. Do not equate equal updates with equal compute.

## Local results and rental decision

The [original resource note](RESOURCES.md) records preflight estimates. See [measured pilot times](RESULTS.md) for the actual training cost. The [pilot runner](../../../afterimage_wm/train_scale.py) loads one bank at a time. Its default command only lists the eight jobs.

Recreate the matrix and audit with `python -B -m afterimage_wm.scaling_plan` from the project root. The standard-library check reads the saved profile, verifies parameter counts, balances every roster, checks all paired schedules, and writes the CSV and budget. An optional new forward-only measurement uses `.\.venv\Scripts\python.exe -B -m afterimage_wm.profile_scale`. Preserve the existing measurements before profiling another GPU.
