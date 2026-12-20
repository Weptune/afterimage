# Afterimage · Build a shot planner you can challenge

Decision record · 17 December 2026 · starting point `exp/afterimage-wm-v1` at `04a0d27`

## Decision

Keep the learned, action-conditioned world model and its private memory. Pause the larger training sweep and PushT integration. Spend the next cycle finding out whether the model helps a person or controller choose a shot when the target is hidden. Give the current architecture a fair opportunity to fail.

**Product promise** — Watch a short sequence, change an earlier push, and see which follow-up shots should bring the hidden puck out the far side. Pick one and verify it. A user can challenge the recommendation on a fresh scene.

**Research question** — Can a model reuse the common part of many imagined trajectories, preserve the state specific to each trajectory, and choose good actions as reliably as a dense model with lower latency on a laptop GPU?

These are separate goals. A compact recurrent model could win the product test. The sparse architecture earns a separate claim only if a measured advantage survives strong comparisons. No current result establishes priority or state of the art.

## Who would use this?

The first plausible user is a developer building a camera-based controller for a tabletop task. They have recent frames, a calibrated set of possible controls, and a goal. They want to evaluate alternative moves before spending a physical attempt. The useful answer is an action and the range of nearby actions likely to work. A second user is a researcher testing whether a model remembers an object when it disappears.

When the exact simulator and current physical state are available, use them as the practical baseline. There is little reason to replace a fast, accurate simulator for this table. The learned model's opportunity is when only past images and commands are available, or when batching beats a fair alternative. That opportunity remains unvalidated beyond simulation. Treat a camera transfer test as a later product decision, with no requirement to buy equipment now.

## Where we are

| Question | Current evidence | Missing proof |
|---|---|---|
| Can it use learned memory? | Yes on a narrow task. With independent references on the matched-action set, 28/32 pairs correct, 0/32 after erasure and 29/32 matching the donor after a swap. | What it remembers beyond a lane cue, and whether a continuous physical difference changes the selected move. |
| Does the imagined push require the image? | The current in-delay test still gave 36/36 pairs with the same image supplied everywhere. | An experiment in which different visible starting geometry changes the right response to identical commands. |
| Can it generalize across aim? | A combined rule scored 115/116 original pairs versus Afterimage's 112/116. Across 1,800 new shots on 36 existing layouts, the lane rule scored 92.6% contact accuracy, dense 87.6% and sparse 84.1%. | Held-out layouts and decisions scored by actual exits. Contact and exit are different. The two reported experiments have different units. |
| Is it fast enough? | The B1 timed rollout on random latent inputs took about 650 ms versus 1,992 ms dense at 256 branches. At 16 branches sparse took 287 ms versus 124 ms dense. | Camera-to-recommendation latency and repeated edits for a real candidate menu. The current player uses recorded scores. |
| Is it usable? | A trained checkpoint, replayable simulator, interventions and an offline viewer exist. | A working loop from a fresh observation through a decision to an independently scored outcome. |

**Distance to the goal.** One substantial integration milestone separates us from a live prototype. A harder learning milestone separates us from a convincing advantage. Generalization to camera footage and public benchmark leadership are separate, open questions. Estimate training time after measuring the first revised pilot.

## The one-minute demo

1. **0–10 seconds.** On one large table a bright puck vanishes under an opaque bridge. The person watching chooses a follow-up shot. Record their choice before revealing a forecast.
2. **10–22 seconds.** A strip beside the table shows a score for each of 25 possible offsets. Highlight the model's pick and the visitor's pick. Show a distinct mark for a predicted glancing hit that stays under the bridge. Only show a probability if calibration supports it.
3. **22–35 seconds.** Run the two choices from cloned physics states. Reveal where the puck actually appeared. Score both. Keep the model prediction locked before simulation.
4. **35–48 seconds.** Rewind and change only the first push. The visible table settles into the same image. The band of useful shots should move. Keep the old recommendation as a thin marker, then replay it against the new recommendation. This is the memorable moment.
5. **48–60 seconds.** Offer a new random scene and a memory-off toggle. Reveal a cutaway of simulator truth only after prediction. Show real latency and recent success across all attempts, including failures.

Use a single camera, strong color contrast and a clearly labeled distinction between model forecasts and simulator replay. The model currently predicts outcomes. Do not draw invented flight paths or show simulation as generated video. A later trajectory overlay requires trained and evaluated intermediate predictions. A replay mode is useful for sharing and must be labeled.

## Define a useful win before training

**Primary task.** Given only observed RGB history and permitted command history, choose one second shot from a fixed menu of 25 equally spaced offsets between −12 cm and +12 cm. The first push is either observed or proposed. In the imagined case, no simulator frames are returned after the fork. The preferred shot brings the puck out of the far side. Follow the existing simulator's exit definition and record contact separately.

**Robustness.** Score each aim under a predeclared small execution error, initially −5, 0 and +5 mm with equal weights if valid for the scene. Keep commands within actuator and table limits. A candidate's utility is the fraction of the three runs that exit successfully. Rank by predicted exit utility with the same tie-breaking rule for every method. Record the actual chosen nominal shot as well. If directly scoring all three perturbations costs 75 predictions, include them in timing. Start with nominal scoring for the smoke test.

**Main score.** For each scene, compare the chosen shot's realized utility with the best available utility. Average this gap over scenes. Lower is better. Report actual exit success alongside the gap, the fraction of scenes with any successful shot, and performance on solvable scenes. All-impossible scenes give every policy zero gap, so list them separately. Show whether the winning method also beats always aiming at a fixed lane center. Keep the contact accuracy, exit localization, calibration and intervention tests as diagnostics.

**Proposed targets, not results.** Freeze or adjust these once on development data before opening the final split.

- Aim for a gain of at least 5 percentage points in realized exit success over the strongest simple image-and-action baseline on the same scenes, with a paired 95% interval above zero. If simple methods are already near the ceiling, report that and reconsider the task.
- For an efficiency claim, target at least 2× lower median input-to-choice time relative to a competitive memory-matched dense model on the same hardware and menu. Require the paired lower confidence bound for sparse minus dense success to exceed −2 percentage points before claiming parity. A small pilot may be inconclusive. Do not turn a point estimate into evidence of equivalence.
- For the demo, target under 500 ms for a fresh recommendation and under 100 ms for a repeated edit from a cached prefix. Report p50 and p95 separately for fresh inference, cached inference and lookup. Use an explicit run button if updates take longer. A smooth slider over stored predictions is a separate UI measurement.

## Work in order

### 1 · Establish the decision and a valid test without training

**Deliverable** — A scene generator, a scoring script and a small table showing whether history, geometry and the choice of shot can each change outcomes. Start with 12–20 development layouts. This is a debugging sample.

- Preserve B1 data, weights and results. Use new output directories. Start from [the current environment](../afterimage_wm/env_hidden_collision.py) and [the existing generator](../afterimage_wm/build_gate_b1_dataset.py). Remove acceptance conditions that force the label to equal a lane sign. Keep physics validity checks, geometry bounds, substep contact labels and zero visible target pixels during the delay.
- Within a scene family, cross two visibly different starting puck positions with two possible first pushes. Keep the bridge, pusher home, light, distractors and control coordinates fixed across the geometry change. Give each combination the same shot menu. Include both observed entry and fully imagined entry. Avoid disclosing the task type through an artificial first-action convention.
- Verify two effects separately. With commands fixed, changing visible geometry must sometimes change the useful shot range. With the same observed prefix, changing only the imagined push must sometimes change it. Look for scenes where replaying the old pick fails. Check that input resolution actually distinguishes the relevant changes.
- Keep naturally occurring same-side misses, glancing hits without exits, both-hit, both-miss and no-solution examples. Do not filter for a preferred model or forced label pattern. Keep a natural distribution for the main score. Report a separate challenge subset with changed optimal actions, selected by a documented physics criterion.
- Save simulation state for scoring only. Never supply hidden coordinates, segmentation, contact labels or post-fork images to the predictor. Check pixel equality at the silent cut on matched examples. Log dropped samples and reasons. Keep every derivative of a starting layout, including all offsets, in one split.
- Profile the simulator first. Clone at the silent cut, score contacts without rendering every frame, and render final visibility only when needed. Store each shared prefix once. Estimate runtime and disk use before expanding.

**Stop condition** — If the same two fixed shots solve almost every scene, images cannot distinguish the changed geometry, or a command-only rule suffices, revise the scene design once before training. If the task remains trivial, report it as an educational memory demo and choose a different physical decision.

### 2 · Evaluate existing weights and cheap alternatives

**Deliverable** — One reproducible command that exports raw decisions and simulator outcomes per layout. Reuse [the evaluator](../afterimage_wm/eval_gate_b1.py). The current checkpoints are a zero-shot diagnostic on a changed distribution.

- Compare fixed aim, the combined lane rule with a predeclared lane-center choice, a compact action-only predictor and a camera tracker with simple motion extrapolation. Train a small recurrent image-plus-action predictor as the first learned control. Give every deployable method the same permitted input and candidate menu. Include the true-state simulator as a labeled upper bound.
- Run the saved dense and sparse checkpoints, using the exit head to choose shots. Shuffle images while preserving commands on matched examples. Remove memory, swap it between compatible imagined states and compare to the actual donor outcome, including cases where it should stay the same. A flip on every swap is not a goal.
- Give each distinct observed history its own reference. Only share across children of that history. Check that reordering candidates, removing an unrelated candidate and evaluating one candidate alone leave its forecast stable within measured numerical tolerance. Keep the zero-action reference as the default.
- Report separate results for fully imagined forks, observed entries, held-out geometry and longer delays. Use paired bootstrap intervals over independent base layouts, keeping all actions and sibling scenes together. Choose final sample size from development variance and the desired precision. Reserve fresh layouts for the final run.

**Decision** — If tracking and simple dynamics already saturate this problem, ship the best simple solution for the interaction and narrow the research claim. If the simple baselines leave meaningful room, proceed.

### 3 · Train the smallest informative pilot

**Deliverable** — A comparison on the revised data using one seed first. Lock model selection on validation. Benchmark representative execution and wall time before scheduling more runs.

- Keep the frozen encoder, observation memory, private writable memory, sparse rollout and outcome heads initially. Start with the compact recurrent control, dense memory and persistent sparse memory. Use identical data, targets and evaluation rules. Include intermediate latent or trajectory error if claiming a useful forward model.
- If all models fail, test whether a tracker can recover the visible starting state and whether a model given privileged state can solve the dynamics. Fix observability or supervision before adding capacity.
- If dense succeeds and sparse fails, inspect routing near contact, reference drift and memory writes during constant commands. A stationary command need not imply a stationary world. Change one factor per run.
- If sparse is competitive, add strict reset with memory and active-only with memory. Budget-match and check convergence. Only then run multiple seeds on the contenders. If a simpler method wins, keep it. If slots carry the effect, credit the slots. Do not attribute the gain to persistent residuals without a controlled comparison.

### 4 · Make the mechanism useful in the demo

**Deliverable** — A local example and thin interface that ingest a new history, fork a first push, score a menu, and verify the selected action. No cloud service is required.

- Split [rollout execution](../afterimage_wm/models_gate_b1.py) into observe, advance, snapshot, branch and score operations. Cache the prefix once. Snapshot spatial state, private memory, reference state, residuals and previous control. Invalidate descendants when an earlier action changes. Never share a mutable buffer across siblings. Test cached versus full replay, order invariance and agreement after edits.
- Compare prefix caching on dense and sparse models alike. The main interactive workload is repeated edits. A dense cached model may win at this scale. Time RGB encoding, prefix, candidate updates, scoring, transfer and UI separately. Record hardware, precision, menu size, peak memory and p50/p95.
- Build one table with the one-minute interaction above. Verify a new random scene, an intentionally difficult shot, a no-solution scene, a memory-off case and reopening a saved replay. Include an example command, weights/config hashes, fixed seeds and raw predictions.

**Only afterward** — Use PushT if the question is whether the efficiency advantage transfers to public planning. Use a recorded camera tabletop test if the question is practical usefulness. Pick one based on the result. Defer video decoding, general SDK packaging, more environments, larger models and paid GPUs until a measured bottleneck calls for them.

## Resume here next session

> Read this plan and the B1 evidence at 04a0d27. Preserve existing checkpoints, evidence and unrelated files. Implement only Step 1 and the inexpensive fixed-aim, lane and action controls from Step 2. Produce a small reproducible report showing the useful shot intervals and old-pick failures across crossed starting geometries and first pushes. Verify visibility, grouping, observability and physical contact/exit labels. Show all scene counts, rejection reasons and a runtime estimate. Stop before new training or a broad sweep and recommend whether this task is worth learning.

Evidence in this checkout includes [B1 code and reported metrics](evidence/afterimage-wm-gate-b1/README.md), [per-pair predictions](evidence/afterimage-wm-gate-b1/gate_b1_full_raw_predictions.json) and [the verifier](../scripts/check_gate_b1.py). The separate independent audit and offline player are linked in the accompanying chat. The audit and local checkpoint caches are not guaranteed to exist in a fresh Git checkout.
