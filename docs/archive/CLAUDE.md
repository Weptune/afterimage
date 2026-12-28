> **Historical document.** For the current project, see the [README](../../README.md) and [contributor guide](../../CONTRIBUTING.md).

# Afterimage

**[Read the complete paper](../../paper/main.pdf)** · [Editable source](../../paper/main.tex) · [Standalone TeX archive](../../paper/afterimage-tex.zip) · [Build and reading guide](../../paper/README.md)

The paper follows the project from the first wall forecasts through memory swaps, two locked maze studies, moving doors, parity, choosing a camera and testing what the agent learned about the wiring. Pages 31–33 show how to check that wiring when one physical measurement can be wrong. Pages 34–38 ask whether the agent can recognize an unreliable display, choose evidence and notice a repair. Page 39 tests model width and derives the one-check limit. Pages 40–44 test how training scale changes visual prediction and why an inspection policy fails at 32 bays. Pages 45–48 test up to 16 plausible targets, a fallible reference and the value of deciding when to investigate. Pages 49–51 show an agent using learned visual predictions to decide when its checks are redundant. Pages 52–55 show when pushing a door can expose a lamp failure and why a planner tries a door it has already ruled out. Pages 56–60 remove the supplied fault list and ask whether the cart learns when to try a different experiment. Page 2 links to the questions, page 67 maps the evidence and pages 68–72 give individual runs and training details. The first locked study was inconclusive overall. The second passed on its own terms. The later door and inspection experiments are development results.

For future edits, keep one manuscript rooted at `paper/main.tex`. Run `python paper/build.py` from the project root. Read [STATUS.md](STATUS.md) for current work and the [latest evidence index](../evidence/unnamed-states/README.md) for reproduction.

## Earlier project notes

The material below records the state of the project at earlier milestones.

**Start here on main, 14 December 2026.** Read the [current assignment](CLAUDE_AFTERIMAGE_RESEARCH_PROMPT.md), the [independent review](../../artifacts/latch-v1/INDEPENDENT_REVIEW.md), and the [latch pilot evidence](../evidence/latch-development/README.md). The earlier handoff below explains the paper and the experiments that led here. The first latch pilot is complete. Its native policy always chose left, while supervised readers with known timestamps and a hand-written rule recovered the right choice on all 768 development episodes.

On a fresh clone, run this once from the repository root using the project Python environment. It creates a working copy of the checkpoint, training log, review, probe code and expected results. The command stops if `runs/latch` already exists. In that case compare the existing files with `artifacts/latch-v1` and copy only missing inputs. Use the tracked JSON as the reference when rerunning the probe.

```sh
python -c "import shutil; shutil.copytree('artifacts/latch-v1', 'runs/latch')"
```

The full training streams and earlier door-model weights are separate local artifacts. The first frozen latch analysis uses the included checkpoint and regenerates its small evaluation set.

**Start here. Snapshot prepared 13 December 2026.** The owner wants one readable, evidence-driven paper with real simulator visuals. The proofread scientific baseline is commit `7f485e1` on `codex/dream-study-handoff`. The paper is [paper/main.pdf](../../paper/main.pdf). The latest completed experiment tested which door a new observation belongs to. **Update on the door-sequence branch.** The paired generator, seed-1729 pilot and large-sign extension described in Section 6 are complete. The proofread baseline is followed by a manuscript section reporting these single-seed development results. Read [the sequence evidence](../evidence/door-sequence-development/README.md) and [the new section](../../paper/door_sequences.tex) first. The next mechanistic question is whether supplying the correct assignment can rescue hidden status when that status is still retained.

## 1. Get the right checkout

On the owner's Windows machine the working checkout is `C:\Users\abhin\afterimage`. At handoff preparation, the GitHub branch pointed to `38bc711`. That revision predates the door experiments, their figures and the proofread manuscript. Check what you actually have. A fresh clone of the public branch can be older than this document. The earlier Zenodo PDF linked on the title page is a prior version of the same paper.

```powershell
git status --short --branch
git log -4 --oneline
git merge-base --is-ancestor 7f485e1 HEAD
if ($LASTEXITCODE -ne 0) { throw "This checkout predates the proofread research baseline." }
```

**If you received the portable handoff ZIP**, extract it to an empty folder. From that folder, clone the included Git bundle and copy the accompanying weights. These commands assume a new destination named `afterimage`. On the existing owner checkout, skip the clone and the copy.

```powershell
git clone -b codex/dream-study-handoff ./afterimage.bundle ./afterimage
if ($LASTEXITCODE -ne 0) { throw "Bundle clone failed" }
Copy-Item -LiteralPath ./runs -Destination ./afterimage/runs -Recurse
Set-Location ./afterimage
git remote set-url origin https://github.com/Weptune/afterimage.git
git status --short --branch
```

The bundle carries the branch history. The sibling `runs` folder carries five original Round 3 selective checkpoints plus five small supervised stripe matchers. Full old training datasets and other families' weights live separately. All material needed to reconstruct the locked C/D verdict from saved rows is in Git. Fetching a newer remote is fine. Preserve local commits and the owner's untracked files when switching machines. On the owner machine, `Claude outputs/` contains unrelated untracked images.

**Authority when documents disagree.** Use the locked manifest, archived rows and scorer for a registered result. Use the development evidence folder and its generating code for a later experiment. Use the proofread TeX for paper wording and this document for the next assignment. [GEMINI.md](GEMINI.md), [PROJECT_PLAN.md](PROJECT_PLAN.md) and [the older draft](../paper_draft.md) explain the research history. Their instructions to await A/B approval or resume a 2026-12-08 experiment describe an earlier stage. [RESEARCH_LOG.md](RESEARCH_LOG.md) records decisions, and [the review plan](../../paper/REVIEW_PLAN.md) lists scientific objections and publication tasks.

## 2. Understand the problem in five minutes

An agent sees two passages. The lights go out. When vision returns, one frame shows that the front passage changed. The side passage is out of view. A model can do very well on the front by throwing away everything it remembered. Ask about the side as well and the cost becomes visible. Watch the [recorded junction episodes](../../paper/figures/recorded_routes.pdf), then the [two-door animation](../evidence/painted-route-development/route_replay.gif).

| Term | Meaning in this project |
|---|---|
| World model | An action-conditioned predictor of future camera frames. During darkness it advances its latent state using actions. The sign matcher used later is a separate supervised model. |
| Return or recontact | Vision resumes after a blind interval. A history is the earlier sequence of observations and actions. |
| Donor | A controlled alternative history or model state from another maze. Swapping a whole state can change many facts at once. |
| Readout or probe | A fitted measurement of information accessible from model features. A change in its answer can reflect a change in retrieval. It does not by itself establish that a stored vector was erased. |
| Gate | A mechanism that reduces attention to earlier tokens when a new observation arrives. Whole-frame gating suppresses all earlier tokens. Selective gating assigns a penalty per token. |
| Joint accuracy | The fraction of trials on which both door or passage answers are correct. Identity accuracy asks a different question: which earlier door has returned? |
| Training seed, layout, trial | Independently fitted models have different training seeds. The same layout can be used for several seeds, counterfactuals, models and conditions. Those rows are paired measurements. |
| Locked vs development | A locked result comes from a protocol, code, weights and scoring rules fixed before evaluating reserved worlds. The same-heading and repainted-door studies are development evidence, even when their evaluation examples were unseen in training. |

## 3. How the project got here

1. **World prediction and wall recall.** The original compact recurrent predictor struggled to identify the wall it had seen after a look and return. On the frozen rotation benchmark the full-clip GRU scored 128/256. A 24-slot visual bank indexed by relative turns scored 256/256 for three codec initializations. Swapping the bank transferred the wall choice. A geometric RGB reference also scored 256/256. This established a controllable memory intervention at a fixed location. Moving forward or backward invalidates that bank. [Wall recall study and controls](../wall_memory_study.md)
2. **Could a mistaken prediction survive real evidence?** Whole-state donor swaps entangled different histories. Matched-history interventions, calibrated readouts, random shams and planted persistence made the question more specific. The replacement GRUs showed little reliable immediate carryover under the stronger controls. Planted persistence was detectable. The original five long-run GRU checkpoint files were unavailable, so the replication used replacement weights. [Replication and limitations](../evidence/dream-replication-20261208/README.md) · [Matched-history assay](../evidence/matched-history-20261208/README.md)
3. **Dark recurrence and navigation.** Some Transformer errors reappeared when vision went dark after a correct observation. In development, misleading histories sometimes stalled the agent in an open corridor. A stationary wrong-forward prediction is a decision. A simulator collision requires an executed action. [Executed navigation](../evidence/executed-nav-20261209/README.md) · [Natural recurrence](../evidence/natural-recurrence-20261209/README.md)
4. **First locked experiment, A/B.** Both cohorts supported the natural-error recurrence endpoint. The navigation endpoint missed registered requirements. The overall verdict was `UNREPLICATED_OR_INCONCLUSIVE`. The two endpoints, error recurrence and physical navigation, must retain their separate verdicts. **The study was completed.** [A/B scorecard](../evidence/confirmatory-final/README.md)
5. **A strong reset created a new problem.** Broad gating reduced carryover after a clear view. A clean observation of the front, however, tells the agent nothing directly about the hidden side. Confidence in the frame and relevance to a particular memory are different questions. This motivated the two-fact junction and the training-matched selective gate. [Round 2](../evidence/round2-epistemic-v2/README.md) · [Round 3 development](../evidence/round3-selective-update/README.md)
6. **Second locked experiment, C/D.** The selective model beat the matched whole-frame model on the conjunction of front and side answers. A later development audit found that a simple heading rule reached similar joint accuracy. We then constructed door pairs with the same heading to force a choice about identity. See the results below.

## 4. What the paper actually establishes

### The locked junction study

The test uses a deterministic raycaster with 64 × 48 RGB frames and independently toggleable passages. In the primary arm the earlier front state is wrong and the earlier side state is correct. Changing only the side state leaves every RGB value of the return image identical. After the glimpse, one copy of the state waits four dark steps and answers the front question. Another turns six dark steps and answers the side question. The original two-leg junction readout executes both precomputed decisions. Completing both legs equals getting both answers right.

| Measure | Cohort C | Cohort D |
|---|---:|---:|
| Selective gate, visible passage correct | 85.3% | 82.7% |
| Whole-frame gate, visible passage correct | 97.7% | 95.3% |
| Selective gate, both answers correct | 74.06% | 71.56% |
| Whole-frame gate, both answers correct | 47.81% | 48.28% |
| Paired selective gain over whole-frame, percentage points | +26.25 [17.19, 34.69] | +23.28 [14.69, 31.56] |
| Joint margin over the 50% frame-only reference | +24.06 points | +21.56 points |

Each cohort has 128 primary layouts evaluated by the same five trained seeds, or 640 trials per setting. Seven settings were evaluated. All eight grouped criteria passed separately on each cohort. The historical candidate is `516198a`, lock `0343eb8`, and result `dbc46db`. The balanced 50% reference bounds the current frame alone. A controller told that the front always flips could invert its previous front answer and retain the previous side answer. The blank-frame and reversed-history conditions matter when interpreting how the trained model obtained its score. [Protocol](../preregistration_round3_cd.md) · [Manifest](../confirmatory_r3_cd_manifest.json) · [C/D results](../evidence/confirmatory-r3-cd/README.md)

The post hoc comparison restricts to trials where **both models had the hidden answer right beforehand**. On C, the selective gate lost it 4/323 times, versus 162/323 for whole-frame. On D the counts were 6/341 versus 171/341. These denominators differ from pooled model-specific rates. When earlier side memory was wrong, preserving it drove selective side accuracy down to 13.6% and 18.4%. Naturally arising front errors with an initially correct side were sparse (5 and 11 qualifying trials). The “both visible” control supplies **13 frames** through a turn and return. More visible frames also change context-window occupancy. [Appendix](../../paper/supplement.tex)

### What the gate learned

The primary models have a three-layer convolutional encoder and two-layer causal Transformer with a 16-token window. The selective gate compares token features and action-derived relative motion. Both comparators received matching training budgets. A fixed schedule and a heading-based training augmentation give the network strong shortcuts. History replacement has probability 0.35. Return corruption has probability 0.35 among the remaining clips, or 0.2275 overall in expectation.

On 128 development layouts, the learned gate got both answers right on 67.0% of trials and a fixed heading cone achieved 68.6%. Learned minus cone was −1.6 points [−5.8, +2.3]. Penalties varied strongly with viewing direction, timing and the next action. At the same front heading they differed little between conflicting and agreeing observations. Describe this as evidence for heading-based retrieval. The study does not demonstrate a general learned contradiction detector or statistical equivalence of the two methods. [Mechanism analysis](../../paper/mechanism.tex) · [Development tables](../../paper/dev33_tables.tex)

### What the newer door experiments add

Two doors initially occupy separate bays. They may exchange bays while the camera is dark. On return, the camera sees only one. Answers are indexed by the doors' order at first observation. In the stable-sign experiment, two replays can have identical earlier views, camera pose, geometry and visible wall status yet require different answers. Only the sign pixels change. Across 128 scenes × 32 balanced cases, heading and bay rules each reach the identity-blind joint ceiling of 62.5%. Reading the sign and matching its color gives 100%. [Stable-sign evidence](../evidence/door-identity-pilot/README.md)

The harder version paints patterns with four light positions among nine. There are 126 patterns, split into 84 training and 42 evaluation patterns. The matcher trains on 512 scenes and evaluates on 192 new scenes with two identity queries per appearance. With repainting, both signs get the same new color and a horizontal shift. Partial cover hides 32% of the sign width. Five fits share the same data and receive 600 Adam updates with batches of 64. These are development tests on unseen patterns in one renderer.

| Partly covered, repainted condition | Identity correct |
|---|---:|
| Mean color | 50.3% |
| Hand-written stripe alignment | 97.1% |
| Supervised 7,681-parameter stripe matcher | 97.6% |
| Supervised head on original frozen encoder, full frame | 52.4% |
| Same encoder family with an enlarged sign, fitted head | 62.9% |
| Enlarged sign, random encoder with fitted head | 66.5% |

The specialized matcher gets explicit sign extraction, a visibility channel, and door-identity supervision. Its paired advantage over stripe alignment was +0.42 points [−1.09, +1.98]. On full frames, the original encoder with fitted head reached 97.8% when paint stayed stable. The five frozen encoders came from the locked selective checkpoints. These readout experiments measure accessible information under the specified readouts. They do not test the original memory gate on a sequence of repainted doors. [Painted study and raw choices](../evidence/painted-route-development/README.md) · [Manuscript section](../../paper/painted_route.tex)

**The route.** A scripted controller uses answer A to choose its first turn. At the second junction it must see a red or blue cue to interpret B and choose east or west. The stripe matcher completed 98.2% of partly covered cases, color matching 62.7%. Suppressing the cue reduced the stripe matcher's completion to 49.4%. With the cue available, completion equals joint accuracy by design. There are 6,144 route cases per appearance per fit, derived from 384 identity choices crossed with 16 truth/cue combinations. Repeated trajectories do not create 6,144 independent scenes. The GIF selects the first qualifying disagreement under a documented rule. [Replay](../evidence/painted-route-development/route_replay.gif) · [Trace](../evidence/painted-route-development/replay.json)

## 5. Find things and reproduce a known result

| Task | Entry points |
|---|---|
| Raycast, actions, geometry and scene changes | [environment.py](../../afterimage/environment.py), [selective_update.py](../../afterimage/selective_update.py), [door_identity.py](../../afterimage/door_identity.py), [painted_route.py](../../afterimage/painted_route.py) |
| World-model input, loss and sequential state | [model.py](../../afterimage/model.py), especially `WorldModel.condition`, `transition`, `decode`, `sequence_losses`; [data.py](../../afterimage/data.py) for `MixedSelectiveWindows`; [training.py](../../afterimage/training.py) for fitting and checkpoints |
| Frozen architectures and historical comparators | [round3_benchmark.py](../../scripts/round3_benchmark.py), [dev32_train_baselines.py](../../scripts/dev32_train_baselines.py), [dev33_eval_baselines_and_angles.py](../../scripts/dev33_eval_baselines_and_angles.py), [dev34_gate_profiles.py](../../scripts/dev34_gate_profiles.py) |
| Door tasks and scorers | [door_identity_pilot.py](../../scripts/door_identity_pilot.py), [painted_route_study.py](../../scripts/painted_route_study.py), [painted_encoder_transfer.py](../../scripts/painted_encoder_transfer.py), [report_painted_route.py](../../scripts/report_painted_route.py) |
| Split history and locked evaluations | [freeze_final.py](../../scripts/freeze_final.py), [A/B scorer](../../scripts/reproduce_confirmatory_table.py), [C/D runner and verifier](../../scripts/confirmatory_r3_cd.py) |
| Manuscript and public artifacts | [Main TeX](../../paper/main.tex), [source bundle](../../paper/afterimage-tex.zip), [raw C/D bundle](../../paper/afterimage-cd-rows.zip), [figure scripts](../../paper/make_reader_figures.py), [editorial changelog](../../paper/EDITORIAL_CHANGELOG.md) |

**Windows setup.** Use the existing environment if available. Otherwise set up the pinned Python 3.10 CPU environment. Setup for CUDA uses `-Device cuda` and creates `.venv`. The original machine has an RTX 3050 Laptop GPU with 4 GiB; measure batch memory before committing to a large sweep. The painted baselines run on CPU.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1 -Device cpu -SkipUpstream
$py = (Resolve-Path .venv-cpu/Scripts/python.exe).Path
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& $py -m unittest discover -s tests -v
```

The owner-machine suite passed 100 tests after the painted-route implementation. For a quick check of the two door tasks, use `& $py -m unittest discover -s tests -p "test_*door_identity.py"` and `& $py -m unittest discover -s tests -p "test_painted_route.py"`. On other operating systems, use the equivalent Python interpreter, the pinned requirements and a compatible PyTorch 2.6 environment.

**Reconstruct C/D without loading models.** From the checkout in PowerShell, reuse `$py` above. The archive includes the historical scorer and raw rows under the paths it expects.

```powershell
$scratch = Join-Path ([System.IO.Path]::GetTempPath()) ("afterimage-" + [guid]::NewGuid())
Expand-Archive -LiteralPath paper/afterimage-cd-rows.zip -DestinationPath $scratch
Push-Location $scratch
try { & $py reproduce_results.py } finally { Pop-Location }
```

Expected output is `CONFIRMED: reproduced both cohort summaries and the full locked verdict.` This command compares reconstructed summaries and verdict against the archived records. It does not run inference on A/B/C/D. The tracked raw-row ZIP at the proofread revision has SHA-256 `922b183a9d613e85eaaf2564e063acc55dbcd9610f526732423ec672d2cb0db0`.

**Rebuild the door figure and score table from saved choices.** The report writes both evidence files and paper assets. Work in a scratch copy for verification.

```powershell
$check = Join-Path ([System.IO.Path]::GetTempPath()) ("afterimage-report-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path "$check/paper/figures" -Force | Out-Null
Copy-Item -LiteralPath docs/evidence/painted-route-development -Destination "$check/evidence" -Recurse
& $py -m scripts.report_painted_route --evidence "$check/evidence" --paper "$check/paper"
git diff --no-index --ignore-space-at-eol -- paper/painted_scores.tex "$check/paper/painted_scores.tex"
```

**Retrain only when the research question needs it.** The stable-sign fixed-rule pilot needs NumPy, Pillow and Matplotlib. The trained stripe matcher can be recreated without legacy weights. The encoder transfer script needs the five exact files at `runs/r3-selective-20261209/s<seed>/sequence/step-003000.pt`. It checks their hashes. All five were present and verified locally at handoff. Commands with output under `runs/` write ignored artifacts; choose a fresh subdirectory when preserving a previous run.

```powershell
& $py -m scripts.door_identity_pilot --summary runs/handoff-stable/summary.json
& $py -m scripts.painted_route_study --out runs/handoff-stripes --checkpoints runs/handoff-stripes/checkpoints
& $py -m scripts.painted_encoder_transfer --out runs/handoff-transfer
```

The last two commands have distinct outputs. For a fresh joint report, run them into the same new directory or combine their products in a scratch evidence folder. If original encoders are missing, the archived predictions still support report reconstruction and the next raw-RGB experiment can start from scratch. A new training seed cannot reproduce an old checkpoint digest.

## 6. Your next assignment

> **Status, 13 December 2026.** Milestones 1–3 ran on development data; see [the door-sequence evidence](../evidence/door-sequence-development/README.md). The paired generator, controls and oracle pass. In the matched seed-1729 pilot, the three memory-preserving models favored the earlier bay, with 10–16% hidden accuracy after swaps on divergent cases. The whole-frame model was at chance even without a swap. The spatial candidate gained +0.2 points, so five-seed scaling was not justified. A large-sign follow-up (signs about 14% of the frame, retrained to 12,000 updates) made identity readable from the encoders, 97–99% on stable signs. The gates still did not use it, and no variant beat 50% on divergent hidden answers. The research log recommends closing the prediction-only branch as a negative result. A supervised correspondence target is the one remaining privileged experiment. The plan below is kept as written.

**Can a world model that receives full images and actions learn, through future-frame prediction, which earlier door to update and which to preserve when position and color are unreliable?** Existing scripts answer adjacent questions. Simply training another classifier on `descriptor(frame)` would repeat completed work. A useful result could be an improvement, a well-localized failure, or evidence that a cheap alignment rule is sufficient. Owner priority is a stronger single paper with a defensible claim.

### First session — build a task where answering correctly requires both pieces of evidence

1. Run a known-result check. Read `observations` and `outcome` in the painted study. Notice that it renders canonical identity inputs and crosses their choices with possible wall states afterward. The new world-model sequence should actually render its earlier states, return state and future target for each episode. Keep clean target images separate from the inputs delivered to the model.
2. Implement a development-only episode generator adjacent to the existing door simulator. An episode should contain two earlier observations, a blind interval with actions, a partial return and two possible future camera queries. Each query should lead to an actual image whose wall state depends on a particular remembered door. Specify how the camera visits the requested door after a bay exchange. Audit whether the query action or destination would itself reveal which door was seen at return. Forks are fine for the prediction assay. Reuse the separate continuous route to illustrate consequences later.
3. Balance whether the visible door changed or stayed the same, which door returns, prior status combinations, bay assignment, appearance, and query order. Randomize glimpse timing in training and evaluation within the supported context window. Give the learner only full RGB, permitted actions and the sensor availability flag. Keep door IDs, stripe masks, wall labels, truth poses and visibility data on the scorer side. If a model receives privileged information, label it as a diagnostic comparator.
4. Produce two paired families **before training**. In the first, final glimpse and actions are identical while earlier hidden history flips the correct hidden prediction. In the second, earlier history, camera pose, timing and return wall status are identical, and exchanging the surviving visual identity cue changes the required memory assignment. Assert exact pixel equality where intended. Check which target pixels change. Include examples where the update is unnecessary and where two different latent explanations give the same final answer. Score the cases where the answers diverge separately.
5. Try to solve it cheaply. Test last frame only, history only, always invert the earlier visible state, update by bay, and the strongest sign-alignment controller. Add a simulator oracle using only evidence an ideal observer could have retained. If the signs are completely obscured, mark ambiguity or score calibration; do not expect exact identity under indistinguishable inputs. Check seed IDs, fixed locations, return timing, brightness, file order and action schedules for answer leakage.
6. Commit a pair of readable camera strips, sample episode IDs and raw scoring rows, a small regression test for each pairing, and a per-condition baseline table. **Exit criterion:** changing only the intended evidence predictably changes the correct output, the valid-evidence oracle recovers it on identifiable cases, and each shortcut fails on at least one designed pair. If the image-only or history-only policy can recover both targets throughout, fix the episode design before launching training.

### Second milestone — one matched pilot

Start with seed 1729. Reuse the existing model's condition/transition/decode interface and prediction loss where possible. A minimal comparison is the training-matched whole-frame baseline, the existing per-token gate, and one candidate that preserves a coarse spatial feature map long enough to associate the new view with earlier views. A small spatial convolutional map with a learned comparison against previous image features is a reasonable candidate. State which module changes and how many parameters it adds. Keep supervision identical. A separate experiment can use an auxiliary correspondence target if clearly labeled.

Train on genuine blank intervals and future views of **both** doors. Log full-frame prediction error and door-region error on held-out development scenes. A nearly static background can dominate average pixel loss. Use simulator regions for scoring; if you weight the training loss with a simulator mask, count that as privileged supervision. Keep the brightness-segmented template and supervised stripe matcher in the comparison panel with their different input assumptions visible.

Use the same seed data, sequence distribution, optimizer steps, total processed transitions, and probe budget across learned variants. Record measured throughput, peak memory, effective batch size, wall time, checkpoint path and hash. First overfit a tiny balanced subset to catch a broken target or action index. Then run a bounded pilot on fresh development layouts. Do not interpret tiny-subset performance as generalization. Keep the previous 3,000-update junction budget and 600-update sign-classification budget explicitly distinct.

### Third milestone — diagnose the pilot before scaling

| Observation | Next diagnostic |
|---|---|
| Good pixel loss, poor memory assignment | Compare masked sign/door-region error and held-out wall readouts. Inspect a pair with identical background and opposite targets. |
| Good visible correction, hidden answer disappears | Measure losses among previously correct hidden answers. Compare with whole-frame reset and with an unchanged-visible control. |
| High scores when the sign is removed | Check for shortcuts in actions, time, labels and geometry. Render exact twins; compare predictions row by row. |
| A supervised crop works and full RGB fails | Test crop-only and location-jitter controls separately. Compare spatial features with pooled encoder outputs at the same resolution and readout budget. |
| Improvement vanishes against stripe alignment | Report that result. Ask what happens under a physically meaningful change in viewpoint or appearance. Preserve the original comparison and do not select a degradation solely because it defeats one baseline. |
| A cue or patch seems causal | Swap or mask only that region in matched episodes; test the predicted change in the selected memory. Attention plots alone establish association. |

The first question for the one-seed pilot is whether the new path uses both informative history and informative return pixels. Before scaling, choose a practically meaningful gain over the strongest **comparable-input** baseline, a floor on visible correction, a bound on hidden losses and a compute budget. Choose these on development data and write them down. A five-seed run is worthwhile if it can distinguish two mechanisms or resolve a practically important difference. A good negative result can close this branch.

### Fourth milestone — evaluate and write

- Use fresh train, tuning and final layout families and record generator versions, exceptional cases, disjoint seed ranges, layout fingerprints and held-out appearance families. Historic reserved ranges are A `2000000..2000399`, B `3000000..3000399`, C `4000000..4000399` and D `5000000..5000399`. Earlier stable-sign scenes begin at `4010000`, stripe training at `4020000` and stripe evaluation at `4030000`. Consult manifests and code before allocating new ranges. New random seeds in a fixed room do not establish new geometry.
- Keep per-episode IDs shared across model comparisons. Record both predictions, initial and final correctness, selected memory if measurable, ambiguity, visibility condition, actions, state changes and route outcomes. Report joint, visible, hidden, true visible corrections, loss of initially correct hidden answers, calibration where relevant, and results by condition and seed. Bootstrap **paired scenes** with all associated rows together. Describe whether the interval is conditional on fixed trained seeds. Report subgroup denominators.
- Lock candidate code, weights, splits, endpoint definitions, baselines and analysis before first examining fresh confirmatory outcomes. Never overwrite a historical manifest or reinterpret earlier A/B failure as a pass. Archived A/B and C/D rows may be rescored for verification; tuning belongs on development scenes.
- Add supported results to this paper. Regenerate numerical tables from saved outputs, write a plain-language interpretation and one meaningful failure case, and pair a scored simulator replay with the aggregate outcome. Explain when route completion is mathematically coupled to a classifier. Update the evidence README, paper source, reproducible figure/report code, compiled PDF and source archive together. Build the archive from a clean directory and check the rendered pages and cross-references.
- At each milestone, append to the [research log](RESEARCH_LOG.md) the question, commit, exact command, data ranges, training budget, runtime, units of analysis, hashes, numerical result and next decision. Place compact raw choices and summaries under `docs/evidence/`. Keep large scratch data in `runs/`. Record which weights another machine needs and how to verify them. Discuss external submission and a new Zenodo version with the owner when the manuscript is ready.

## 7. What to send the owner first

Send a short report once the new counterfactual sequences and shortcut controls run. Show one pair of actual frames, the two correct answers, what single input changed, how many independent scenes were tested, and what the best cheap rule achieved. Link the files and the command. If the task leaks the answer, say where and fix it. If it works, continue into the bounded seed-1729 pilot. Reserve claims about the learned world model for results from that model. The owner should be able to understand the first paragraph before seeing any architecture names.
