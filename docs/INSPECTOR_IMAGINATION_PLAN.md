# Plan: checker-faithful imagination for inspection-aware placement (Paper 2)

Owner: Abhinav Krishna. Status: proposed, 17 December 2026. Scope: Paper 2 only.

## 0. Read this first (rules for the agent)

1. This file is the authority for this project. Where other files (`CLAUDE.md`, `GEMINI.md`, `ANTIGRAVITY_*`, older `docs/*_PLAN.md`) conflict with it, follow this file. Do not edit `paper/` (Paper 1) or `paper_ve/`. Do not edit or overwrite anything under `docs/evidence/` except the new folder this plan creates.
2. Stop at every **STOP**. Send the owner the report described in Section 12 and wait for an explicit go-ahead. Do not start the next phase on your own.
3. The test checkers do not exist yet. They are created only after the freeze in Phase 4 has been pushed. Never evaluate anything on them during development.
4. The five inspectors previously called "held-out" (`indep_mobilenet_front`, `indep_shufflenet_front`, `mono_profile_mobilenet`, `lowdr_shadow_mobilenet`, `rgb_profile_shufflenet`) were used while developing earlier methods. From now on they are **development checkers**. Label them that way in new code. Do not alter old code paths or old results.
5. After the freeze, do not change the method, baselines, analysis or thresholds. If something must change, record why; the change then requires a new test cohort.
6. Every comparison uses the same optimizer, the same number of objective evaluations, the same probe budget, the same cost constants and the same recovery rule. If one method gets a capability, every applicable baseline gets it too.
7. Naming and claims: do not use "SE(3)-equivariant", "zero-shot", "ray-free", "TTT", "world model" for things that are not one, or new acronyms. State exactly what each method receives as input. Every number in any report or manuscript is produced by a script from saved JSON.
8. Log every run in `RESEARCH_LOG.md`: question, commit, exact command, seeds and scene ranges, budget, wall time, peak GPU memory, output paths, file hashes, result, next decision.
9. Hardware: one RTX 3050 Laptop GPU with 4 GiB. Measure peak memory on a small batch before any long run. Use mixed precision. Prefer smaller models.
10. Keep scope. Do not build the lifelong swap monitor, the 50/50 handoff, the SDK, website demos or extra figures until Phase 5 is complete.

## 1. The question

A robot finishes a task. Later, a frozen black-box classifier (the "checker") looks at the work through a fixed inspection camera and reports SEATED, JAMMED or UNREADABLE. A fault can appear after the robot leaves (vibration, handling, a power cycle), so the robot must leave the work in a state where a jam *would* be visible to this checker. Before leaving, the robot can rotate the part, move nearby objects, or install a clamp.

Which arrangement lets this particular checker tell a good part from a jammed one, at the lowest expected cost?

**Current method (kept as a baseline):** predict the checker's report probabilities from 12 hand-designed visibility features (pad visibility, latch visibility, angle, shadow, red background and their products). It can only represent failure modes we anticipated.

**New method:** imagine the inspection image.
1. An action-conditioned image model predicts what the inspection camera will see after a candidate rearrangement, once with a good part and once with a jammed part.
2. Run the real checker, as a black box, on both imagined images.
3. Search over rearrangements in imagination for the lowest expected cost; clamp if nothing beats the clamp.
4. Correct the gap between imagination and reality with a few real probes per checker.

**Research contribution:** train the image model so that checkers give the same verdict on imagined images as on real ones ("checker-faithful" training), and test whether faithfulness learned against the training checkers transfers to checkers never seen during training.

**Main claim to test:** on checkers whose blind spots fall outside the 12 hand-designed features, planning with a checker-faithful image model beats the strongest geometric baseline given the same optimizer and probes, and comes close to planning with the true renderer.

**What would falsify it (decided now):**
- The true renderer ("perfect imagination") does not beat the geometric baseline on out-of-basis checkers. Then imagination is not worth it on this bench (Gate 1).
- Checker-faithful training does not beat pixel-only and generic-perceptual training on unseen checkers (Gate 2).
- The locked test fails its criteria (Section 8). Then we write it up as a negative or partial result.

**Key assumption to state in the paper:** the robot can see the inspection camera's current view before it leaves. If it cannot, it needs its own camera and a view transform; that is out of scope here.

## 2. Repository layout

- New code: `inspect_imagine/` (package at the repo root). Import from `mujoco_afterimage/`; do not modify existing files except the hash fix in Phase 0.
- Runs: `runs/inspect-imagine/` (git-ignored).
- Evidence: `docs/evidence/inspect-imagine/` (new).
- Manuscript: `paper_inspect/` (new).
- Tests: `tests/test_inspect_imagine_*.py`.
- Add `.gitattributes` entries so `inspect_imagine/**` and `docs/evidence/inspect-imagine/**` use LF line endings. Lock manifests hash files after converting CRLF to LF and say so.

**Seed ranges.** Check `sample_meta_scene` and every existing manifest for collisions, then write the final ranges into `inspect_imagine/splits.py` with an allocator that refuses reserved ranges.

- Already used, never reuse: 10000-19999 (inspector training), 12000-13399 (train_meta), 42000-42031 (probe pool), 60000-60099 (causal audit), 80000-80099, 92000-92079, 95000-95079, 97000-97079, 99000-99739, 185000-185099.
- Proposed new:
  - development evaluation 300000-300199
  - tuning 310000-310199
  - image-model training 320000-339999
  - sealed test 390000-390099
  - development checker training 400000-419999
  - test checker training 440000-459999

## 3. Phase 0: housekeeping and the v2 bench (1-2 days)

### 3.1 Fixes
- In `mujoco_afterimage/inspector_zoo.py`, replace `abs(hash(spec.name)) % 100000` with a stable hash, for example `int.from_bytes(hashlib.sha256(spec.name.encode()).digest()[:4], "big") % 100000`. Keep existing checkpoints. Log that retraining old inspectors will not reproduce their exact training data.
- Write `inspect_imagine/lock.py` to hash files with CRLF normalized to LF.

### 3.2 Bench v2 (`inspect_imagine/env_v2.py`)
Copy and extend `env_meta_mj.py`; never edit it in place. Add two phenomena that the 12 features cannot represent. Both are part of the scene distribution for **all** training from now on; checkers will differ in whether they are sensitive to them.

- **Glare:** a clear, high-specular cover over the status pad (raise `specular` and `shininess`; add a second light if needed). At some combinations of part yaw, light and camera, the highlight washes out the pad colour.
- **Look-alike distractors:** towers that can carry a green band (mimics the seated pad and pushes toward missed jams), and a striped cable bundle that can lie beside the connector.

Keep every existing element (pad, latch, shadow tower, red band) unchanged. For the existing feature-based baselines, treat green-banded towers as non-red and ignore cables; state this in the paper.

### 3.3 Validation (must pass before Phase 1)
- **Glare depends on the arrangement:** on at least 30% of development scenes, some yaw between 0 and 90 degrees produces visible washout and some other yaw does not. Measure with a pixel statistic on the pad region and save example crops.
- **Checkers can be sensitive to it:** at matched pad visibility (all 9 rays hit the pad), toggling glare or the green band changes at least one development checker's accuracy by 20 points or more on 40 scenes (same protocol as the existing causal audit).
- **Crop pipeline unchanged:** 224×224 render, 104-pixel crop around the connector projection, resized to 160×160.

### 3.4 Development checker cohort
- Development checkers: the five former "held-out" inspectors, plus four new ones trained on v2 renders with existing architectures (ResNet-18, MobileNetV3-Small, ShuffleNetV2):
  - two **natural**: broad training distribution that includes glare and distractors;
  - two **out-of-basis**: trained only on matte, distractor-free scenes, so glare and green bands are unfamiliar.
- Training checkers (for priors and for checker-faithful training): the existing seven.

**STOP 0.** Report:
- the code fixes (diff);
- a 4×4 grid of v2 crops showing glare on and off, and the distractors;
- the validation numbers;
- the accuracy of each development checker;
- measured render time per frame and per CEM run.

## 4. Phase 1: the ceiling experiment, no learning (1-2 days)

Goal: find out whether imagination can pay off at all. In simulation the renderer is a perfect imagination model, so this costs no training.

### 4.1 Shared optimizer (used by every method in this project)
- **Decision variables:** part yaw change (−π to π) and each tower's displacement in the camera-relative frame (±0.20 m per axis). Clamping is evaluated separately as a fixed option.
- **CEM:** population 64, 8 elites, 4 iterations. Initial mean = nominal layout; initial standard deviation 1.2 rad for yaw and 0.08 m for positions.
- **Feasibility:** project every sample with `project_feasible_meta` before scoring. Add motion cost as in `opportunity_audit.motion_cost`.
- **Score:** expected cost under the common recovery rule (ship on SEATED; rework on JAMMED or UNREADABLE), with the constants in `opportunity_audit.py`. If the best expected cost exceeds C_lock, clamp.
- **Budget check:** record objective evaluations per scene for every method. They must be equal.

### 4.2 Methods (all use CEM; K = 8 probes where probes apply)
1. **Always-Clamp.**
2. **Universal:** existing surrogate features with the 7-inspector prior, no probes.
3. **Rich-Physics-CEM:** exact ray factors and the 12 features, MAP head adapted on K probes. This is the strongest geometric baseline.
4. **Surrogate-CEM:** the existing learned factor surrogate with the same head.
5. **Calibrated-Rays-CEM.**
6. **Perfect imagination:** for each candidate, render seated and jammed with the v2 renderer (R = 2 noisy renders each), query the checker, estimate report probabilities from the counts, compute expected cost. No probes. It has privileged access to the renderer and is reported only as a ceiling.

### 4.3 Evaluation
- 80 development scenes (300000-300079) × every development checker.
- Render each method's final choice fresh, seated and jammed, with new noise, and score it from the real checker's reports. Never reuse a render that was used for selection.
- Report per checker, grouped into in-basis (existing failure types) and out-of-basis (glare- or look-alike-sensitive). Use a paired bootstrap over scenes within each checker, plus the mean across checkers.

**GATE 1 (decided now):**
- Perfect imagination beats Rich-Physics-CEM by at least $0.15 per scene on **each** out-of-basis development checker.
- It is not worse than Rich-Physics-CEM by more than $0.05 on the in-basis mean.

If Gate 1 fails, stop the imagination line and report. The paper then becomes the honest geometric result.

**STOP 1.** Report:
- the per-checker table;
- run times;
- the Gate 1 outcome;
- three example scenes where the methods choose differently, with crops of each chosen arrangement and the checker's verdict.

## 5. Phase 2: learned image model with pixel loss (3-5 days)

### 5.1 Data (v2 bench, scenes 320000-339999)
Each example contains:
- the current inspection crop, rendered with the part's true status s0;
- an action: yaw change as cos/sin, each tower's displacement in camera-relative coordinates, and a mask for absent towers;
- a target status token s1 (seated or jammed);
- the target crop rendered after the action with status s1.

Sampling rules:
- s1 is independent of s0 in half the examples, so the model learns to imagine either status from any current image.
- Half the actions are sampled like CEM proposals around nominal; half are uniform over the action box.
- Start with 40,000 examples. Measure render throughput and disk use first.
- Store crops at the native 104×104 and apply the checkers' resize to 160×160 at query time.

**Inputs:** the model sees only the current image, the action and the status token. Light position, camera pose and tower sizes are **not** inputs. If this proves too hard, a variant that also receives camera-relative tower coordinates is allowed, but it must be labelled as such, and every comparison must state what each method receives.

### 5.2 Model and validation
- **Model:** a conditional U-Net predicting the 104×104 target crop, conditioned on action and status through FiLM layers. Target 5-15M parameters. Measure memory at batch 32 with mixed precision before training.
- **Loss:** L1 + L2 on pixels.
- **Validation metrics:**
  - pixel error;
  - **checker agreement**: the fraction of held-out pairs where a checker's report on the imagined crop equals its report on the real crop. Compute it separately for seated and jammed targets, and separately for training checkers and development checkers.

### 5.3 Plug into the planner
- **Imagination planner:** for each CEM candidate, imagine the seated and jammed crops, add render-matched noise R = 2 times, query the checker, estimate report probabilities, compute expected cost.
- **Correction from K = 8 real probes:**
  - For each truth state s, learn a 3×3 matrix T_s that maps the imagined report to the real report.
  - Prior: Dirichlet with 4 on the diagonal and 0.5 off it, updated with probe counts.
  - Planning uses `P_real(r | s, q) = Σ_r' P_imag(r' | s, q) · T_s[r', r]`.
  - Probes come from the existing 32-probe menu, re-rendered in v2. Choose them by a rule fixed on tuning scenes, then frozen.

**Expected outcome (from Paper 1):** pixel loss reproduces backgrounds and blurs the pad and latch, so checker agreement on jammed targets will be poor. That motivates Phase 3. Record it carefully, with example crops.

## 6. Phase 3: checker-faithful training (3-5 days)

### 6.1 Loss
```
loss = pixel_loss + α · Σ_{c in sampled training checkers} KL( c(x_real) || c(x_hat) )
```
Sum over both target statuses.

- c(·) applies that checker's sensor transform (grayscale, low dynamic range or low resolution) before its network. These transforms are differentiable almost everywhere.
- Sample 2 of the 7 training checkers per batch to fit in memory.
- Checker weights stay frozen. Gradients pass through the training checkers into the image model only during training. At planning time every checker, including test checkers, is queried as a black box.
- Choose α from {0.1, 0.3, 1, 3} on tuning scenes using development-checker agreement, then freeze it.

### 6.2 Controls (same data, same budget)
- **Pixel-only:** the Phase 2 model.
- **Generic perceptual loss:** replace the checker KL with feature matching on a frozen ImageNet ResNet-18 that is not one of the checkers, at matched weight. This tests whether faithfulness to inspection checkers matters, or whether any perceptual loss does.
- **Region-weighted pixel loss:** use the simulator's pad and latch masks. This is privileged and reported only as a comparator.

### 6.3 Measurements on development data
- Checker agreement on training checkers and on development checkers (the transfer question), split into in-basis and out-of-basis.
- Planning cost with the Phase 1 protocol, adding three methods, each with the K = 8 correction:
  - Imagination-pixel
  - Imagination-perceptual
  - Imagination-faithful

**GATE 2 (decided now):**
- On out-of-basis development checkers, Imagination-faithful closes at least half of the cost gap between Imagination-pixel and perfect imagination.
- It beats Imagination-perceptual on development-checker agreement.

If Gate 2 fails, stop and report before any freeze.

**STOP 2.** Report:
- the agreement tables;
- the planning table;
- the Gate 2 outcome;
- a grid of real vs imagined crops (seated and jammed) for each image model on the same scenes;
- compute used.

## 7. Phase 4: freeze (owner involved)

1. The agent proposes a test-cohort template:
   - architectures not used so far (candidates: EfficientNet-B0, ResNet-34, RegNetY-400MF, ConvNeXt-Tiny if it fits in memory);
   - 3 training seeds per spec;
   - half natural, half with out-of-basis blind spots;
   - v2 scenes, checker training ranges 440000-459999.
2. **The owner writes the final cohort spec.** The agent does not choose which blind spots the test checkers get.
3. The agent writes `docs/evidence/inspect-imagine/manifest_lock.json` containing:
   - LF-normalized hashes of all code that runs at test time;
   - checkpoint hashes for the image models and the surrogate;
   - the cohort spec and the hash of its training script;
   - scene ranges;
   - the method list and budgets;
   - the probe-selection rule;
   - the value of α;
   - the hash of the analysis script;
   - the endpoints and success criteria from Section 8.
4. Commit the manifest **alone**, push it, and record the remote commit URL. Only then train the test cohort.

**STOP 3.** Wait for the owner to confirm the push.

## 8. Phase 5: the locked test (2-3 days)

- Train the test cohort exactly as specified. Record training accuracy and checkpoint hashes. Do not look at how these checkers behave on bench scenes before the evaluation.
- Evaluate once on 100 sealed scenes (390000-390099) × every test checker, with all methods from Phases 1-3, K = 8 and the CEM settings in 4.1.
- **Primary endpoint:** the mean, over out-of-basis test checkers, of `cost(Rich-Physics-CEM) − cost(Imagination-faithful)`.

**Success criteria** (proposed; the owner confirms before the freeze):
1. The primary difference is at least $0.10 per scene. Its hierarchical 95% interval (resample checker specs, then seeds, then scenes) lies above zero. The difference is positive on at least 5 of 6 out-of-basis checker instances.
2. On in-basis test checkers, Imagination-faithful is not worse than Rich-Physics-CEM by more than $0.05 per scene (upper interval bound).

**Report regardless of outcome:**
- the per-checker table;
- natural vs out-of-basis means;
- Always-Clamp;
- price sensitivity: C_defect ∈ {3, 18, 60} and C_lock ∈ {1.2, 2.6, 4.0};
- probe budgets K ∈ {0, 4, 8, 16};
- the gap to perfect imagination.

Publish rows, summaries and the verdict in `docs/evidence/inspect-imagine/`, with a verifier script that reproduces every number from the saved rows without PyTorch.

**STOP 4.** Report the verdict and the full table before writing anything.

## 9. Phase 6: real tabletop proof of concept (optional, 1-2 weeks, after Phase 5)

- **Hardware:** a fixed webcam, a desk lamp, AprilTags for poses, a printed connector with a coloured flag or LED and a hinged latch, three movable blocks and one shiny cover.
- **Checkers:** two frozen models fine-tuned on a few hundred labelled real photos (one CNN, one small ViT), or one fine-tuned model plus a vision-language model prompted for "seated or jammed".
- **Imagination:**
  - Start with object-level compositing: segment each block, and the part in each status, once; paste them at the planned poses with approximate relighting.
  - If that is too crude, use object-centric Gaussian-splat captures of each object in each status.
- **Protocol:** 50 trials per method per checker (nominal; geometric baseline using tag geometry; imagination). Measure missed jams and false reworks with the real checker on real photos.

## 10. Phase 7: the manuscript (8-10 pages)

- **Working title:** "Leaving work a checker can verify: planning with checker-faithful imagination".
- **Sections:**
  1. The problem.
  2. Why geometry is not enough (Phase 1).
  3. The image model and checker-faithful training.
  4. Planning and the probe correction.
  5. The locked test.
  6. The real demo, if done.
  7. Limits.
- **Required figures:**
  1. The same bench, three checkers, three chosen arrangements, with real and imagined crops.
  2. The ladder table: geometry, surrogate, pixel, perceptual, faithful, perfect imagination.
  3. Checker agreement on training vs unseen checkers.
  4. One failure case.
- **Writing:** plain and specific, in the voice of `docs/evidence/mujoco-diff-afterimage/MATCHED_SEARCH.md`. State the inputs each method receives. No exclamation marks, no "honest" self-labels, no claim beyond the locked test.
- **Related work to position against:**
  - active perception and view planning
  - Fisher information fields
  - belief-space planning
  - design for inspection
  - decision-aware and value-equivalent model learning
  - perceptual losses
  - test-time adaptation (and why this is not that)
  - Dawid-Skene confusion matrices

## 11. Time and compute (estimates; measure and correct them in each STOP report)

| Phase | Time |
|---|---|
| 0: housekeeping and v2 bench | 1-2 days |
| 1: ceiling experiment | 1-2 days (about 1,000 renders per scene per method-checker pair; plan overnight runs) |
| 2: pixel-loss image model | 3-5 days |
| 3: checker-faithful training | 3-5 days |
| 4: freeze | owner time |
| 5: locked test | 2-3 days |
| 6: real demo (optional) | 1-2 weeks |

Total to a locked simulation result: about three weeks of part-time work.

## 12. Report format at every STOP

1. One paragraph a non-specialist can follow: what was tested and what happened.
2. The tables listed for that STOP, generated from JSON.
3. What changed since the last STOP, and why.
4. Anything that went wrong or looked suspicious (leaks, seed collisions, unexpectedly perfect scores).
5. Exact commands, commit, paths and hashes.
6. The proposed next step and what it costs.
