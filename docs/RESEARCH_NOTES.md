# Research notes

This was the project README until December 2026. It records the memory studies, the inspection planner and the original PyTorch baseline, with their numbers and commands, and is kept unchanged apart from link paths. For the current tool and setup, start with the [README](../README.md).

Run the commands below from the root of a full clone. They were written for Windows with an NVIDIA GPU.

## Afterimage: World Models That Preserve Evidence Across Resets

**[Local 3D sandbox and goal search](../sandbox/README.md)** · Import a world and describe an outcome such as “hit the bumper without touching obstacle 1”. Search up to 1,024 simulated launches, compare paths and save a playable solution. The sandbox runs independently of the research models.

**[Read the flagship paper (`paper_ve/main.pdf`)](../paper_ve/main.pdf)** · [Interactive "Swap Who's Watching" MuJoCo Demo](../website/afterimage_meta.html) · [Continuous MuJoCo MPC Showcase](../website/afterimage_mujoco.html) · [Raw-Pixel 3D Showcase](../website/afterimage_showcase.html) · [Drop-In Python SDK v2.0](../afterimage_sdk/__init__.py) · [Inspector-Swap Quickstart](../examples/quickstart_inspector_swap.py)

**Afterimage** is a drop-in planning and self-calibration mechanism built around one principle: learn what a frozen visual inspector will still be able to distinguish after a memory-wiping reset, completely separately from what mistakes or actions cost.

### Flagship Breakthrough 1: Change Who Will Inspect the Work (`Meta-Afterimage`, `FactorTTT` & Lifelong Swaps)

- **Why Geometry Alone Fails ([opportunity_and_causal_audit.json](evidence/meta-afterimage-dev/opportunity_and_causal_audit.json)):** An honest matched-search audit ([MATCHED_SEARCH.md](evidence/mujoco-diff-afterimage/MATCHED_SEARCH.md)) showed that on a single front-facing cue, a privileged ray-count lookup table (`$0.432`) ties a single-inspector neural field (`$0.489`). On a richer multi-cue MuJoCo bench spanning **12 real ImageNet-1K pretrained inspectors across 3 architectures (`ResNet-18`, `MobileNetV3-Small`, `ShuffleNetV2-1.0`; 7 train, 5 whole held-out test)**, independently trained networks suffer massive spontaneous failures at matched **`100%` ray visibility (`vis_pad = 1.00`)**: held-out `MobileNetV3-Small` drops **`-50.0 pp`** (`100%` false rework) from a behind-target red band and **`-30.0 pp`** (`57.5%` missed jams) under MuJoCo `castshadow=True` vs. `False`, while `ShuffleNetV2` trained on identical data stays `100%` immune.
- **Two Disjoint Locked Replications (`97k` & `99k`, 160 Fresh Opposite-Hemisphere Scenes × 5 Whole Unseen Inspectors, verified PyTorch-free by [`scripts/check_meta_afterimage.py`](../scripts/check_meta_afterimage.py)):**
  - **`Afterimage-FactorTTT + Continuous Gradient MPC` (`K = 16` D-Optimal active probes, `$0.40`/probe, ZERO deploy rays, `31.5 ms/scene`):** Reaches **`$1.948` (`2.08%` def)** on locked `97k` and replicates at **`$1.856` (`2.06%` def)** on locked `99k` — strictly beating privileged `Calibrated-Rich-Physics` (`$2.144` / `$2.067`, paired 95% CIs `[+$0.027, +$0.374]` and `[+$0.080, +$0.341]`), `FactorTTT-Bank` (`$2.222`), `Universal-Best` (`$2.588`), `NN-Select` (`$2.820`), and `Calibrated-Rays` (`$2.934`), matching the 32-candidate bank oracle (`$1.911` / `$1.811`) with lower defects, and paying back its `$6.40` probe cost in **10 assemblies**.
  - **Uncertain `50/50` Multi-Recipient Handoffs & LOIO-CV Laplace Pessimism (`beta = 0.35`, zero test peeking):** Differentiating through the exact `50/50` mixture risk autonomously discovers a `51.0°` compromise on `ShuffleNet` Front+Profile (`$2.003`, `0%` clamp, beating `FrontOnly $2.257`, `ProfOnly $2.352`, `Always-Clamp $2.600`, and `Fix60 $3.163`). Selecting closed-form Laplace epistemic pessimism via Leave-One-Inspector-Out CV across the 7 training inspectors (`beta = 0.35`) cleanly separates solvable Pair A (`$1.927`, `52.7°`, `9.2%` clamp) from hard dual-blind-spot Pair B (`$2.588`, **`0.00%` defects**, `95.8%` automatic clamp, beating `beta = 0` `$2.799` and `Always-Clamp $2.600`).
  - **90-Episode Lifelong Unannounced Inspector Swaps (Zero Operational Labels, Full Probe Cost Charged):** Upgrading `afterimage_sdk.LifelongSwapMonitor` to an exact 4-state multinomial Bayesian changepoint filter over unlabeled `[SEATED, JAMMED, UNREADABLE]` reports catches silent mid-shift swaps (`ShuffleNet Front → MobileNet LDR Shadow → ShuffleNet Profile`), cutting defects `45%` (`5.37% → 2.96%`) and reducing net total cost to **`$2.418`** vs. `$2.512` `static` and `$2.600` `universal` (`$2.038` known-swap oracle).
  - **One Bench, Three Different Physical Layouts ([`website/afterimage_meta.html`](../website/afterimage_meta.html)):** On held-out opposite-hemisphere scene `#97009`, swapping ONLY the unseen inspector makes the robot rotate to `28°` leaving the shadow tower untouched for `ShuffleNetV2` (`98.6%`), slide the off-ray shadow tower `11.8 cm` to pull its shadow off for `MobileNetV3 LDR` (`92.9%`), or rotate sideways to `87°` for `ShuffleNetV2 Profile` (`99.1%`).

### Flagship Breakthrough 2: Continuous `Diff-Afterimage` (MuJoCo 3.17 + Pretrained ImageNet-1K ResNet-18)

- **Mechanism ([`mujoco_afterimage/`](../mujoco_afterimage/)):** Wraps a frozen ImageNet-1K pretrained `ResNet-18` inspecting raw `224×224` MuJoCo 3.17 OpenGL frames. Learns an `SE(3)`-equivariant, permutation-invariant Set-Attention + LogSumExp neural identifiability field strictly from frozen `ResNet-18` rollouts on front-hemisphere views (`[0°, 180°)`, `M ∈ {1, 2}` obstacles) with **zero raytracing, zero occlusion masks, and zero task costs** in training. At runtime, multi-start Adam gradient MPC differentiates directly through the learned field (`12.7 ms/scene`) to rotate fragile modules toward the camera and slide only blocking obstacles out of the 3D sightline.
- **Locked Held-Out Proof ([`docs/evidence/mujoco-diff-afterimage/`](evidence/mujoco-diff-afterimage/heldout_results.json), verified PyTorch-free by [`scripts/check_mujoco_afterimage.py`](../scripts/check_mujoco_afterimage.py)):**
  - **Unseen Opposite Hemisphere (`[180°, 360°)`) + Unseen Elevations + Unseen `M = 3` Clutter (`n = 100`, 3 seeds):** **`$0.448` (`0.00%` defects)** vs. **`$2.826`** without `SE(3)` equivariance (`WorldFrame-Field`), **`$2.083`** for an `SE(3)` cost-conditioned actor (`Direct-Policy`), **`$3.170`** for nominal placement, and **`$0.641`** for a privileged discrete MuJoCo raycasting oracle (`RayOracle-MPC`). Unseen `M = 3` clutter: **`$0.469`** vs. `$2.978` `WorldFrame`.
  - **Emergent Continuous Selectivity:** Slides blocking towers **`3.72 cm`** (scaling zero-shot from `2.44 cm` at `$3` low stakes to `4.40 cm` at `$60` high stakes) while leaving non-blocking clutter at **`0.25 cm`** (`14.9×` selectivity ratio), switching **`100.0%`** zero-shot to mechanical clamping under camera blackout.
  - **Zero-Label `ActiveCal` Lens-Smudge Recovery:** Catches a mid-shift MuJoCo lens grease smear in **`3.0` unlabeled episodes** (`0.0%` clean false locks), cutting post-smudge defects **`9.3×` (`5.19% → 0.56%`)**.
- **Raw-Pixel 3D Showcase (`Afterimage-3D`) & Controlled Ablations:** `100.0%` paired `360°` build-order reversal from raw pixels alone (`144/144` test pairs), matched-physics causal reversal, `2×2` coupled-shroud double dissociation (`100.0%` unseen coupled), zero-label `ActiveCal` detection of silently overconfident unfamiliar hardware, and `16/16` preregistered criteria on locked 3D mazes.

---

### Full Integrated Archive & Historical Paper

**New Antigravity session?** Read the [continuation prompt](archive/ANTIGRAVITY_START_HERE.md) and [evidence map](AFTERIMAGE_EVIDENCE_MAP.md) before starting a job. They cover the full historical integrated manuscript ([`paper/main.pdf`](../paper/main.pdf)), earlier completed studies, and research archive.

**[Read the historical integrated manuscript](../paper/main.pdf)** · [Editable source](../paper/main.tex) · [Standalone TeX archive](../paper/afterimage-tex.zip) · [Build and reading guide](../paper/README.md)

The latest [physical-record pilot](evidence/physical-record/README.md) asks if one physical move can carry a clue across a memory reset and expose an old camera image. The [preservation record](PRESERVATION_2026_12_16.md) covers the verified local snapshot of earlier work.

The paper follows the project from the first wall forecasts through memory swaps, two locked maze studies, moving doors, parity, choosing a camera and testing what the agent learned about the wiring. Pages 31–33 show how to check that wiring when one physical measurement can be wrong. Pages 34–38 ask whether the agent can recognize an unreliable display, choose evidence and notice a repair. Page 39 tests model width and derives the one-check limit. Pages 40–44 test how training scale changes visual prediction and why an inspection policy fails at 32 bays. Pages 45–48 test up to 16 plausible targets, a fallible reference and the value of deciding when to investigate. Pages 49–51 show an agent using learned visual predictions to decide when its checks are redundant. Pages 52–55 show when pushing a door can expose a lamp failure and why a planner tries a door it has already ruled out. Pages 56–60 remove the supplied fault list and ask whether the cart learns when to try a different experiment. Page 2 links to the questions, page 67 maps the evidence and pages 68–72 give individual runs and training details. The first locked study was inconclusive overall. The second passed on its own terms. The later door and inspection experiments are development results.

For future edits, keep one manuscript rooted at `paper/main.tex`. Run `python paper/build.py` from the project root. Read [STATUS.md](archive/STATUS.md) for current work and the [latest evidence index](evidence/unnamed-states/README.md) for reproduction.

## Earlier project notes

The material below records the state of the project at earlier milestones.

**Read the [paper](../paper/main.pdf).** A world model can get better at predicting what it just saw while losing track of what it saw earlier. Across two locked maze cohorts, the selective model answered both passage questions correctly on 74.1% and 71.6% of trials, compared with 47.8% and 48.3% for a training-matched whole-frame model. The paper also includes a development test in which two doors face the same direction and can exchange bays. A heading rule scores 62.5% on both answers, and a rule that matches the painted signs to earlier views scores 100%. [Same-heading test and reproduction command](evidence/door-identity-pilot/README.md)

**Continue the research** with the [current handoff and setup](archive/CLAUDE.md). The [latch pilot](evidence/latch-development/README.md) tests whether a later clue changes a decision about an earlier fault. The [independent review](../artifacts/latch-v1/INDEPENDENT_REVIEW.md) describes which facts supervised readers recovered from the frozen model. The [next research assignment](archive/CLAUDE_AFTERIMAGE_RESEARCH_PROMPT.md) covers the three-door experiment and the unified paper.

When the signs are repainted and partly covered, a trained matcher reads door identity correctly on 97.6% of queries and a hand-written stripe alignment rule on 97.1%. A fitted readout of the original frozen world-model encoder reaches 52.4% on full images. The revised paper includes this comparison and an executed two-junction replay. [Evidence and reproduction commands](evidence/painted-route-development/README.md)

**Locked Confirmatory Study (Reserved Cohorts A & B, 9 December 2026).** Across **40 trained models** spanning eight 5-seed families (`gru-baseline`, `blind-gru`, `transformer-blind`, `transformer-tagged`, `transformer-tagged-redark`, `transformer-4L-blind`, `transformer-w32-blind`, and `transformer-l0gate`), we executed our pre-outcome locked confirmatory protocol ([`docs/confirmatory_v2_manifest.json`](confirmatory_v2_manifest.json), commit `5b57b6d`, SHA-256 `d8c259ba...`) **once** on untouched reserved Cohorts A (`2000000..2000399`) and B (`3000000..3000399`) and verified exact bit-for-bit reproduction from raw JSONL rows with zero PyTorch ([Confirmatory Final Report & Figure](evidence/confirmatory-final/README.md) · [Locked Cohort A Executed Replay](../website/replay.html) · [KV Attention X-Ray & Figure Gallery](../website/afterimage.html) · [Paper Draft](paper_draft.md)):
- **Overall preregistered two-cohort status: `UNREPLICATED_OR_INCONCLUSIVE` (`6/14` criteria passed in both cohorts).**
- **Co-Primary Endpoint 1 — Pure Own-History Natural Error Recurrence (`400` worlds × 5 seeds = `2,000` trials / cohort, zero swaps): `CONFIRMED` (`4/4` criteria, `5/5` seeds in BOTH A & B).** Naturally corrected blind errors returned within dark steps `h = 1..8` in **`19.60%` (A) / `23.80%` (B)** of all worlds (`86.0%` / `87.5%` conditional, `5/5`) for `transformer-blind` and **`16.40%` (A) / `20.05%` (B)** (`69.3%` / `69.3%`, `5/5`) for training-matched `transformer-tagged-redark`. The native first-layer gate (`transformer-l0gate`) cut this to **`4.15%` (A) / `3.45%` (B)** unconditional (`17.6%` / `12.3%` conditional, `5/5` hi < 10%) — a paired reduction of **`−12.25 pp` (`5/5`)** in A and **`−16.60 pp` (`5/5`)** in B vs `tagged-redark` (`155 → 15` / `181 → 10` co-occurring recurrence + moving failures vs `transformer-blind`).
- **Co-Primary Endpoint 2 — Executed Closed-Loop Donor-vs-Own Navigation (`200` disjoint pairs × 5 seeds / cohort, `T_exec = 20`): `DID NOT PASS PREREGISTERED CRITERIA` (mixed).** `transformer-l0gate` cleared the `≥ 80%` own-memory floor in `5/5` seeds in both cohorts (`87.9%` A, `88.4%` B, beating `always_turn` `44.0/41.5%` and `always_forward` `56.5/58.5%` by `+28.0..+32.5 pp`), and on conflicting-donor worlds (`opp_dream`), `transformer-blind` suffered confirmed drops (`−17.85 pp [4/5]` A, `−20.16 pp [5/5]` B) while `transformer-l0gate` stayed nearly flat (`−1.33 pp [0/5]` A, `−2.41 pp [0/5]` B; paired common-intersection gain `+13.44 pp [2/5]` A / `+15.75 pp [3/5]` B over `tagged-redark`). However, across **all 200 pairs**, concordant donors offset baseline losses (`redark −1.90 / −5.30 pp [1/5]`, `blind −3.80 / −6.40 pp [1/5]`) while foreign-maze Layer-1 carryover still cost `transformer-l0gate` `−4.50 pp` (A) / `−3.10 pp` (B) and `l0_flush` `−7.90 pp` (A & B), paired `opp_dream` CIs hit `2/5` and `3/5` instead of `≥ 4/5`, and `transformer-blind` missed the `> 20.0 pp` control margin in B by `0.1 pp` (`+19.9 pp`).
- **Locked Secondary Fog & Two-Cycle Audit (first `100` pairs of A & B, independent of primary verdict):** Replicated in both cohorts — `transformer-l0gate` suppressed fresh Cycle-2 contamination (`+0.0103 [0/5]` A, `+0.0038 [0/5]` B vs `+0.1306 / +0.1195 [5/5]` for `tagged-redark`) and improved clear-vision `SNR=1.0` own Brier (`−0.052 [4/5]` A, `−0.074 [5/5]` B), at the verified cost of discarding pre-gap own memory under foggy or blank returns (`SNR ≤ 0.5`: `43.3%` / `30.4%` retention vs `58.5–65.0%` for ungated `transformer-blind`; `+0.059` / `+0.071` own Brier cost vs `tagged-redark` at `SNR=0.5`, `3/5`).
- **Round 2 Follow-Up `[DEV]` — Precision-Gated All-Layer Epistemic Gate (`transformer-epistemic-v2`, models 41–45, [`dev28`](evidence/round2-epistemic-v2/README.md)):** Diagnosing the Cohort A/B non-conflicting donor drop on fresh `dev27` traced it to a contrastive `state.memory` shortcut inside `posterior(code, memory)` (`r = −0.54`, penalizing `SAME` by `−5.7` to `−18.2 pp` while boosting `OPP`). Combining parameter-free structural visual precision (`blur_std * coherence`), precision-weighted posterior decoupling at recontact, and transition-only all-layer KV gating (exact `854,739` params, trained on identical 5-seed data, `val = 0.0410–0.0455`) achieved on fresh disjoint `dev28`: **`3.90%`** natural recurrence (`15.7%` cond, `−13.20 pp [5/5]` vs `tagged-redark`), **`ALL 89.6% → 89.7% (+0.1 pp)`, `OPP 88.4% → 88.4% (+0.0 pp)`, `SAME 90.7% → 90.9% (+0.2 pp)`** executed navigation (`0/5` negCI; discordant `0/1` across 1,000 comparisons vs `138/69` `tagged-redark` and `53/50` `l0gate`), `0/5` C1/C2/R=1..8 donor residual, **`94.9–95.4%`** pre-gap own retention across ALL foggy SNRs `0.0..1.0`, and **`95.4%`** retention under pure TV static — with one documented limit at moderate additive Gaussian noise (`σ = 0.15`: `oppDonB = 0.561` vs `0.086` `l0gate`).
- **Round 3 Locked Confirmatory Study — Selective Epistemic Memory Revision (Reserved Cohorts C & D, 10 December 2026, models 46–70; [`confirmatory-r3-cd` Report & Figure](evidence/confirmatory-r3-cd/README.md) · [`docs/confirmatory_r3_cd_manifest.json`](confirmatory_r3_cd_manifest.json) · [Interactive Counterfactual Replay](../website/selective.html) · [Dev30 Study](evidence/round3-selective-update/README.md)):** Locked pre-outcome at commit `0343eb8` (from `516198a`, SHA-256 `8b433b3b...`), executed **once** on untouched map-fingerprint-disjoint **Cohorts C (`4000000..4000399`) and D (`5000000..5000399`)** across all 7 five-seed model families (`35` models), and verified with PyTorch disabled (`sys.modules["torch"] = None`). **Binding verdict: `CONFIRMED` (`16/16` preregistered criteria passed: `8/8` on C, `8/8` on D).** On validated two-fact partial observations (`100%` pixel isolation, `obs_only = 50%`, `oracle = 100%`), **`r3-selective` (Epistemic-v3, `860k` params = `+5.3k` over `v2`, logit soft-capping `cap = 8.0` + self-supervised encoder confidence + pairwise content × relative-odometry supersession)** achieved **`74.06%` `[68.4, 79.4]`** (Cohort C) and **`71.56%` `[65.8, 77.0]`** (Cohort D) Joint Belief & Executed 2-Leg Route Completion (**`7.03%` collisions** in both cohorts), beating `frozen-v2` (`48.3% / 53.1%`) by **`+25.78 pp` (`5/5`, `5/5` CI>0)** on C and **`+18.44 pp` (`5/5`, `4/5` CI>0)** on D, and beating training-matched whole-frame `r3-enc-conf` (`47.8% / 48.3%`, `42.0% / 42.7%` collisions) by **`+26.25 pp` / `+23.28 pp`**, slashing actual `before-correct → after-wrong` hidden overwrites from `28.6–38.0%` down to **`1.25%` (C) / `1.87%` (D)** (`1.56% / 2.23%` conditional), following A/B visibility reversal (`73.1/75.0%` C; `71.9/71.2%` D), fixing `σ = 0.15` noise (`0.132 / 0.140` vs `0.564 / 0.557`), beating both pixel gates on an unseen localized center occluder (`0.332 / 0.350` vs `0.524 / 0.575`; `r3-enc-conf` lower at `0.252 / 0.258`), retaining `89.0% / 88.2%` on blank fog & TV static, and clearing the single-corridor nav guard (`min seed 79.5% / 80.5%`, `|Δ| = 1.9 / 1.4 pp`, with `47/28` C and `42/28` D discordant pairs vs `0/2` and `0/3` for whole-frame `v2`). Full 2×2 ablations replicated on both C & D (`r3-sel-no-motor = 63.3/62.7%`, `r3-sel-no-content = 54.5/54.5%`).
- **Development Mechanistic & Auxiliary Evidence (`[DEV]`):** Recurrent GRUs (`0/5` donor dark re-emergence across synthetic and unedited swaps; `9.8–10.6%` natural recurrence in A/B); Layer-0 causal entry gate across 25/25 standard Transformers and `W=16` vs `W=32` FIFO scaling ([cross-architecture](evidence/arch-compare-20261208/README.md), [`dev24`](evidence/executed-nav-20261209/README.md), [`dev25`](evidence/natural-recurrence-20261209/README.md), [`dev26`](evidence/gate-audit-20261209/README.md), [matched history](evidence/matched-history-20261208/README.md), [dark re-emergence](evidence/dark-reemergence-20261208/README.md), [dose-response `λ*=0.20`](evidence/dose-response-20261208/README.md), [blank-fog overwrite](evidence/evidence-strength-20261208/README.md)); calibrated Reality Ledger matched a prior-only baseline on uncovered views (`0/5`, [ledger-vs-prior.json](evidence/dream-replication-20261208/ledger-vs-prior.json)); and entropy-based one-glance look selection failed to beat random or fixed looks (`H3` negative, [reality-check-dev12.json](evidence/dream-replication-20261208/reality-check-dev12.json)).

**Study 0 (prior pilot):** [Explore the 128-pair wall-memory study](../website/scale.html) · [Watch the recorded intervention](../website/wall-transplant.mp4) · [Methods, controls and results](wall_memory_study.md). Three trained visual encoders each identified 256/256 withheld walls after blind rotation. Swapping visual codes switched every choice to the donor. A full-RGB geometry control also solved this test. This is background evidence for the new question, not a result about dream contamination.

The current codebase is a working baseline and pilot instrument for that investigation.

afterimage is a small PyTorch research project about the boundary between observation and imagination in a learned world model. It includes a clean Mini Dreamer baseline, an audit, a frozen action-only Dream runtime, and a browser instrument that pairs its predictions with independent simulator frames. The existing wall-recall and rollout results motivate the new question; they do not yet answer whether a model's own dream contaminates its beliefs after sensor recontact.

In the reference CPU smoke study, the recurrent model's mean squared error was **0.0109** at one step and **0.0075** at 100 steps. Last-frame persistence scored **0.0031** and **0.0091** respectively. Persistence still led on MAE and SSIM at 100 steps, and the learned model produced very little visual separation between four different action scripts. Read the [technical writeup](technical_writeup.md) and [raw results](evidence/study.json).

## Windows setup

Use Windows x64, Git, and Python 3.10 available through the Windows Python launcher. FFmpeg is used for MP4 export. The setup script creates a local environment, installs pinned dependencies, checks that PyTorch executes a matrix multiplication on the selected device, and fetches the exact Mini Dreamer baseline.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1
$py = ".\.venv\Scripts\python.exe"
$device = "cuda"
```

Use the explicit CPU setup for smoke tests or playback. The pip installation stays inside its own virtual environment.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1 -Device cpu
$py = ".\.venv-cpu\Scripts\python.exe"
$device = "cpu"
```

The CUDA wheel is about 2.5 GB on Windows. You can pass a previously downloaded official wheel to setup with `-TorchWheel`. Training defaults to CUDA and exits with an error if CUDA is unavailable. On this host the NVIDIA driver reported a GeForce RTX 3050 Laptop GPU with **4096 MiB** of dedicated VRAM. [Official PyTorch wheel installation reference](https://pytorch.org/get-started/previous-versions/).

## Reproduce the reference study

```powershell
$env:PYTHONUTF8 = "1"
& $py -m unittest discover -s tests -v
& $py scripts/baseline.py --device $device --out runs/upstream
& $py -m afterimage smoke --device $device --upstream runs/upstream/model.pt --out runs/smoke
```

The baseline harness collects 105 transitions, trains for two epochs, runs the original evaluator, and drives the original pygame loop with synthetic key events under SDL's dummy display. It saves a trace and screenshots. The last command trains three 120-update runs on identical episode data and executes the six experiments. Omit `--upstream` to run the core study independently of Mini Dreamer. Choose a fresh output directory for another run.

### Collect, train and evaluate separately

```powershell
& $py -m afterimage collect --config configs/local.json --out runs/local/data
& $py -m afterimage train --config configs/local.json --device $device --data runs/local/data --out runs/local/sequence --stop-after 10
# With the full configuration and budget unchanged, resume after the initial 10 updates.
& $py -m afterimage train --config configs/local.json --device $device --data runs/local/data --out runs/local/sequence --resume runs/local/sequence/step-000010.pt
& $py -m afterimage evaluate --device $device --checkpoint runs/local/sequence/step-003000.pt --out runs/local/results
```

| Preset | RGB resolution | Batch × sequence | Updates | Intended use |
| --- | ---: | ---: | ---: | --- |
| `smoke.json` | 32 × 48 | 8 × 5 | 120 | Pipeline and quick comparisons |
| `local.json` | 48 × 64 | 12 × 8 | 3,000 | 4 GiB target, CUDA AMP |
| `extended.json` | 48 × 64 | 12 × 12 | 12,000 | Longer comparisons, CUDA AMP |

On the RTX 3050, two 14-update mixed-precision calibrations measured medians of 0.084 s and 0.107 s per update, with peak PyTorch allocations of 124 MiB and 183 MiB respectively. The corresponding CPU medians were 0.204 s and 0.456 s. Simple update-only extrapolations are **4** and **21 minutes** on this GPU and **10** and **91 minutes** on CPU. Data generation, validation and checkpoints add time. The full presets were not used for the reference results.

## Live interface and recording

```powershell
& $py -m afterimage launch --device $device --checkpoints runs/smoke/sequence
& $py -m afterimage record --device $device --checkpoint runs/smoke/sequence/step-000120.pt --seed 901 --actions forward,right,left,wait --out runs/manual.npz
& $py -m afterimage record --device $device --checkpoint runs/smoke/sequence/step-000120.pt --replay runs/manual.npz --out runs/replay.npz
```

Open [the local instrument](http://127.0.0.1:8765). Use **W/A/S/D** to move, **Space** to toggle playback, **.** to step, and **R** to reset. Timeline scrubbing reviews recorded frames. Running a counterfactual returns to the selected world's common start before applying the chosen repeated action. `Save recording` writes synchronized frames, actions, metrics and checkpoint identity to `runs/interactive`.

## Figures, video and static site

```powershell
& $py -m afterimage figures --results runs/smoke/results --training runs/smoke/sequence/training.json --out website/media
& $py -m afterimage video --study runs/smoke/results/study.json --learning runs/smoke/sequence --device $device --out website/media/demo.mp4
& $py -m afterimage memory --checkpoint runs/smoke/sequence/step-000120.pt --device $device --out runs/memory
Copy-Item -Path runs/memory/* -Destination website/media
ffmpeg -hide_banner -loglevel error -y -ss 25 -i website/media/demo.mp4 -frames:v 1 website/media/video-poster.png
& $py -m http.server 8766 --bind 127.0.0.1 --directory website
```

The static page plays recorded model output and works on ordinary static hosting. Copy the entire `website` directory, including the generated `media` folder. Set the `afterimage-repository` metadata field in `website/index.html` once afterimage has a public repository URL. Repo history excludes virtual environments, datasets, checkpoints and exported video. Reference JSON, selected figures and upstream screenshots are tracked under [docs/evidence](evidence).

## Research notes

- [Technical writeup](technical_writeup.md) and [experimental protocol](experimental_methodology.md)
- [Memory transplantation protocol, initial results and development plan](memory_transplantation.md)
- [Matched observation-head experiment and which-wall recall results](memory_transplantation.md#matched-training-with-a-normalized-observation-head)
- [Full look-and-return training at the same transition budget](memory_transplantation.md#training-through-the-blind-return-view)
- [Upstream audit](upstream_audit.md) and [architecture](architecture.md)
- [Video storyboard](video_storyboard.md)
- [Attribution](../ATTRIBUTION.md) and [MIT license](../LICENSE)
