# 6-Hour Autonomous Research Programme for Astra: Taking `PRI-WM` to Top-Conference Quality

**Workspace:** `C:\Users\abhin\afterimage` on local Git branch `codex/integrated-paper` (HEAD `d8f6bdc`).
**Hardware:** RTX 3050 4 GB CUDA (`.\.venv\Scripts\python.exe`, max 1 GPU job at a time) + CPU/NumPy-only env (`.\.venv-cpu\Scripts\python.exe`) + Tectonic (`C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1130-87-0_26.1130.87.0_x64__3k8sg7r9htsxt\dependencies\native\tectonic`) + PyMuPDF (`C:\Python313\python.exe`).
**PowerShell 5.1 rule:** Never use `&&` or `||`; use `;` and check `$LASTEXITCODE`. Always set `$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"`.

---

## Non-Negotiable Scientific Guardrails

1. **Preserve Experiment 1's Frozen Lock:** Do NOT modify `verifiable_exec/pri_env.py`, `verifiable_exec/pri_models.py`, `verifiable_exec/pri_eval.py`, or any of the 15 frozen files in `docs/evidence/pri-wm/models/`. Validation (`pri_wm_val.json`) is finished and the single held-out test (`pri_wm_test.json`) is already locked to those exact weights. Build all new experiments (Experiments 2, 3, 4) in **new sibling modules** (e.g., `verifiable_exec/pri_online.py`, `verifiable_exec/pri_compositional.py`, `verifiable_exec/pri_stress.py`) with strictly disjoint kit ID ranges (`>= 80000`).
2. **Preserve Prior History & Locks:** Do NOT push to GitHub, merge branches, initiate paid services, or touch `paper/main.pdf`, locked cohorts `A–D`, `afterimage/splits.py`, `docs/evidence/verifiable-exec/`, or untracked user files (`ANTIGRAVITY_DELAYED_QUESTION_PROMPT.md`, `CLAUDE_AFTERIMAGE_NEXT_CYCLE.md`, `Claude outputs/`). Always `git add` explicit file paths.
3. **Follow the Evidence:** Never hide negative results, OOD failures, or regimes where a simpler or neural baseline wins (e.g., `low_stakes_ood` or `cover_reveals_unfam`). A clean diagnosis of *why* something fails is worth more than a flattering accuracy table.
4. **Milestone Commits:** Make a clean, verified local Git commit on `codex/integrated-paper` after each major phase so 6 hours of work is continuously checkpointed.

---

## Current State at Handoff

- **Completed & Frozen (Experiment 1 — Core 3-Way Causal Reversal & Zero-Shot Economics):**
  - `verifiable_exec/pri_env.py`, `pri_models.py`, `pri_eval.py`, `tests/test_pri_wm.py` (3/3 passing without PyTorch).
  - 15 frozen checkpoints in `docs/evidence/pri-wm/models/` (`3` observers, `3` check models, `3` flat channels, `3` `Neural-VAWM-Fixed`, `3` `Cond-Neural-VAWM`).
  - `docs/evidence/pri-wm/pri_wm_val.json` complete (`48` val kits × `3` seeds × `5` trials × `8` regimes × `7` policies).
  - `docs/evidence/pri-wm/pri_wm_test.json` (`72` unseen test kits) was running on CUDA at handoff (~15 min remaining; already printed held-out check audit + `default_cam_on` [`PRI-WM +5.09` vs `NoChk +4.76`, `Cond-N +3.59`, `Fix-N +3.43`, `Rec +4.09`, `V&L -0.47`, `Orc +5.34`; causal `c0_early` brass: `0.8%` hides / `76.7%` rev_fam / `51.7%` neutral / `18.3%` rev_unfam / `75.3%` steel] and `cam_off_zerolog` [`PRI-WM +2.50`, `lck=0.24` vs `Cond-N -5.22`, `Fix-N -16.99`, `Rec +0.88`, `V&L +0.83`, `Orc +2.88`]).
  - `scripts/check_pri_wm.py` (PyTorch-free verifier) and `paper_ve/make_pri_figures.py` already written.

---

## 6-Hour Ambitious Execution Roadmap

### Phase 1 (~25 min): Lock & Verify Experiment 1 + Sample-Efficiency & Pareto Baselines
1. **Confirm `pri_wm_test.json` finished:**
   - Check `Test-Path docs/evidence/pri-wm/pri_wm_test.json` and `Get-Process python*`. Wait if still running; ONLY if no Python job is running and `pri_wm_test.json` does not exist, run `.\.venv\Scripts\python.exe -m verifiable_exec.pri_eval --split=test --eval-only` once.
   - Run `.\.venv-cpu\Scripts\python.exe -m scripts.check_pri_wm` and confirm `PASS` (15/15 SHA-256 match).
2. **Add Hard Heuristic & Pareto Comparators + Sample-Efficiency Curve (`verifiable_exec/pri_baselines_extra.py`):**
   - Without touching Experiment 1's frozen checkpoints, evaluate 4 additional comparators on the exact same 72 held-out test kits & fault seeds:
     - `Always-Defer`, `Always-Early`, `Always-Lock` (clean policy-space Pareto anchors showing defects vs. rework vs. time vs. net return),
     - `Cond-Neural-VAWM-InRangeOracle`: a 3-seed matched neural baseline trained on the **FULL** OOD cost range (`c_defect in [2, 48]`, `c_reopen in [1.0, 5.2]`, `c_lock in [0.6, 3.0]`) so we can separate **interpolation** from **extrapolation**! Does `PRI-WM` (which NEVER sees ANY costs during training!) still match or beat a neural baseline trained directly over the test cost range?!
   - Measure the **data & compute efficiency curve** of `PRICheckModel`: train `PRICheckModel` with `K in {1, 2, 4, 8, 16}` counterfactual pairs per kit (strictly on the 160 train kits, evaluated on val & test) and record L1 channel error, wall-clock seconds, parameter count, and downstream held-out return vs. `Cond-Neural-VAWM`!
   - Save results to `docs/evidence/pri-wm/pri_extra_baselines_test.json`. Commit locally.

---

### Phase 2 (~75 min): Experiment 2 — Compositional Multi-Cover Generalization (`verifiable_exec/pri_compositional.py`)
**Scientific question:** *Does `PRI-WM` scale beyond a single cover decision to **simultaneous, opposing work-order choices** on unseen hardware combinations?*
1. **Environment (`PRI-2Cover`, disjoint kit IDs `train: 80000..80199`, `val: 81000..81047`, `test: 82000..82071`):**
   - Build a clean 4-bay workbench (`Bay 0, Bay 1, Bay 2, Bay 3`) with **TWO independent covers**: `Cover A` over `Bay 0` AND `Cover B` over `Bay 1` (both base sub-assemblies required before `Bay 2, Bay 3`), each independently drawn from `{cover_hides, cover_reveals, cover_neutral}`!
   - **Compositional OOD Split (the killer test!):**
     - **Train kits (200):** Contain ONLY matched/symmetric or single-cover pairings: `(hides, hides)`, `(reveals, reveals)`, `(neutral, neutral)`, `(hides, neutral)`, `(neutral, hides)`, `(reveals, neutral)`, `(neutral, reveals)` — **ZERO** examples of `(hides, reveals)` or `(reveals, hides)`!
     - **Val (48) & Test (72):** Specifically test BOTH seen pairings AND the **100% unseen opposing-order compositional pairings `(hides, reveals)` and `(reveals, hides)`** where the optimal robot must **simultaneously DEFER Cover A while CLOSING Cover B EARLY** (and reverse on `(reveals, hides)`!) on the **exact same chassis**!
   - Assert exact byte-for-byte 0-pixel occlusion proofs for both Cover A and Cover B independently (add unit test in `tests/test_pri_compositional.py`).
2. **Models & Baselines (3 seeds, strictly train -> val freeze -> single test run):**
   - `PRIObserver2C`: uncropped `96×96` observer for 4 bays + 2 covers (NO `UNREADABLE` labels).
   - `PRICheckModel2C`: predicts per-bay $2 \times 3$ post-reset check channels `(4, 2, 3)` for `(covA_closed, covB_closed)` strictly from opening RGB + matched counterfactual rollouts — ZERO costs, ZERO cover-type labels!
   - `PRI-WM-2C` vs. `PRI-NoCheck-2C` vs. `Cond-Neural-VAWM-2C` vs. `Verify-and-Log-2C` vs. `Recover-Only-2C` vs. `Oracle-PRI-2C`.
   - Measure **Joint Compositional Reversal Accuracy** (how often the agent simultaneously makes the right opposing work-order decision on BOTH Cover A AND Cover B on unseen `(hides, reveals)` and `(reveals, hides)` kits!), net return, defects, reopens, locks, travel, and kit-clustered 95% CIs across `default_cam_on`, `cam_off_zerolog`, `high_stakes_ood`, and `cheap_lock_ood`!
   - Save frozen checkpoints + `docs/evidence/pri-wm/pri_2cover_val.json` and `pri_2cover_test.json`. Commit locally.

---

### Phase 3 (~75 min): Experiment 3 — Observer Drift, Unfamiliar Hardware & Online Self-Calibrating `PRI-WM` (`verifiable_exec/pri_online.py`)
**Scientific question:** *What happens when the frozen visual observer degrades at test time (unseen `bottom`/`left` indicator layouts, dim lighting, heavy Gaussian noise, or a localized grease smudge over Bay 0)? Can `PRI-WM` detect observer degradation online and adapt its work order **without retraining any neural weights**?*
1. **Two clean hypotheses tested on the frozen Experiment 1 checkpoints (plus a clean rotation-equivariant observer ablation!):**
   - **Part 3A — Diagnosing & Fixing Unfamiliar Indicator Generalization:**
     - Train a 3-seed **spatially-invariant observer ablation** (`PRIObserverCNN-RotAug` / local-patch pooling, STILL seeing `0%` `bottom`/`left` indicators directly or testing standard bench-rotation augmentation vs. unaugmented CoordConv — state supervision and augmentation transparently!) to isolate whether unfamiliar-indicator failure comes from `CoordConv` positional memorization in the observer, in `PRICheckModel`, or both! Report both the unaugmented failure AND the invariance ablation honestly.
   - **Part 3B — Online Self-Calibrating `PRI-WM` (`PRI-WM-Online`, ZERO Weight Retraining!):**
     - Treat `PRICheckModel`'s predicted channel $\hat{M}(x_0, c)$ as a **Dirichlet prior** $\text{Dir}(\alpha_0 \hat{M}(x_0, c))$ (e.g. pseudo-count $\alpha_0 = 4.0$, calibrated strictly on `val`!) over the post-reset check channel for the current bench/hardware stream.
     - During deployment on a stream of kits experiencing **unannounced test-time observer shift** (test 4 distinct shifts on held-out test kits `70000..70071`: (i) `cover_reveals_unfam` unfamiliar indicators, (ii) `heavy_noise` $\sigma = 28$, (iii) `dim_ood` $-40$ darkening, (iv) `bay0_smudge_ood` localized dark grease smear over Bay 0 where Bay 0 becomes unreadable even when open!):
       - On each episode where a post-reset check returns `REP_UNREAD` (completely **unlabeled** — needs ZERO ground-truth labels!) OR where a subsequent reopen/reseat reveals the actual outcome, `PRI-WM-Online` updates its posterior channel $\tilde{M}$ via simple Bayesian/Dirichlet shrinkage!
       - **The killer test (`bay0_smudge_ood` & `cover_reveals_unfam`):** On `bay0_smudge_ood`, Bay 0 is smudged even when open -> deferring Cover 0 NO LONGER WORKS! Watch whether `PRI-WM-Online` detects the spike in `REP_UNREAD` within 3–5 episodes and **automatically switches from `DEFER` to mechanical `LOCK` (`tug_lock`)** with ZERO neural retraining, beating static `PRI-WM`, `Cond-Neural-VAWM`, and `Recover-Only`!
       - Also include a **clean-bench negative control** (no shift) confirming `PRI-WM-Online` suffers zero degradation when the camera is healthy!
   - Save `docs/evidence/pri-wm/pri_online_val.json` and `pri_online_test.json`. Commit locally.

---

### Phase 4 (~40 min): Formal Decision-Theoretic Analysis & Showcase Replays + Interactive Viewer
1. **Formal Theory (`docs/evidence/pri-wm/theory_verification.json`):**
   - Formulate and prove cleanly in the paper:
     - **Proposition 1 (Factorized Zero-Shot Adaptation):** Separating learned post-reset check channels $P_\theta(r \mid y, x_0, c)$ from runtime economics $\mathcal{E}$ and observer access $\mathcal{O}$ yields a Bayes-optimal pre-reset work order across *all* $(\mathcal{E}, \mathcal{O}, p_{\text{int}})$ with regret bounded linearly by $\max_{c \in \{0,1\}} \|P_\theta(\cdot \mid \cdot, x_0, c) - P^*(\cdot \mid \cdot, x_0, c)\|_1 \cdot C_{\max}(\mathcal{E})$.
     - **Proposition 2 (Causal Reversal Condition):** Under matched jam risk $p$, travel cost $c_{\text{tr}}$, and reopen cost $c_{\text{reo}}$, delaying cover closure strictly dominates closing early iff $\Delta_{\text{PRI}} \equiv L_{\text{post}}(M_{\text{closed}}) - L_{\text{post}}(M_{\text{open}}) > c_{\text{tr}}$, which reverses sign strictly from the post-reset check channel alone (`cover_hides` vs `cover_reveals` vs `cover_neutral`), and collapses to mechanical locking whenever $\min(L_{\text{post}}(M_{\text{open}}) + c_{\text{tr}}, L_{\text{post}}(M_{\text{closed}})) > c_{\text{lock}}$.
   - Empirically plot predicted bound vs. measured regret across all 3 seeds and all 8 regimes!
2. **Real Recorded Replays & Minimalistic Interactive Web Visualizer:**
   - Export 4 paired held-out test replays (`docs/evidence/pri-wm/pri_showcase_replays.json` + `.npz`):
     1. Exact matched-physics 3-way reversal (`cover_hides`, `cover_reveals_fam`, `cover_neutral`),
     2. Camera-on vs. camera-off switch on the exact same test kit & fault seed,
     3. Unseen 2-cover compositional chassis `(Cover A hides, Cover B reveals)` showing simultaneous opposing work orders on one workbench,
     4. Honest OOD failure & `PRI-WM-Online` recovery (`bay0_smudge_ood` + `cover_reveals_unfam`).
   - Build a clean, minimalistic, zero-clutter interactive replay page at `website/pri_wm.html` (pure HTML/CSS/JS reading `pri_showcase_replays.json` + base64 PNG frames) showing real `96×96` frames, learned $2 \times 3$ check-report bars, live action timeline, and side-by-side policy comparison. Commit locally.

---

### Phase 5 (~90 min): Publication-Quality Figures & Complete Focused Paper (`paper_ve/main.pdf`)
1. **Write comprehensive evidence summary `docs/evidence/pri-wm/README.md`** covering Experiments 1, 2, and 3, exact supervision disclosures, all checkpoint SHA-256 hashes, and exact reproduction commands.
2. **Generate 6–7 razor-sharp CPU-only publication figures (`paper_ve/make_pri_figures.py`):**
   - **Fig 1 (Hero):** Real `96×96` RGB 3-way causal reversal (`hides` / `reveals_fam` / `neutral` / `reveals_unfam`) with byte-identical `0-px` occlusion proofs and pre-reset work-order reversal.
   - **Fig 2:** Learned `PRICheckModel` predicted vs. empirical 2×3 check-report probabilities (familiar vs. unfamiliar OOD) + **sample-efficiency & compute curve** (`K=1..16` vs. `Cond-Neural-VAWM`).
   - **Fig 3:** Experiment 1 main proof — (A) Causal 3-way `c0_early` reversal, (B) Observer access switch (`cam_on` vs `cam_off`, fixed physics/faults), (C) Valid vs. invalidated `Verify-and-Log` comparison.
   - **Fig 4:** Experiment 1 zero-shot economic generalization (`low_stakes`, `default`, `cheap_lock`, `expensive_reopen`, `high_stakes`) including `Cond-Neural-VAWM-InRangeOracle` + separate defects / reopens / locks / travel / escalations breakdown!
   - **Fig 5:** Experiment 2 **2-Cover Compositional Generalization** — real `96×96` RGB frames of an unseen `(Cover A hides, Cover B reveals)` chassis + joint compositional accuracy & return across seen vs. unseen pairings!
   - **Fig 6:** Experiment 3 **Online Self-Calibrating `PRI-WM-Online`** under unannounced observer shifts (`cover_reveals_unfam`, `heavy_noise`, `dim_ood`, `bay0_smudge_ood`) — adaptation curves over episodes 1..24 showing automatic switch to mechanical locking under `bay0_smudge_ood` + zero degradation on clean bench!
   - Visually inspect EVERY single PNG with `read_file` and refine until typography, spacing, labels, and contrast are crisp at print size.
3. **Rewrite `paper_ve/main.tex` → `paper_ve/main.pdf` (target: 10–12 main pages + concise 2–3 page technical appendix):**
   - **Title:** *Post-Reset Identifiability World Models: Learning Which Checks Survive a Memory Wipe* (author: Weptune).
   - Crisp, jargon-light, simulation-first narrative: open with the concrete assembly dilemma, state the exact mechanism & factorization theorem clearly, position honestly against all prior art (Sampath et al. 1998, Ibrahim et al. AAAI 2017, Chen & Wei 2026, Eysenbach et al. ICLR 2018 Leave No Trace, Li et al. 2026 Failure-Aware RL, Counterfactual Fault Diagnosis 2025, Boeing US11442438B2, Blackwell 1953, WISER 2025, WorldTriage 2026, AgentChord / Causal-History Recovery / CaAP 2026 — explicitly disclaiming novelty on camera gates or classical VoI!), cite the archived 89-page `paper/main.pdf` briefly in Motivation without re-litigating all 31 earlier experiments, and walk cleanly through Experiments 1, 2, and 3 with full separate failure/cost tables, kit-clustered 95% CIs, per-seed dispersion, and a candid Limitations & Failure Modes section.
   - Compile with Tectonic (`TEX_WARNINGS=0`), render EVERY PDF page via `C:\Python313\python.exe` + PyMuPDF (`fitz`), and visually inspect every page with `read_file` to guarantee zero overlaps, zero orphan headings, zero clipped tables/figures.

---

### Phase 6 (~20 min): Independent PyTorch-Free Verification & Final Clean Local Commit
1. Update `scripts/check_pri_wm.py` to independently verify (WITHOUT importing PyTorch) ALL THREE experiments (`pri_wm_val/test`, `pri_2cover_val/test`, `pri_online_val/test`, `pri_extra_baselines_test`, `pri_showcase_replays`), all split disjointness, all 0-pixel occlusion proofs, and live SHA-256 hashes of every saved checkpoint!
2. Run the full PyTorch-free verification & unit-test suite:
   ```powershell
   $env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
   .\.venv-cpu\Scripts\python.exe -m scripts.check_pri_wm
   .\.venv-cpu\Scripts\python.exe -m scripts.check_verifiable_exec
   .\.venv-cpu\Scripts\python.exe -m unittest tests.test_pri_wm tests.test_pri_compositional tests.test_verifiable_exec tests.test_epwm tests.test_delayed_question_ladder tests.test_splits -v
   ```
3. Stage ONLY explicit new/updated `PRI-WM`, `paper_ve`, and `website/pri_wm.html` files (leave untracked user files untouched!), verify `git diff --cached --check` and `git status`, and commit cleanly on local branch `codex/integrated-paper` (do NOT push).
