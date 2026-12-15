# Compositional Diagnostics, Unlabelled Prior Adaptation, and Full-Board Vision — Internal Development Plan

**Status:** Internal development plan written prospectively before generating outcomes (15 December 2026). **Not an external preregistration.** Built on commit `7e368e3` (`codex/integrated-paper`). All locked cohorts (A, B, C, D) and reserved namespaces in `afterimage/splits.py` remain untouched.

---

## 1. Milestone 4 — Composing a previously unseen diagnostic procedure from mundane primitives

**Motivation:** In pages 59–65, the agent had a dedicated `Flash` command that immediately returned a diagnostic bit in one step. That makes greedy one-step mutual information (`InfoGain`) work out of the box. Real diagnostic experiments often require **composing multiple mundane actions** where **no single action reveals anything on its own**.

**Exact 2-bay physical simulator (`scripts/adaptive_diagnosis_m4_compose.py`):**
- **Room geometry:** Two bays (`Bay A` and `Bay B`, rendered as real $12\times 12\times 3$ RGB door tiles from `boards.npz`). The cart starts facing `Bay A` (`view = A`) with a room wall switch set to `OFF` (`sw = 0`). The switch indicator LED is mounted on **`Bay B` only** (bottom strip `9:12, 3:9`, invisible when facing `Bay A`).
- **Five mundane primitives (no dedicated "test camera" command):**
  - `0 = face_A` (cost `0.03`): turn camera to face Bay A.
  - `1 = face_B` (cost `0.03`): turn camera to face Bay B.
  - `2 = toggle_switch` (cost `0.03`): flip the room switch (`sw -> 1 - sw`). Has **zero visible effect while facing Bay A**; changes Bay B's indicator LED w.p. `0.95` when power & camera are live.
  - `3 = push_faced` (cost `0.24`): push whichever door the camera currently faces (slides 5 px w.p. `0.80` iff the faced door is free, motor works, and camera is not stale).
  - `4 = wait` (cost `0.00`): do nothing.
- **Persistent hidden equipment states (4 balanced test states + 5th unidentifiable control):**
  - `0 = working_A_jam`: Bay A jammed, Bay B free (`0.80`), switch LED works (`0.95`).
  - `1 = working_B_jam`: Bay A free (`0.80`), Bay B jammed, switch LED works (`0.95`).
  - `2 = stalled_motor`: neither door slides (`0.0`), switch LED works (`0.95`).
  - `3 = stale_camera`: camera displays a frozen pre-episode panorama of `(Bay A initial, Bay B with LED=OFF)`. Turning between Bay A and Bay B still shows the two bays normally—so turning alone looks completely healthy! Neither door slides (`0.0`) nor does the LED flip (`0.0`).
  - `4 = shared_power_loss` (negative control): motor and switch share a dead power bus -> identical observation distribution to `stale_camera` under **every** composition of the five primitives!
- **Key structural property (verified mathematically before training):**
  - Starting from `(view=A, sw=0)`, **zero single primitives** distinguish `stalled_motor` from `stale_camera`: `IG(face_A)=0`, `IG(face_B)=0`, `IG(toggle_switch)=0`, `IG(wait)=0`, and `push_faced` is silent in both `stalled_motor` and `stale_camera` (as well as `working_A_jam`).
  - Therefore **greedy 1-step mutual information (`InfoGain`) must fail to discover the switch-and-view composition**!
  - Only a **multi-step composition** (`toggle_switch -> face_B` or `face_B -> toggle_switch`) reveals whether the LED on Bay B responded, separating `stalled_motor` from `stale_camera`!
- **Held-out composition training & exposure audit:**
  - Train a compact action-conditioned predictive world model (unlabelled HMM / factored dynamics over `(latent_mode, observable_bay, observable_switch_status)` using random single-step and short exploration transitions where **`toggle_switch` is observed ONLY while already facing Bay B (`view=B`)**, and **NEVER** in the `push_A(still) -> toggle_switch -> face_B` diagnostic composition!).
  - At test time (budget `H = 3` or `H = 4` steps from `(view=A, sw=0)`), compare:
    1. `greedy_1step_ig` (both exact Bayes and learned model) — tests whether 1-step InfoGain stalls!
    2. `best_fixed_openloop` (best precommitted sequence of length $H$ over all $5^H$ plans, both exact Bayes and learned model).
    3. `lookahead_learned` (2-step / $H$-step Bellman lookahead over the learned model's own predicted observations — **never shown any diagnostic composition in training!**).
    4. `informed_adaptive_opt` (exact Bellman DP over true simulator states).
  - **Counterfactual branching test:** Hold the hidden world fixed and flip the outcome of step 1 (`push_faced` at Bay A: `slid` vs. `still`); verify whether the learned lookahead planner switches from stopping/confirming `working_B_jam` to assembling the held-out `toggle_switch -> face_B` composition!
  - **Primary falsifier:** If greedy 1-step InfoGain already matches multi-step lookahead, or if the learned model only succeeds by memorizing training sequences rather than composing held-out transitions, report that failure openly.

---

## 2. Milestone 1B / 2B — Strictly unlabelled online prior adaptation

**Motivation:** Two sharp failures emerged in Milestones 1 & 2:
1. Frozen uniform-trained HMMs **reversed and lost** to informed fixed once $p_{\text{work}} \ge 0.6$ (`-0.0134` at $p_{\text{work}}=0.9$) because `init` kept `~2/3` mass on failures and always flashed first.
2. That same `1/3` training prior made the HMM pick `Flash -> Excluded` at $B=2$ in Milestone 2, collapsing Q2 repair to `0.700` (100% deferral).

**Method (`scripts/adaptive_diagnosis_m6_prior_adapt.py`):**
- Keep the frozen emission matrix `move` learned from unlabelled logs (`light-0`, `light-1`, `fresh-0..4`) **completely fixed** (zero fault labels!).
- Given an unlabelled prefix of $M \in \{8, 16, 32, 64\}$ single-board `(action, bit)` observations drawn from the current environment's unknown stationary mixture (uniform random actions, zero labels), estimate ONLY the environment's state prior $\hat{\pi} \in \Delta^{K-1}$ via 20 EM steps (with Dirichlet smoothing $\alpha = 0.5$) holding `move` fixed!
- Evaluate across:
  - **M1 mixture grid (`p_work ∈ [0, 1]`, `f_stalled = 0.50`):** 50 independent random prefix draws per mixture point (seeds `18700+`), reporting mean and 10th–90th percentile MSE vs. frozen HMM, informed fixed, and informed adaptive!
  - **M2 delayed-question benchmark (`B = 2` and `B = 3`):** test whether unlabelled prior adaptation under the balanced 6-state prior rescues Q2 repair at $B=2$ (moving off `0.700` pure deferral!) and $B=3$ (`0.776` -> ?).
  - **Negative control (mismatched prefix):** feed a prefix from `p_work = 0.9` into a `p_work = 0.2` test environment (and vice versa) to measure the honest cost of adapting to a shifted/stale prefix!

---

## 3. Milestone 3B — Uncropped full-board ($36\times 36$) zero-label vision & continuous emissions

**Motivation:** Milestone 3 still supplied the $12\times 12$ door-tile crop and hard-thresholded binary bits, causing `combined_ood` (`4×4` occluder) to lose to informed fixed (`0.2051` vs `0.1945`).

**Method (`scripts/adaptive_diagnosis_m3b_fullboard.py`):**
- **Remove the supplied $12\times 12$ tile crop:** Feed the **entire uncropped $36\times 36\times 3$ board** (`before_full`, `after_full`, `after_full - before_full` = 9 channels, plus anonymous one-hot action index `0..8` broadcast as a spatial map or FiLM/concat at the head — zero tile coordinates supplied!) to a zero-label `FullBoardCNN-PU` (~32K params, 3 seeds on RTX 3050 CUDA), trained on the 84 training sign patterns (`joint-training.npz`) strictly by contrasting unlabelled acted full-board pairs against null-action wait full-board pairs, and evaluated on the 42 disjoint test sign patterns (`boards.npz`) across all 6 visual nuisance rungs!
- **Continuous-emission Bayesian update on `combined_ood`:** Instead of collapsing the CNN-PU probability $p \in [0, 1]$ to a hard binary bit at the 96th quantile, discretize $p$ into **4 calibrated confidence bins** (histogram estimated strictly on training null/acted quantiles -> 4-symbol discrete emission channel, exact enumeration still possible!) and test whether preserving soft visual uncertainty recovers an adaptive gain on `combined_ood`—or proves that the `4×4` occluder destroys too much information even with soft beliefs!
- **Seed allocations:** `18600–18699` (M4), `18700–18799` (M1B/2B), `18800–18899` (M3B) — all strictly disjoint from `17000–18599` and all reserved/historical namespaces in `afterimage/splits.py`.
