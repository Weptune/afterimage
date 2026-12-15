# Adaptive Diagnosis, Delayed Questions, Raw-Vision Diagnostics and Recovery — Internal Development Plan

**Status:** Internal development plan written prospectively before generating new experimental outcomes (15 December 2026). **Not an external preregistration.** All historical locked cohorts (A, B, C, D) and reserved namespaces in `afterimage/splits.py` (latch, carousel, four-door `190,000,000–190,999,999`) remain strictly untouched.

## Provenance and frozen inputs

- **Git base:** `0d5734c` on local branch `codex/integrated-paper` (descendant of research checkpoint `a7c07c1`).
- **Frozen input SHA-256 digests:**
  - `docs/evidence/unnamed-states/fit-light-0.npz`: `1ed3a48b6ad64001ba8f9df729ad689e12612f7ad5454a081cbdb8354757ffdb`
  - `docs/evidence/unnamed-states/fit-light-1.npz`: `00c75778c162eb29c6efe62c56405aad29dd9c7d4ceb5ac0a6c95f31bde364cc`
  - `docs/evidence/unnamed-states/sequence-0.npz`: `87a5f760654e2a2375e972edab65c2525b9da7abc33bc98556d44f77d3dc7aba`
  - `docs/evidence/unnamed-states/sequence-1.npz`: `7f648d1a9cdcfc812448c300a5300d78177c9d0d07a28bfb507894fef2c40935`
  - `docs/evidence/visual-diagnostic/joint-training.npz`: `f5874eb1baa139d726f2fca1c7181fe91e1d8deeece2f68e6609276ed0b44603`
  - `docs/evidence/physical-audit/fit.npz`: `7e24fb2a9bbc43cb581ac17a257704e3df3718432a22061e36295b1fefb5b513`
  - `docs/evidence/physical-audit/boards.npz`: `82b625a5234d2c7f10edf320e40f67e52d802a03be45eccfd65ff68e2ee2bb69`
- **Independent reference enumerator:** `scripts/adaptive_diagnosis_ref.py`, validated by `tests/test_adaptive_diagnosis.py` against all published `sequence-0/1` values to `<1e-12`, an analytical one-action toy, an unidentifiable twin control, Bellman dominance (`informed_adaptive <= informed_fixed`), and an 80,000-trial independent Monte Carlo cross-check.

---

## Milestone 1 — Boundary of the adaptive advantage

**Central question:** On pages 59–60, two learned HMM fits (`light-0` with $K=6$, `light-1` with $K=4$) achieved 0.08781 and 0.08612 forecast MSE on a balanced four-condition test, beating the exact informed fixed-sequence optimum (0.09054) while spending 0.397 vs. 0.720 in diagnostic fees. Does that adaptive gain survive realistic changes in equipment prior, cost/budget constraints, stronger simple baselines, and fresh training draws—or where does it tie or reverse?

**Explicit falsifiers:**
1. Under working-heavy equipment mixtures ($p_{\text{work}} \ge 0.8$), a frozen learned HMM trained on uniform equipment mixtures may waste its first check on a flash and lose to both the informed fixed sequence and a simple push-first rule.
2. A two-line human-written heuristic tree (`Flash -> if 0 repeat Flash else Push excluded -> if 1 Push cand0 else Push excluded`) may match or beat the learned adaptive policy when paired with the same predictor.
3. On fresh experience draws, EM model selection may fail to recover the four-way distinction or yield high variance across seeds.

**Predeclared experimental design:**
1. **Equipment mixture grid (exact enumeration, frozen `light-0`, `light-1`, plus fresh fits):**
   - Total working mass $p_{\text{work}} \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}$ (split equally between `w0` and `w1` on the main grid), crossed with stalled share of failure mass $f_{\text{stalled}} \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$ (for $p_{\text{work}} < 1$).
   - Named reference regimes: published balanced `(0.50, 0.50)`, working-heavy `(0.90, 0.50)`, failure-heavy `(0.10, 0.50)`, asymmetric jam (`w0=0.40, w1=0.10, stalled=0.25, stale=0.25`), stalled-vs-stale only `(0.0, 0.50)`, and shared power loss (`100%` power loss control).
   - Separate rate-sensitivity block (at balanced prior): $p_{\text{push}} \in \{0.50, 0.65, 0.80, 0.95\}$, $p_{\text{light}} \in \{0.70, 0.85, 0.95\}$, and background false-change rate $\epsilon \in \{0.00, 0.02, 0.05\}$.
2. **Separating information from price:**
   - Equal step cap $B=3$ (primary replication).
   - Equal hard monetary budget caps: $0.30, $0.51, and $0.72 (recomputing legal informed fixed & adaptive optima with optional shorter sequences).
   - Priced utility $\text{MSE} + \lambda \cdot \text{fee}$ for $\lambda \in \{0.0, 0.02, 0.05, 0.10\}$ with legal early stopping.
   - Exact lower convex hull of randomized fixed schedules evaluated at each adaptive policy's exact expected fee (`fixed_randomized_frontier_risk`).
3. **Baselines and ablations (balanced 4-condition + working-heavy 0.90):**
   - Uniform random triple, always flash `(8,8,8)`, repeat-last-bit predictor, best single fixed rank repeated, best fixed triple for each fitted predictor, independent replay (cost-matched), two-line human-written flash-then-push rule (paired with both the fitted predictor and the exact Bayes predictor), short-history empirical lookup learned from the exact same unlabelled logs (`light-data-0/1`, using stationary prefix counts), exact informed fixed optimum, exact informed adaptive optimum.
   - Mechanistic ablations of `light-0/1`: posterior reset (no belief update), action-answer correspondence shuffled, frequency-only summary (marginal rates only), and consistent random action relabeling (permutation invariance check).
4. **Seed and initialization replication:**
   - Preserve `light-0` and `light-1` (`seeds 17701, 17702`).
   - Collect **5 fresh independent experience draws** (`seeds 18101..18105`, 256 train + 128 val streams of 192 boards, same unlabelled 9-action generator).
   - On draws `18101..18102`, cross with **3 independent EM initialization seed blocks** (`init_block = 0, 1, 2`) to separate experience variance from EM initialization variance.
   - Include working-only, within-stream shuffle, and pooled-shuffle controls on draw `18101`.
   - Report selected $K$, validation NLL, first action, tree structure, irreducible vs. excess risk, and signed risk gaps (`informed_fixed - learned_adaptive`, `fitted_fixed - learned_adaptive`, `replay - learned_adaptive`, `learned_adaptive - informed_adaptive`).

---

## Milestone 2 — Choosing experiments before knowing the question (Delayed Question)

**Central question:** Connect active experimentation directly back to Afterimage's opening thesis (*what must a world model remember before it knows the question?*). If an agent must choose its experiments *before* learning which downstream question will be asked—with its internal state frozen and forked once the check budget ends—does an experiment optimal for next-observation forecasting (`Q1`) systematically conflict with an experiment optimal for a repair-or-defer decision (`Q2`) or a post-restoration counterfactual (`Q3`)?

**Minimal exact generative model (6 unmerged physical states):**
- Separate hardware mode $h \in \{\text{working}, \text{stalled}, \text{stale}\}$ from jammed door target $y \in \{0, 1\}$, yielding 6 states $(h, y)$.
- Emissions for actions $a \in \{0,\dots,8\}$:
  - $(\text{working}, 0)$: $r = (0, 0.8, 0.8, \dots, 0.8, 0.95)$
  - $(\text{working}, 1)$: $r = (0.8, 0, 0.8, \dots, 0.8, 0.95)$
  - $(\text{stalled}, 0)$ and $(\text{stalled}, 1)$: $r = (0, \dots, 0, 0.95)$ (target unobservable while stalled!)
  - $(\text{stale}, 0)$ and $(\text{stale}, 1)$: $r = (0, \dots, 0, 0)$ (target and flash unobservable while stale!)
- Three delayed questions revealed ONLY after the budget $B \in \{2, 3\}$ is exhausted (no further observations allowed):
  - **Q1 (Next-change forecast):** Predict $P(Y=1 \mid a_4)$ across uniformly drawn $a_4 \in \{0,\dots,8\}$; scored by Brier skill $1 - \text{MSE}$ (and raw MSE reported separately).
  - **Q2 (Repair or defer):** Choose `repair 0` (payoff 1 if $y=0$, 0 else), `repair 1` (payoff 1 if $y=1$, 0 else), or `defer` (payoff $d=0.70$).
  - **Q3 (Counterfactual hardware restoration):** "If the motor is repaired right now (mapping `stalled -> working` while leaving `stale` camera unchanged), will pushing an excluded door visibly move?" (Binary proper Brier score / accuracy; requires distinguishing `stalled` from `stale`!).
- **Evaluated policies (exact enumeration, zero leakage of question identity into collection):**
  1. `Q1-optimal` (told Q1 in advance),
  2. `Q2-optimal` (told Q2 in advance),
  3. `Q3-optimal` (told Q3 in advance),
  4. `Mixture-optimal` (exact Bellman adaptive optimum for uniform 1/3 mixture of Q1, Q2, Q3 revealed after stopping),
  5. `Best fixed mixture` (exact optimal precommitted fixed list for the same mixture),
  6. `Generic InfoGain` (exact Bayes one-step mutual information over the 6 states — question-agnostic!),
  7. `Learned HMM InfoGain` (`light-0/1` and fresh 5-seed fits, using working-only anchors for Q2 transfer — zero fault labels during training!).
- **Two-history memory intervention pair:** Construct two histories sharing an identical current board appearance and identical optimal immediate guess, differing only in an earlier prior observation (e.g., an earlier clue shifting $P(y=0)$ from 0.85 to 0.15, or shifting $P(\text{stale})$ vs $P(\text{stalled})$), so the optimal next diagnostic action reverses. Verify byte-identical current views and test state-swap vs. irrelevant-edit and history-blind controls.

---

## Milestone 3 — Raw-RGB diagnostic ladder without a privileged change bit

**Central question:** Does adaptive diagnosis survive when the binary change detector `observe(before, after)` is removed and replaced by raw $12\times 12\times 3$ RGB before/after door tiles under realistic visual nuisances—especially a **stale after-frame with independent sensor noise** that completely breaks exact pixel equality?

**Controlled 6-rung visual nuisance ladder (one change at a time on held-out boards from `physical-audit/boards.npz`):**
1. `clean`: exact rendered $12\times 12$ RGB before/after tiles.
2. `illum`: global per-frame illumination shift $\pm 18$ RGB units (independent on before & after frames).
3. `noise`: independent Gaussian sensor noise ($\sigma = 12/255$) on before & after frames—**including stale after-frames**, so `before != after` on 100% of stale trials!
4. `jitter`: 1-pixel random spatial alignment jitter + sensor noise ($\sigma = 8/255$).
5. `distractor`: random flashing nuisance pixel in the corner border + illumination shift + sensor noise ($\sigma = 8/255$).
6. `combined_ood`: combined illumination + noise + jitter + partial corner occlusion held out from training!

**Matched detectors compared (zero simulator fault labels; trained only on disjoint `joint-training.npz` board renders):**
- Exact pixel-equality detector (`any(before != after)` — reference that collapses under noise/stale-with-noise),
- Tuned raw L1 pixel-difference threshold (tuned only on training boards),
- Illumination-normalized / 1-px-aligned L1 difference threshold (strong hand baseline),
- Small learned RGB Siamese/pair CNN (`before, after, anonymous action_id -> P(change)`), trained across **3 seeds** on disjoint training boards with either supervised change labels (disclosed!) or **self-supervised temporal consistency / clean-to-noisy matching** (strictly unlabelled dynamics condition), then plugged directly into the unlabelled HMM fitter and adaptive 3-check tree!

---

## Milestone 5 — Closed-loop recovery with randomized onset and duration

**Central question:** On page 58, the learned 3-state repair planner avoided wrong repairs during the fixed outage (boards 65–128) but skipped **35.14%** of repairs after recovery (boards 129–192), and reduced reward on healthy streams with changing lamps (`0.805 -> 0.778`). Can a recovery-aware retest policy reduce post-recovery deferral without re-introducing costly wrong repairs, under **randomized outage onset and duration** (so board number cannot cheat)?

**Design:**
- Evaluate on fresh streams (`seed 18501`, 256 streams × 192 boards) with common potential outcomes across: (i) original fixed outage (65–128, lamps flip at 97) for direct comparison, (ii) randomized onset $t_{\text{start}} \sim \text{Uniform}[25, 85]$ and randomized duration $D \sim \text{Uniform}[24, 72]$, (iii) healthy changing lamps, (iv) cycling outages, (v) weak motor, (vi) shared power loss / stale camera, and (vii) display echo.
- Compare: defer-only, act-now (basic), periodic audit, old `learned` 3-state planner (page 58), supplied restart planner, **learned recovery-aware planner** (adding explicit flash/excluded retest action with learned HMM transition hazard & uncertainty-driven retest value), and a cheap two-line adaptive rule.
- Score: correct %, wrong %, deferred %, attempted %, conditional success given attempt, diagnostic actions, recovery latency (boards after true restart until 3 consecutive non-deferred attempts, explicitly reporting censored streams that never resume), and net reward with 5,000 paired stream bootstrap intervals.

---

## Seed allocation & stop rules

- All new experience/simulation seeds use `18100–18999` (disjoint from `17000–17818` and from every layout seed namespace in `afterimage/splits.py`).
- Visual board evaluations reuse the development pool (`joint-training.npz` for training, `boards.npz` for held-out testing — already disjoint by 84 vs. 42 sign patterns), clearly disclosing reuse and counting layouts once.
- **Stop rules:** If any independent verification test fails or reveals leakage, halt downstream scaling, diagnose, record the failure, and fix before proceeding. Keep all previous evidence directories (`docs/evidence/unnamed-states/`, etc.) strictly immutable; write all new evidence under `docs/evidence/adaptive-diagnosis/`.
