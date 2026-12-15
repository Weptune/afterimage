# Adaptive boundaries, delayed questions, composition, full-board vision and recovery

[Paper, pages 61–67 and 82](../../../paper/main.pdf) · [Plan 1](../../ADAPTIVE_DIAGNOSIS_PLAN.md) · [Plan 2](../../COMPOSITIONAL_DIAGNOSIS_PLAN.md) · [Preceding study](../unnamed-states/README.md)

Development experiments, 15 December 2026. Reuses the 8,192 training layouts (84 sign patterns) of `visual-diagnostic/joint-training.npz` and the 2,048 held-out layouts (42 disjoint sign patterns) of `physical-audit/boards.npz`. All historical locked cohorts (A, B, C, D) and reserved namespaces in `afterimage/splits.py` remain untouched.

## What was tested and what happened

1. **Milestone 0 — Independent reference enumerator (`scripts/adaptive_diagnosis_ref.py`).**
   Implemented separately from `unnamed_sequence.py` and `check_unnamed.py`. Reproduces all published `sequence-0/1.npz` values to $10^{-12}$, passes analytical, unidentifiable-twin, Bellman-dominance and 80,000-trial Monte Carlo cross-checks (`tests/test_adaptive_diagnosis.py`).
2. **Milestone 1 — Exact boundary of the adaptive advantage (`m1_boundary.json`, `m1_fits.npz`).**
   - Five fresh unlabelled experience draws (`seeds 18101–18105`, 256 train + 128 val streams) all selected $K=4$, began with a flash, and beat the informed fixed optimum (0.09054) on the balanced test at 0.08596–0.08671 (mean 0.08625; zero variance across 3 EM init blocks on two crossed draws). Working-only, within-stream-shuffled and pooled-shuffled controls all failed (0.3337, 0.1654, 0.2352).
   - A two-line human rule implements the exact same tree and scores 0.08487 with exact Bayes inference (tying the learned tree under exact Bayes); a non-parametric short-history lookup from the same logs scored only 0.1187 / 0.1321.
   - Across 51 equipment mixtures, frozen fits beat informed fixed for $p_{\text{work}} \in [0.1, 0.5]$ when both failures occur (up to +0.0065 at $p_{\text{work}}=0.4$), tie at $p_{\text{work}}=0$, and **reverse** for $p_{\text{work}} \ge 0.6$ (−0.0134 at $p_{\text{work}}=0.9$).
   - At equal expected spend (0.397), the lower convex hull of randomized fixed schedules with exact Bayes inference reaches at best 0.1058 MSE (~0.019 worse than the learned adaptive fits).
3. **Milestone 2 — Choosing experiments before knowing the question (`m2_delayed_question.json`).**
   - Unmerging hardware (`working/stalled/stale`) from jammed target (`cand0/cand1`) creates six persistent states. Freezing and forking the internal state after $B \in \{2, 3\}$ checks to answer Q1 (forecast), Q2 (repair/defer at 0.70) or Q3 (post-restoration counterfactual) exposes a three-way conflict: Q1-opt starts with an excluded push, Q2-opt pushes candidate~1, and Q3-opt flashes first.
   - At $B=2$, the delayed-mixture adaptive optimum reaches 82.6% normalized gain vs. 66.9% for the best fixed pair; the unlabelled HMM (trained with uniform 1/3 failure priors) picks `Flash -> Excluded` and scores 0.700 (pure deferral) on Q2 even under an exact Bayesian decoder. At $B=3$, native readouts capture 98.5–99.3% of Bayes-decoded tree value (0.826–0.832 vs. 0.839).
   - On byte-identical current $36\times 36$ RGB boards (0/3,888 pixels differ) and identical immediate repair (defer), earlier prefixes flip the next diagnostic action (Push vs. Flash) in 7/7 learned models; history-blind drops to 0/7; state swaps reverse 7/7; equal-$L_1$-norm (0.80) orthogonal edits preserve the push choice in 7/7.
4. **Milestone 3 — Raw-RGB visual nuisance ladder without change labels (`m3_raw_vision.json`, `m3_visual_samples.npz`).**
   - Across 6 rungs on 42 disjoint test sign patterns (4,000 pairs/rung), exact pixel equality collapses to 49.7–50.6% on every noisy rung (including stale after-frames with independent $\sigma=14$ sensor noise).
   - A 22,321-param CNN trained with **zero change labels** by contrasting acted pairs against null-action wait pairs (`CNN-PU`, 3 seeds, 96th wait-pair quantile threshold) scores 99.9% (clean), 97.2% (illum), 98.3% (noise+stale), 99.1% (jitter), 97.0% (distractor) and 80.8% on the held-out combined $4\times 4$ occluder (vs. 53.9% for illumination-normalized aligned $L_1$).
   - End-to-end strictly unlabelled refitting (`CNN-PU -> HMM`) beats informed fixed on `noise_stale` (0.0980 vs. 0.1052, +0.0073 MSE) and honestly loses on `combined_ood` (0.2051 vs. 0.1945).
5. **Milestone 5 — Closed-loop recovery under randomized outages (`m5_recovery.json`, `m5_recovery_traces.npz`).**
   - On 256 streams $\times$ 192 boards (`seed 18501`), active lamp-free excluded probing every 5 passive deferrals cuts post-restart deferral from 32.7% to 11.9% (fixed outage; latency 13 to 2 boards; 0% censored) and 27.5% to 11.1% (randomized onset/duration; latency 13 to 4 boards; 0% censored), raising net reward on fixed (+0.0025), random (+0.0038) and healthy-changing (+0.0041) streams.
   - `learned_flash_retest` leads on `stale_camera` (0.7620, cutting pushes 21.9% to 14.4%); active probing loses on `weak_motor` (−0.0135); the cheap two-line rule wins on single outages (0.7840 random), drops well below the passive HMM on changing lamps (0.7049 vs. 0.7756, still slightly above the 0.70 defer-only payoff) and below 0.70 on cycling (0.6819) and weak motors (0.6638); display echo still defeats every motion-based policy (0.34–0.40).
6. **Milestone 4 — Composing a held-out diagnostic procedure from mundane primitives (`m4_compose.json`, `m4_compose_artifacts.npz`).**
   - 2-bay room with 5 primitives (`face_A`, `face_B`, `toggle_sw` at 0.03; `push` at 0.24; `wait` at 0.00); indicator LED sits only on Bay B, starting at `(A, OFF)`. The planner receives **simulator-supplied binary push/light response bits** and deterministic `(view, sw)` transitions; the `12x12x3` RGB renderer illustrates the room (returning the commanded bay's base tile without motion/LED in stale mode) and audits `0/432` single-step setup pixel diffs (`0.000` nats IG), trapping greedy 1-step InfoGain at `0%` composition, `50.0%` exact Bayes mode acc (`0.0559` exact / `0.0568` learned MSE).
   - Across 5 independent draws (`18601–18605`; **256 training streams × 96 steps per fit**, drawn from 384 generated streams whose last 128 go unused; audited `0/0` exposure to `toggle_sw(A)->face_B` and `push_A(still)->face_B->toggle_sw`, while `toggle_sw` already at Bay B remains familiar), exact enumeration of 4-step lookahead over a learned post-state-factored (6-channel) model composes the LED check with `80–100%` path probability (mean `92%`) and beats the informed best fixed open-loop sequence (`0.02361`, `88.8%` exact Bayes acc) on **5/5 draws** (`0.02126–0.02178`, mean `0.02145`, exact Bayes decoder accuracy `88.9%` on gathered histories, near the informed adaptive optimum `0.02118`). Removing factorization (unfactored 20-cell HMM) degrades MSE to `0.03219` (5/5 worse than fixed, exact Bayes acc still `88.9%`). Flipping only the step-3 response bit reverses step 4 in `5/5` draws (`push` vs `face_B`); the `shared_power` twin stays pinned at its exact `50.0%` Bayes ceiling.
7. **Milestones 1B / 2B — Unlabelled online prior adaptation & InfoGain vs. BrierGain (`m6_prior_adapt.json`).**
   - Updating *only* $\hat{\pi}$ via EM on `M=64` unlabelled prefix boards (zero fault labels) rescues M2 `B=2` Q2 repair (`0.7000 -> 0.7571`, `+9.6 pp` normalized skill; `B=3` Q2 `0.776 -> 0.791`).
   - On Q1 working-heavy mixtures, adapted prior + Shannon `InfoGain` *worsens* MSE at `p_work = 0.5–0.8`, exposing an objective mismatch (Shannon entropy weights working-door identity equally with hardware failure, whereas 9-action Brier MSE weights failure 7× heavier). Switching to 1-step `BrierGain` closes 88–99% of the working-heavy gap and matches fixed through `p_work = 0.90` (`0.1387` vs `0.1388`), while a mismatched prefix (`0.90 -> 0.20`) honestly harms MSE by `+0.0792`.
8. **Milestone 3B — Uncropped $36\times 36$ full-board zero-label vision & one-seed channel analysis (`m3b_fullboard.json`).**
   - Drops the $12\times 12$ door crop completely: a 46,705-param `FullBoardChangeCNN` (global max+avg pooling, **800** steps, batch 128, 3 CUDA seeds, zero change labels, `q96` wait threshold; weights not saved; 2,400 pairs/rung on 42 disjoint test patterns) reaches `100.0%` (`clean`), `96.9%` (`illum`), **`100.0%`** (`noise_stale`; untouched tiles as a noise reference is an unablated hypothesis), `96.9%` (`jitter`), `96.6%` (`distractor`) and `76.3%` (`combined_ood`, `88.6%` supervised; exact $36\times 36$ equality `47.8–51.0%`).
   - Separately, for **one detector seed (seed 0)**, an **informed planner** using hard (`q90`) and 4-bin (`[q70, q90, max(q98, 0.50)]`) observation channels estimated from labelled evaluation pairs under true physical rates reduces `combined_ood` informed adaptive risk from `0.19826` to `0.16597` (informed fixed: `0.19849` to `0.16696`), widening the adaptive-over-fixed gain from `+0.00023` to `+0.00099` (`noise_stale`: `0.07938` vs `0.07951`).

## Reproduce without PyTorch

```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
.\.venv-cpu\Scripts\python.exe -m scripts.check_adaptive_diagnosis
.\.venv-cpu\Scripts\python.exe -m unittest tests.test_adaptive_diagnosis tests.test_unnamed tests.test_physical_audit tests.test_splits
```

To regenerate all milestones from scratch (M3 and M3B use CUDA `.venv\Scripts\python.exe` if available, ~42s and ~131s on RTX 3050):
```powershell
.\.venv-cpu\Scripts\python.exe -m scripts.adaptive_diagnosis_m1
.\.venv-cpu\Scripts\python.exe -m scripts.adaptive_diagnosis_m2
.\.venv-cpu\Scripts\python.exe -m scripts.adaptive_diagnosis_m3_vision
.\.venv-cpu\Scripts\python.exe -m scripts.adaptive_diagnosis_m5_recovery
.\.venv-cpu\Scripts\python.exe -m scripts.adaptive_diagnosis_m4_compose
.\.venv-cpu\Scripts\python.exe -m scripts.adaptive_diagnosis_m6_prior_adapt
.\.venv-cpu\Scripts\python.exe -m scripts.adaptive_diagnosis_m3b_fullboard
.\.venv-cpu\Scripts\python.exe -m scripts.check_adaptive_diagnosis
.\.venv-cpu\Scripts\python.exe paper/make_adaptive_diagnosis.py
.\.venv-cpu\Scripts\python.exe paper/make_compositional_diagnosis.py
```
