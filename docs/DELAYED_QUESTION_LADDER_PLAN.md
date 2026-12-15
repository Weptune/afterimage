# Prospective Development Plan: Delayed-Question Diagnostics under Noisy Full-Board RGB and Unfamiliar Controls

**Date:** 15 December 2026  
**Branch:** `codex/integrated-paper` (descendant of `a50a0ee`)  
**Status:** Prospective internal development plan committed **before** running any new visual training, calibration, or evaluation outcomes.  
**Protected data boundary:** All historical locked cohorts (`A`, `B`, `C`, `D`) and all reserved split namespaces in `afterimage/splits.py` (including four-door `190,000,000–190,999,999`) remain untouched.

---

## 1. Scientific Question

When an agent has an unreliable camera, unfamiliar opaque button controls, and a small check budget—and learns **which question it must answer only after spending its budget**—can adaptive evidence gathering still beat the strongest fixed schedule at equal budget and calibration access? When performance degrades, can a four-rung experimental ladder isolate how much loss comes from **vision**, **mapping uncertainty**, **calibration cost**, or **unidentifiable faults**?

---

## 2. Strict Split & Zero-Leakage Protocol

We reuse only development board pools with verified 0-overlap partitioning:

| Role | Source | Size | Sign-pattern / board disjointness | Allowed use |
|---|---|---:|---|---|
| **Visual training** | `docs/evidence/visual-diagnostic/joint-training.npz[:6144]` | 6,144 boards | 0 board overlap with calibration & test | Train `FullBoardChangeCNN` weights (3 seeds PU + 3 seeds supervised) |
| **Visual calibration** | `docs/evidence/visual-diagnostic/joint-training.npz[6144:]` | 2,048 boards | 0 board overlap with train & test | Freeze `q96` hard threshold, 4-bin quantile edges, alignment-$L_1$ threshold, and calibrated hard (2-bin) & soft (4-bin) emission channels |
| **Held-out evaluation** | `docs/evidence/physical-audit/boards.npz` | 2,048 boards | **42 completely disjoint sign patches** (0/42 sign-patch overlap & 0/2,048 board overlap with train/cal) | Held-out evaluation ONLY. Zero contact during training, threshold selection, or channel calibration |

Separate independent RNG streams (`np.random.SeedSequence` children) govern: (1) visual training, (2) visual calibration, (3) episode hidden state `(hw, target)`, (4) hidden control permutation, (5) sensor rendering noise, (6) calibration prefix observations, and (7) outcome potentials.

---

## 3. Question Definitions & Readout Contract (Identical Across All Competing Policies)

Hidden physical state crosses hardware $h \in \{\text{working}, \text{stalled}, \text{stale}\}$ (prior $0.50, 0.25, 0.25$) with jammed candidate target $y \in \{0, 1\}$ (independent prior $0.50, 0.50$). After spending check budget $B \in \{2, 3\}$ (preceded by calibration budget $C$ when controls are opaque), internal belief state is **frozen** and forked into identical copies to answer one question revealed only afterward (no extra observations):

1. **Q1 (Forecast):** Predict the probability vector that each available physical control produces a **noise-free physical visible-change event** (defined independently of rendering noise). Scored by Brier MSE. Under opaque controls, Q1 queries button IDs $u \in \{0,1,2,3\}$.
2. **Q2 (Repair or defer):** Choose `repair door 0` (payoff $+1.0$ iff $y=0$), `repair door 1` (payoff $+1.0$ iff $y=1$), or `defer` (payoff $+0.70$). Report **raw Q2 payoff**, **correct / wrong / defer rates**, AND **net Q2 reward after subtracting ALL calibration and diagnostic check fees**.
3. **Q3 (Counterfactual post-restoration):** If motor power were restored right now (`stalled → working`, `stale` camera unchanged), predict whether pushing a free excluded panel visibly slides ($0.80$ if live camera, $0.00$ if stale). Scored by **Brier MSE** and **live-camera accuracy** ($p_{\text{alive}} \ge 0.5$).
4. **Delayed-mixture score:** Uniform mean of normalized skill across `(Q1, Q2, Q3)` scaled from zero-check baseline (`0%`) to single-question clean Bellman optimum (`100%`), always reported alongside every raw metric and fee.

---

## 4. Experimental Ladder (Rungs 0–3, plus Rung 4 Literal Stale-Frame Check)

| Rung | Observations at decision time | Controls & Mapping | What it isolates |
|---|---|---|---|
| **Rung 0** | Exact binary outcomes | Known mapping (`Cand0, Cand1, Excl, Flash`) | Exact 6-state reproduction of `m2_delayed_question.json` + net fees + independent schedule replay |
| **Rung 1** | Uncropped `36×36×3` full-board RGB (`clean`, `noise_stale`, `jitter_illum`, held-out `combined_ood` `4×4` occluder) | Known mapping | Pure vision loss; literal stale frames (replayed clean frame + fresh matched sensor noise); zero-label `FullBoardChangeCNN-PU` (3 seeds) vs supervised CNN vs aligned-$L_1$ vs exact pixel eq; frozen calibration-split hard (2-bin) vs soft (4-bin) channels; acted-unchanged vs wait-nuisance shortcut audit |
| **Rung 2** | Exact binary outcomes | Opaque button IDs $u \in \{0,1,2,3\}$ drawn from **8 completely held-out permutations** of `{Cand0, Cand1, Excl, Flash}` (planner prior uniform over all 24 permutations!) | Pure mapping uncertainty & calibration price. **Primary:** equal-price buttons (`0.05` each, zero price leakage). **Secondary:** standard prices (`0.24/0.03`, disclosing `Flash` leakage). Regimes: `known_map`, `zero_cal`, `sandbox_cal` ($C\in\{4,8\}$), `faulty_room_cal` ($C=4$), `wrong_map`, `remap_after_cal` |
| **Rung 3** | Uncropped `36×36×3` noisy RGB + **frozen calibration-split** hard & 4-bin soft channels (3 seeds) | Opaque held-out button IDs (`equal-price`) | Full combined uncertainty: locates vision vs mapping vs interaction loss across shifts; includes matched-history RGB trace and concrete failure case |
| **Rung 4** | Literal rendered 2-bay room (`12×12×3` tiles) with **frozen opening-frame stale camera + fresh noise** vs base-tile stale camera | 5 mundane primitives (`face_A, face_B, toggle_sw, push, wait`) | Audits whether turning the camera under a literal frozen camera immediately leaks staleness, and compares inferred vs supplied `(view, sw)` context |

---

## 5. Competing Policies (Matched Budget, Calibration Access & Fees)

On every primary comparison (`B = 2` and `B = 3`), all policies receive identical calibration traces (when applicable), identical observations for the actions they choose, and pay identical fees:
1. **Adaptive delayed-mixture planner** (exact joint belief over 6 states in Rungs 0–1, or 144 `(hw, target, perm)` states in Rungs 2–3, maximizing expected delayed-mixture utility with exact lookahead / value-of-information).
2. **Strongest fixed schedule** at matched budget $B$ and matched calibration access (evaluated over all candidate fixed schedules; unconditional fixed AND calibration-conditioned fixed reported separately).
3. **Independent schedule replay** (replaying the adaptive policy's action sequence from an independent episode to isolate answer-dependent branching).
4. **Good hand-written rule** (domain heuristic adapted to calibration posterior).
5. **History-blind controller** (zero memory across diagnostic checks).
6. **Wrong-map baseline & post-calibration remap control** (Rungs 2–3).
7. **Question-told-in-advance references** (`Q1-opt`, `Q2-opt`, `Q3-opt`) under the SAME noisy channel and hidden mapping.
8. **Informed clean-signal / true-map upper references** (explicitly labelled as oracle bounds).

---

## 6. Prospective Failure Modes & Acceptance Criteria

- **Failure cases we explicitly expect and will report:**
  1. Held-out `combined_ood` (`4×4` occluder) degrades vision enough that frozen calibration-split channels lose substantial margin vs clean/noisy-stale—we will test honestly whether 4-bin calibration-split soft channels still beat hard-binary without any test-label leakage!
  2. Under `faulty_room_cal` when the room has a `stale_camera`, all 4 opaque buttons stay silent (`0`), leaving the permutation **unidentifiable** (posterior entropy $\approx \log 24$, Q2 defers).
  3. Under `remap_after_cal` and `wrong_map`, calibration actively misleads the policy.
  4. Under Rung 4's literal frozen-opening-frame stale camera, turning from Bay A to Bay B changes the image in live modes while freezing Bay A in stale mode—making camera turning itself a 1-step stale-camera detector (breaking the old 0-IG property unless the two bays share identical base appearance!).
- **Statistical discipline:** Paired comparisons on shared episodes/layouts using 2,000-resample paired bootstrap 95% intervals over independent episodes (never treating time steps or forked questions as independent).
- **Deliverables:** All artifacts archived in `docs/evidence/delayed-question-ladder/` (manifests, split audit, detector checkpoints & calibration tables, JSON results, raw RGB figure traces, NumPy-only verifier `scripts/check_delayed_question_ladder.py`, unit tests `tests/test_delayed_question_ladder.py`, publication figures, and integration into `paper/main.tex` → `paper/main.pdf`).
