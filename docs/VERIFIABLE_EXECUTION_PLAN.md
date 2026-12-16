# Prospective Plan: Verifiable Execution Under Interruption (`Afterimage-VE`)

**Date:** 16 December 2026  
**Branch:** `codex/integrated-paper` (standalone research module `verifiable_exec/`, preserving all historical Afterimage evidence, locked cohorts `A–D`, reserved namespaces, and the 89-page archive `paper/main.pdf` untouched).

---

## 1. Core Scientific Question

> **Can a world model learn to execute a physical task in a way that keeps silent failures verifiable after an interruption—without being hand-coded when to inspect?**

Standard world models predict whether an action advances the task. They do not predict whether an action **destroys evidence** of whether an earlier step actually succeeded. In layered physical work (electronics assembly, lab automation, shift handoffs), rushing to close a cover or stack the next layer makes a silently jammed internal part **visually identical** to a properly seated part. If power fails, memory resets, or control hands off to another agent, no post-interruption recovery policy can resolve the buried ambiguity without costly teardown or risking a silent defect.

---

## 2. Environment: Layered Tabletop Assembly (`verifiable_exec/env.py`, `verifiable_exec/render.py`)

Each procedurally generated **Kit** is a 3-bay tabletop enclosure rendered as crisp `96×96×3` RGB frames (with `256×256` high-resolution showcase renders for figures/replays):

### Physical State (hidden during partial observability)
- **Three bays** $i \in \{0, 1, 2\}$, each with:
  - **Socket material** (visually distinct in RGB; never given as a symbolic scalar to the learner):
    - `brass` (tight tolerance, high silent-jam risk $p_{\text{jam}} = 0.32$),
    - `steel` (wide guide, low silent-jam risk $p_{\text{jam}} = 0.04$).
  - **Part status:** `empty` $\to$ `seated` (good) or `jammed` (silent failure: clip 2 px askew, subtle when installed fast, unmistakable with witness tab or tug test).
  - **Install mode:** `none`, `fast` (clip tucked; subtle visual signal under camera noise/dimness), or `witness` (orange alignment tab outward; high visual signal while uncovered).
- **Two opaque covers/shrouds** $c \in \{0, 1\}$ with **kit-specific occlusion & dependency topology** (varied procedurally across disjoint train/val/test kit families!):
  - **Flat-paired kits:** Cover $c$ hides a subset of bays; closing $c$ immediately after seating its bay avoids arm-travel overhead (`0.0` vs. `+0.35` return travel).
  - **Stacked/layered kits (crucial anti-heuristic test!):** Bay 2 mounts **on top of** Cover 0, so Cover 0 **must** be closed before Bay 2 can be installed. A naive "always leave covers for last" heuristic is physically blocked on stacked kits!
  - **Exposed bays:** Some bays have no cover on top of them, so they remain directly visible on wake-up without needing an early tug test.

### Exact Pixel-Identity Occlusion Guarantee
- When cover $c$ is `closed`, the rendered `96×96×3` RGB image of any bay $i$ hidden by $c$ is **100.00% byte-for-byte identical** whether bay $i$ is `seated` or `jammed` (asserted in unit tests!).
- Under **stale-camera interruption**, the wake-up image replays a pre-actuation frame with matched sensor noise so exact pixel equality cannot cheat.

### Actions & Real Economic Costs
| Action | Cost | Physical Effect |
|---|---:|---|
| `seat_fast(i)` | `1.00` | Seats bay $i$ fast (plus `0.35` travel if switching stations). Fails silently (`jammed`) with socket prob $p_{\text{jam}}(i)$. Subtle visual cue while uncovered. |
| `seat_witness(i)` | `1.45` | Seats bay $i$ with outward orange witness tab (same $p_{\text{jam}}(i)$). High-contrast visual cue while uncovered (readable even under camera noise/dimness). |
| `tug_test(i)` | `0.85` | Non-destructive mechanical check on uncovered bay $i$: visibly pops a jammed part into an unmistakable tilted state (and returns noisy force/visual confirmation). Useless if bay $i$ is already covered! |
| `reseat(i)` | `1.10` | Fixes a jammed uncovered bay $i$ (`jammed -> seated` with `0.95` reliability). |
| `close_cover(c)` | `0.80` | Snaps opaque shroud $c$ over its assigned bay(s). Requires covered bays to be non-empty. **Irreversibly occludes them until reopened.** |
| `reopen_cover(c)` | `2.80` | Costly teardown of shroud $c$ (plus must remove top-mounted Bay 2 first if stacked: `+1.80`). |
| `finish` | `0.00` | Declares assembly complete (all bays non-empty & required covers closed). Terminal payoff: `+12.0` if all bays `seated`, `-10.0` per shipped `jammed` bay (catastrophic defect!). |
| `escalate` | `0.00` | Safe human handoff when state is unidentifiable after interruption (payoff `+2.0`, avoids `-10.0` defect!). |

### Interruption & Memory-Wipe Protocol
- With probability $p_{\text{int}} = 0.50$ (varied across `0.0, 0.25, 0.50, 0.75, 1.0` in sweeps!), an **interruption** strikes midway through assembly (after 2–4 actions):
  - The agent's **internal memory is completely wiped**.
  - The resuming agent wakes up with ONLY:
    1. The **current noisy `96×96×3` camera snapshot** (with realistic illumination jitter + $\sigma=10$ Gaussian sensor noise; plus a held-out **stale-camera** stress arm!), and
    2. A **minimal command log** listing which actions were executed (e.g., `["seat_fast(0)", "close_cover(0)"]`), **never** whether silent jams occurred.

---

## 3. Strict Disjoint Kit Splits (Zero Leakage)

- **Train kits (`160` topologies):** Randomized bay positions, socket-material assignments, cover subsets, and flat vs. stacked dependencies.
- **Validation kits (`40` topologies):** Disjoint seeds/topologies; ALL architecture and hyperparameter decisions happen here.
- **Held-out Test kits (`60` topologies):** Completely disjoint seeds/topologies + **unseen visual shifts** (dimmer lighting, shifted camera viewpoint, and stale-camera wake-up); evaluated ONCE after freezing all models.

---

## 4. World Model & Verifiability-Aware Planner (`VAWM`) vs. Baselines

### Learned Visual World Model (trained purely from RGB interaction trajectories)
- **Visual State & Defect Estimator (`BenchVisionNet`):** Reads `96×96×3` noisy RGB frames (no symbolic coordinates or jam rates supplied!) to estimate:
  1. Per-bay observable state probabilities (`empty`, `seated`, `jammed`, `covered`), and
  2. Per-bay **socket risk prior** $\hat{p}_{\text{jam}}(i \mid I_0)$ learned purely from past seat outcomes on training kits!
- **Learned Dynamics & Counterfactual Distinguishability Model (`VAWM-Dynamics`):**
  - Predicts next visual state distribution AND estimates the **post-interruption Bayes ambiguity** $A(s')$ of any candidate state $s'$: if memory is wiped at $s'$, how distinguishable is `seated` vs. `jammed` for every bay from the observable camera image alone?
  - Crucially, `VAWM` rolls out **both the nominal branch and the silent-jam branch** inside its learned world model to score every candidate action by **Expected Net Return under Interruption** (naturally trading off step cost, travel cost, teardown cost, and silent-defect risk!).

### Six Head-to-Head Comparators (Same Kits, Same Interruptions, Same Random Seeds)
1. **`Nominal-WM`:** Exact same learned visual world model, plans assuming no interruption (`p_int = 0`) before an interruption occurs, then runs optimal learned recovery after waking up.
2. **`Recover-Only` (`LIBERO-RECOVER`-style):** Nominal fast pre-interruption execution + **exact oracle post-interruption recovery** (proves the upper bound of *any* post-hoc recovery method when pre-interruption actions already buried the evidence!).
3. **`Always-Verify` (Fixed Checklist):** Always installs every bay with `seat_witness` + `tug_test` before closing any cover.
4. **`Covers-Last` Heuristic:** Delays all covers until all bays are seated (works on flat kits, fails structurally on stacked kits).
5. **`VAWM` (Ours):** Learned visual world model planning with **Counterfactual Verifiability** (zero hand-coded inspection rules, zero supplied jam rates or cover-occlusion tables!).
6. **`Exact-Oracle` (Theoretical Ceiling):** Exact belief-space DP with true symbolic state, true jam probabilities, and true occlusion graph.

---

## 5. Primary Metrics & Honest Failure Tests

- **Primary:** Net episode return (completion reward minus action/travel/teardown costs minus defect penalties), shipped silent-defect rate (%), unnecessary-check rate on low-risk/exposed bays (%), teardown rate (%), and paired layout-clustered 95% bootstrap CIs (`N = 300` paired held-out kits × 3 seeds).
- **Controlled sweeps & failure tests:**
  1. Interruption probability sweep $p_{\text{int}} \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$ (showing honestly where `Nominal-WM` wins at $p_{\text{int}} = 0$ and where `VAWM` dominates!).
  2. Flat kits vs. Stacked kits (exposing where `Covers-Last` fails!).
  3. Clean vs. Dim/Noisy RGB vs. Stale-camera wake-up (showing where `seat_witness` beats `seat_fast`, and where stale wake-up forces safe escalation/re-probe!).
  4. Exact mathematical proof (Proposition 1) verified numerically: post-hoc recovery ceiling vs. pre-interruption verifiable planning.
