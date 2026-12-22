# Gate C Report: Choosing the Revealing Action (Task 3) and Editor Panel (Task 6)

**Verdict: PARTIAL / HONEST STOP AT GATE C.** Task 6 (the `"What could be hidden here?"` editor panel, `/api/hidden` loopback server, hidden-tether demo, and Playwright + regression tests) is complete and passes every check. On Task 3, all three active selectors (`eig_cem`, `goal_aware_cem`, `dad_learned`) run well under 2.0 s per world, and `eig_cem` edges out `new_ground` on the 24 consequential mechanism worlds (`29.2%` vs `20.8%`, `+8.3 pp`, 95% CI `[-8.33, +25.0]`), **but no active selector achieved a statistically clear win over the cheap simple rules (`new_ground` on unfiltered worlds and `hardest` bidirectional sweep on consequential worlds).** Per the work order ("The third is the dangerous one. It is cheap and may be enough. If it is, say so plainly and ship it"), we stop here before Task 4 and Task 5 and lay out the exact numbers and root causes for your decision.

---

## 1. What Was Built and Verified

### Task 3: Active Revealing-Action Selectors and Baselines
All selectors live in `sandbox/mujoco_native/hidden/active_test.py` and `sandbox/mujoco_native/hidden/dad_policy.py` and share the exact same Clip 1 recording, the exact same real-physics belief updater (`build_belief_after_clips`), and the exact same planner and ground-truth verifier (`plan_and_verify_from_belief`):

1. **Three simple rules to beat:**
   - `random`: uniform allowed 6-segment motor sequence (`0 ms`).
   - `hardest`: maximum-amplitude bidirectional bang-bang push (full push one way for the first half, full reverse for the second half; `0 ms`).
   - `new_ground` (the dangerous rule): continuous CEM on public `m_fit` maximizing joint and body excursion outside Clip 1's visited range (`34 ms` median).
2. **Step 1 (`eig_cem`, no learning):** continuous CEM (`16` candidates x `3` rounds in batched C `mujoco.rollout`) maximizing noise-normalized Expected Information Gain across surviving explanations (`428 ms` median).
3. **Step 2 (`goal_aware_cem`, goal-aware):** evaluates surviving explanations on the nominal goal plan, weights pairwise disagreements by goal-success flips and loss gaps, seeds CEM from the goal recipe, and optimizes continuous actions (`496 ms` median).
4. **Step 3 (`dad_learned`, learned contrastive policy/critic):** variable-actuator Set-Transformer (`289,735` params, checkpoint `sandbox/mujoco_native/hidden/_checkpoints/dad_v1.pt`) trained strictly on `TRAIN_STD_MACHINES` + procedural training seeds (`120` train / `30` val worlds, `90.41%` validation top-4 EIG capture) to score 64 candidates in one ~4 ms GPU pass and verify only the top 4 in C (`133 ms` median, `3.7x` faster than `goal_aware_cem`).

### Task 6: Editor Integration (`What could be hidden here?`)
- **Backend loopback:** `sandbox/mujoco_native/hidden/editor_worker.py` (persistent JSON-lines MuJoCo worker) + `sandbox/hidden-server.mjs` (mirrors `sandbox/screen-server.mjs` localhost/origin/`x-afterimage: hidden` guard returning `403` otherwise) wired into `sandbox/serve.mjs` at `/api/hidden`.
- **Frontend UI:** `sandbox/src/hidden-panel.js`, `sandbox/src/hidden.css`, minimal hooks in `sandbox/src/index.html`, `sandbox/src/main.js`, `sandbox/build.mjs`.
- **Hidden-tether demo:** Gentle Clip 1 push produces bit-exact `0.000000 m` identical trajectories in both `Hidden tether` and `No tether` worlds. Five surviving explanations appear with calibrated probabilities and distinct colored 3D `Line2` predicted paths. Clicking **Run suggested test** runs the live Task 3 goal-aware EIG test action, fades the 4 ruled-out 3D paths and cards, raises the true explanation to `100.0%`, and updates the goal plan (in the tether world: naive `3.5 N` push that failed at `x = 0.42 m` updates to `12.8 N` verified `Goal met` at `x = 1.36 m`; in the free world: confirms `Nothing hidden` and verifies `Goal met` with the original `3.5 N` push).
- **Screenshots:** `docs/evidence/afterimage-hidden-mechanisms/editor_hidden_before.png` and `editor_hidden_after.png`.

---

## 2. Gate C Experimental Results (`docs/evidence/afterimage-hidden-mechanisms/gate_c_eval.json`)

Evaluated across two disjoint development panels (standard + procedural machines, layered mass/gravity/friction shifts, 0.3% mass-fit noise, public non-leaking goals):

### Panel A: Unfiltered Mixed Dev Panel (48 worlds: 12 clean + 30 discrete mechanisms + 6 smooth-only shifts)

| Arm | All 48 worlds | Delta vs `new_ground` (95% CI) | Discrete fx (30) | Clean (12) | Median choose time | Mean revealed diff |
|---|---:|---|---:|---:|---:|---:|
| `no_test` (Clip 1 only) | 33/48 (68.8%) | +0.0 pp [-8.33, +8.33] | 19/30 (63.3%) | 9/12 (75.0%) | 0.000 s | 0.0000 m |
| `random` | 31/48 (64.6%) | -4.2 pp [-10.42, 0.00] | 18/30 (60.0%) | 9/12 (75.0%) | 0.000 s | 0.0229 m |
| `hardest` (bidirectional) | 29/48 (60.4%) | -8.3 pp [-16.67, -2.08] | 16/30 (53.3%) | 9/12 (75.0%) | 0.000 s | 0.0229 m |
| **`new_ground`** | **33/48 (68.8%)** | **0.0 pp** | **20/30 (66.7%)** | **9/12 (75.0%)** | **0.034 s** | **0.0246 m** |
| `eig_cem` (Step 1) | 33/48 (68.8%) | +0.0 pp [-10.42, +10.42] | 20/30 (66.7%) | 9/12 (75.0%) | 0.428 s | 0.0204 m |
| `goal_aware_cem` (Step 2) | 31/48 (64.6%) | -4.2 pp [-12.50, +4.17] | 19/30 (63.3%) | 9/12 (75.0%) | 0.496 s | 0.0163 m |
| `dad_learned` (Step 3) | 31/48 (64.6%) | -4.2 pp [-14.58, +6.25] | 18/30 (60.0%) | 9/12 (75.0%) | 0.133 s | 0.0248 m |
| `informed` (oracle) | 36/48 (75.0%) | +6.2 pp [-4.17, +16.67] | 22/30 (73.3%) | 9/12 (75.0%) | 0.000 s | 0.0000 m |

### Panel B: Consequential Mechanism Dev Panel (24 worlds where `no_test = 0/24` and `informed = 24/24`, plus 12 clean controls = 36 worlds)

| Arm | All 36 Panel B | Consequential 24 | Delta vs `new_ground` on 24 (95% CI) | Discrete fx (12) | Smooth-only (12) | Clean (12) | Mean revealed diff (24) |
|---|---:|---:|---|---:|---:|---:|---:|
| `no_test` | 10/36 (27.8%) | 0/24 (0.0%) | -20.8 pp [-37.50, -4.17] | 0/12 (0.0%) | 0/12 (0.0%) | 10/12 (83.3%) | 0.0000 m |
| `random` | 16/36 (44.4%) | 6/24 (25.0%) | +4.2 pp [-12.50, +20.83] | 5/12 (41.7%) | 1/12 (8.3%) | 10/12 (83.3%) | 0.0578 m |
| **`hardest`** | **18/36 (50.0%)** | **9/24 (37.5%)** | **+16.7 pp [0.00, +37.50]** | **6/12 (50.0%)** | **3/12 (25.0%)** | 9/12 (75.0%) | 0.0584 m |
| `new_ground` | 15/36 (41.7%) | 5/24 (20.8%) | 0.0 pp | 4/12 (33.3%) | 1/12 (8.3%) | 10/12 (83.3%) | 0.0703 m |
| `eig_cem` (Step 1) | 16/36 (44.4%) | 7/24 (29.2%) | +8.3 pp [-8.33, +25.00] | 4/12 (33.3%) | 3/12 (25.0%) | 9/12 (75.0%) | **0.0751 m** |
| `goal_aware_cem` (Step 2) | 14/36 (38.9%) | 5/24 (20.8%) | +0.0 pp [-12.50, +12.50] | 5/12 (41.7%) | 0/12 (0.0%) | 9/12 (75.0%) | 0.0637 m |
| `dad_learned` (Step 3) | 15/36 (41.7%) | 5/24 (20.8%) | +0.0 pp [-12.50, +12.50] | 5/12 (41.7%) | 0/12 (0.0%) | 10/12 (83.3%) | 0.0567 m |
| `informed` (oracle) | 34/36 (94.4%) | 24/24 (100.0%) | +79.2 pp [+62.50, +95.83] | 12/12 (100.0%) | 12/12 (100.0%) | 10/12 (83.3%) | 0.0000 m |

Overview chart: `docs/evidence/afterimage-hidden-mechanisms/gate_c_overview.png`.

---

## 3. Honest Diagnosis: Why Active EIG Did Not Clearly Beat `new_ground` / `hardest`

1. **The downstream bottleneck is Clip 2 mechanism recovery, not triggering the mechanism.** On the 12 discrete consequential mechanisms in Panel B, every test rule produced a massive `9.4 cm` to `11.5 cm` physical separation (`new_ground` `0.1153 m`, `hardest` `0.1081 m`, `eig_cem` `0.1072 m`, `dad_learned` `0.1009 m`, `goal_aware_cem` `0.0944 m`). Yet the shared Clip 2 belief updater (`build_belief_after_clips`) plus `budget=49` planner converted only `33%` to `50%` of those into solved goals.
2. **Smooth-only shifts (`12/24` of Panel B) are outside Gate B's discrete mechanism search.** Gate B SBI and `refine_top_hypotheses` search over discrete compositional terms (`pull`, `push`, `resist`, `field`), assuming `fast_fit` already handled mass/gravity/friction. On worlds where `sample_effect_set(..., allow_smooth=True)` drew a large unmodeled smooth shift, all discrete-term methods struggled (`0/12` to `3/12`).
3. **`new_ground` (34 ms) is legitimately strong and safe on general worlds.** On Panel A (48 unfiltered worlds), `new_ground` matched `eig_cem` (`33/48` vs `33/48`) at `12x` lower wall time (`34 ms` vs `428 ms`) and beat `hardest` (`29/48`, `-8.3 pp`, CI `[-16.67, -2.08]`), because `hardest` causes unstable rollouts and false mechanism fits on some non-consequential worlds.
4. **Why `goal_aware_cem` lagged slightly behind `eig_cem`:** seeding CEM around the nominal clean-world goal action kept candidates at lower force amplitudes (`rev = 0.0163 m` on Panel A vs `0.0204 m` for `eig_cem` and `0.0246 m` for `new_ground`), which sometimes failed to push decisively past dormant thresholds.
5. **Where active EIG shines:** In targeted ambiguous scenarios where specific surviving hypotheses disagree sharply (such as the hidden-tether demo in the editor, or discrete directional conflicts on Panel B where `goal_aware_cem` and `dad_learned` solved `5/12` vs `new_ground`'s `4/12`), EIG directly separates competing predictions and produces human-readable divergent trajectories.

---

## 4. Verification Status and Exact Reproduction Commands

All automated tests pass with zero regressions:
- **Python Gate A, B, C suites:**
  ```powershell
  $env:OMP_NUM_THREADS="1"
  Set-Location .\sandbox\mujoco_native
  ..\..\.venv\Scripts\python.exe -m unittest hidden.test_gate_a hidden.test_gate_b hidden.test_gate_c -v
  ```
- **Sandbox build, new Playwright hidden-panel test, and existing sandbox tests:**
  ```powershell
  Set-Location .\sandbox
  npm run build
  node hidden.test.mjs
  node test.mjs
  node scene.test.mjs
  node physics.test.mjs
  node mechanisms.test.mjs
  ```
- **Reproduce DAD training, Gate C benchmark, and overview figure:**
  ```powershell
  $env:OMP_NUM_THREADS="1"
  Set-Location .\sandbox\mujoco_native
  ..\..\.venv\Scripts\python.exe -m hidden.dad_policy --worlds 180 --epochs 30
  ..\..\.venv\Scripts\python.exe -m hidden.eval_gate_c
  ..\..\.venv\Scripts\python.exe -m hidden.make_gate_c_figure
  ```

---

## 5. Options for Your Decision Before Task 4 / Task 5

1. **Option 1 (Ship `new_ground` as default fast selector + keep `eig_cem` for visual hypothesis separation, proceed directly to Task 4 & Task 5):** Accept the honest Gate C result that `new_ground` (`34 ms`) is cheap and competitive as the general default, keep `eig_cem` / `goal_aware_cem` available in the editor where divergent hypothesis paths are shown, and move straight to Task 4 (multi-hypothesis cautious planning + `"not sure, test this first"` abstention) and Task 5 (locked unseen-machine evaluation).
2. **Option 2 (Improve Clip 2 mechanism recovery + re-test Task 3 before Task 4):** Close the `33%-50%` vs `100%` oracle gap on Panel B first (add joint `fast_fit` + discrete term recovery on `[Clip 1, Clip 2]`, plus bidirectional high-excursion seeds inside `eig_cem` / `goal_aware_cem`), then re-run Gate C on discrete-mechanism worlds to test whether active EIG clearly beats `new_ground` once recovery stops masking the gain.
