# Track B v2 Frozen Protocol Specification (Pre-Run Commit 2)

> **Status:** Frozen BEFORE generating any scored development outcomes on seeds `75001..75036`. Model training remains strictly PAUSED.

## 1. Canonical Digests & Seed Partitions
- **Engineering Pilot Seeds (inspected during design):** `74001..74008` (8 pairs = 16 worlds; strictly excluded from dev benchmark).
- **Frozen Development Seeds (unscored at commit time):** `75001..75036` (36 independent twin pairs = 72 worlds):
  - `informative_hidden`: 24 pairs (12 tabletop [6 localized rough patch + 6 localized crosswind patch], 12 arm [torque-threshold slipping belt]).
  - `already_visible`: 4 pairs (2 tabletop, 2 arm).
  - `ordinary_pair`: 4 pairs (2 tabletop, 2 arm).
  - `uninformative_fourth`: 4 pairs (2 tabletop, 2 arm).
- **Confirmation Partition:** `UNGENERATED (reserved seeds >= 79000)`.
- **Reserved Panels:** `0..999`, `2001..2060`, `2101..2160`, `9001..9060` (untouched).
- **V1 Inspected Dev Seeds:** `71001..72028` (strictly disjoint).
- **Public Manifest SHA-256:** Recorded in `outputs_track_b_v2/manifest_public.json`.
- **Full Private Canonical SHA-256 (specs + hidden laws + demos + attempts + noise + pools + evaluator code):** Recorded in `outputs_track_b_v2/private_eval_digest.json`.

## 2. Fairness & Anti-Shortcut Guarantees
1. Every twin pair (`Twin A`, `Twin B`) shares bit-identical `nominal_world`, `demo_actions`, `shared_attempt_action`, `actions_64`, `new_commands_32`, `goal_initial`, `goal_new`, and `noise_seed`.
2. World IDs are randomized opaque hashes; setup families are separated cleanly across `dev_split_a` and `dev_split_b` while keeping twin pairs together.
3. Public-metadata-only LOPO classifier audit achieves exact `50.0%` (`0.0` within-pair public feature difference).
4. Observations strip all non-public contact object names (`UnlistedContact`).
5. Planners interact solely with `PlannerSessionV2` enforcing the strict 5-phase sequence (`get_initial_bundle` -> `commit_3demo_forecasts` -> `reveal_shared_attempt` -> `commit_4obs_belief_update` -> `reveal_new_objective` -> `commit_action_choices`). Grading occurs separately in `PrivilegedGraderV2` with uncached cold dual-rate timing (`120/240 Hz` tabletop, `250/500 Hz` arm).

## 3. Pre-Registered Comparison Rules & Power Assessment
- **Primary metric:** Dual-rate verified first-choice success on `actions_64` and `new_commands_32` separately, across all worlds and dual-rate-feasible subsets.
- **Required rivals (no neural training):**
  1. `keep_3demo_fit` (fits demos 1..3, commits forecasts, ignores 4th observation)
  2. `refit_4obs` (extended analytical refit on all 4 observations)
  3. `refit_4obs_plus_local` (4-obs refit + Gaussian action-similarity local residual correction)
  4. `overlap_or_regime_correction` (non-neural spatial trajectory-overlap / torque-regime weighted correction)
  5. `privileged_true_physics` (diagnostic upper bound only)
- **Evidence controls:** `right_evidence`, `twin_swapped_evidence` (exact same geometry & commands, swapped Twin A <-> Twin B!), `duplicated_evidence` (4x demo_0), `absent_evidence`, and separately labeled `changed_geometry_swap`.
- **Statistical aggregation:** Paired 95% bootstrap CIs (2,000 draws) aggregated strictly at the **twin-pair level** (`N = 24` informative pairs).
- **Power honesty:** From the 8-pair engineering pilot (`mean_evidence_decision_gap_64 = +50.0 pp`, `s_delta = 0.25`), `N = 24` informative pairs gives ~80% power for large effects (`>= 15 pp`, required ~22 pairs) but is **underpowered** for small `+5 pp` effects (would require ~196 pairs). Any inconclusive CI will be reported transparently.
- **Future training gate (if later authorized):** `>= +5 pp` dual-rate verified first-choice gain over the strongest matched non-neural rival on `informative_hidden`, positive paired twin-pair lower 95% CI, and `<= 2 pp` harm on `ordinary_pair` controls.
