# Phase 1A.5 Evidence — Bounded Diagnostic Before Phase 1B

- **Branch:** `exp/selective-personalization-p0`
- **Scope:** Bounded Phase 1A.5 diagnostic ONLY (all Phase 0 and Phase 1A evidence preserved completely untouched; no Phase 1B model training started).
- **Compute & Memory:** `1,467.9s` (`24.5 min`) on RTX 3050; peak PyTorch CUDA allocator **`615.0 MiB`** (distinct from total GPU utilization).
- **PyTorch-Free Independent Verification:** `.\.venv-cpu\Scripts\python.exe scripts/check_phase1a5.py` passes **4/4 checks** (SHA-256 code & output locks, 5 unique families disjoint `64 vs 64` convergence, `0` pre-error cost-dominated actions across `60 × 36 = 2,160` layouts + 48 ladder/Two-View checks, Universal-CEM & metadata alignment).

## Key Verified Findings

### 1. Module 1 — Repaired 5-Family Disjoint Convergence Supplement
- Explicit 5 unique families (`nat_efficientnet_b0_s1`, `nat_convnext_tiny_s1`, `nat_resnet34_s1`, `ctrl_profile_effnet_s1`, `ctrl_ldr_convnext_s1`).
- Disjoint `64A vs 64B` per-action MAE = **`$0.0932`** (`p95 = $0.4688`, mean diff `-$0.0073`); independent `R=16 vs R=64B` MAE = **`$0.1410`** (`mean diff = -$0.0058`).
- Ladder preserved identically in both directions:
  - `64A → 64B`: `U=$2.279 → V=$1.910 → G=$1.830 → B2=$1.639 → P=$1.551`
  - `64B → 64A`: `U=$2.259 → V=$1.932 → G=$1.827 → B2=$1.643 → P=$1.560`

### 2. Module 2 — Expanded Economically Viable 36-Action Library (`0%` Pre-Error Dominated; `R_sel=8, R_eval=8`)
- Median motion cost `$0.753`, p90 `$1.326`, max `$2.085` (0 / 2,160 pre-error dominated).
- Competitive Two-View pre-error cost: `Yaw-Only = $0.851`, `Compact-Clear = $1.348` — yet blind fixed Two-View still scores `$3.91–$4.24` due to `60–84%` false rework and `2.2–7.0%` shipped defects.
- **Natural-9:** `U=$1.648 → V=$1.469 → G=$1.437 → Scene-B2=$1.257 → P=$1.169` (**`G − P = +$0.267`** [+$0.220, +$0.315], **`SceneB2 − P = +$0.088`** [+$0.057, +$0.121]; `FixedTemplate-B2=$1.795`, `TrainMenu-B2=$1.810` lose by `+$0.537` / `+$0.553` to `Scene-B2`).
- **Natural excl. ResNet-34 (6):** `G=$1.599 → Scene-B2=$1.411 → P=$1.365` (**`G − P = +$0.234`** [+$0.173, +$0.297]).
- **Cross-Modality-4:** `U=$2.050 → V=$1.871 → G=$1.696 → Scene-B2=$1.341 → P=$1.311` (**`G − P = +$0.385`** [+$0.292, +$0.480], `SceneB2 − P = +$0.030` [-$0.025, +$0.081]).

### 3. Module 3 — Prospective Personalization Decomposition (`K = 16`, 5-Draw Mean, `deploy_mixed` Probes)
- **Natural-9:** `Always-Escalate=$2.600`, `Univ-CEM=$2.431`, `1-Bit TrustGate=$2.389`, `Scene-Veto=$2.411`, **`Hybrid=$2.342`**, `Train-B2=$2.360`, `Full-36 Point=$2.386`. 4-way decomposition (`Univ − Full-36 = +$0.109` raw): `+$0.094` veto + `+$0.060` recovery + **`-$0.044` both-inspect** (CI `[-$0.146, +$0.054]`). Deployment-distribution probes beat broad probes by `-$0.084` to `-$0.117/scene`.
- **Cross-Modality-4:** `Always-Escalate=$2.600`, `Univ-CEM=$2.816`, `1-Bit TrustGate=$2.617`, `Scene-Veto=$2.568`, `Hybrid=$2.655`, **`Train-B2=$2.338`** (`0.49%` defects), `Full-36 Point=$2.475`. 4-way decomposition (`Univ − Full-36 = +$0.405` raw): `+$0.227` veto + `-$0.002` recovery + **`+$0.180` both-inspect** (CI `[+$0.013, +$0.354]` strictly > 0!).

### 4. Module 4 — Representation & Probe-Distribution Bottleneck (`M1..M5`, `K = 16`, `deploy_mixed`)
- **Gate 2 (Privileged Frozen Visual Embeddings `M4`) FAILED decisively on both cohorts and both non-overlapping backbones (`ResNet-18` & `ShuffleNetV2`):**
  - Natural-9 `N=100`: `M1=$2.386` vs `M2=$2.543`, `M4-R18+Phys=$2.738`, `M4-Shuf+Phys=$2.697`, `M4-PCA16+Phys=$2.429` (slightly lower Brier `0.1380` vs `0.1565`, still worse decision cost), `M5 Latent WM=$2.676` (`R² = -0.2856` on unseen opposite hemisphere!).
  - Cross-Modality-4 `N=100`: `M1=$2.475`, `M4-R18+Phys=$2.551`, `M4-Shuf+Phys=$2.649`, **`M3a Prototype-Linear=$2.167`** (`$2.103` raw, Brier `0.1071`, `ρ = 0.579`, `both_inspect = +$0.649`, beating `TrustGate` by `+$0.450` and `M1` by `+$0.308`!).

## Artifacts
- `phase1a5_summary.json`, `phase1a5_meta.json`, `phase1a5_cache.npz`, `manifest_phase1a5.json`
- `fig_p1a5_1_viable_opportunity.png`, `fig_p1a5_2_decomp_and_trust.png`, `fig_p1a5_3_representation_diagnostic.png`
