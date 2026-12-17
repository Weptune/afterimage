# Phase 1A Evidence — Opportunity Diagnostics, Deployable Matched Evaluation & Sample Complexity

- **Branch:** `exp/selective-personalization-p0`
- **Scope:** Phase 1A ONLY (no Phase 1B / U-Net / JEPA / 3DGS / foundation-model integration).
- **Dataset:** 60 disjoint fresh opposite-hemisphere scenes (`600000..600059`), 64 fresh paired calibration probes (`610000..610063`), 13 development inspectors (`9` natural same-sensor across `EfficientNet-B0`, `ConvNeXt-Tiny`, `ResNet-34` × 3 seeds; `4` controlled cross-modality across `ctrl_profile_effnet` × 2 and `ctrl_ldr_convnext` × 2).
- **Evaluation Discipline:** All 5 Foundation Repairs enforced (`add_stateless_sensor_noise` independent streams for `"select"`, `"eval"`, `"confirm"`; exact axis-aligned feasibility `margin = 0.026 m` — **12,480/12,480 = 100% feasible**; centralized `π`-normalized pricing; full per-seed raw action records preserved; zero privileged test-inspector access in deployable policies).
- **Compute & Memory:** `3,682.4s` total on RTX 3050 Laptop GPU; peak PyTorch CUDA allocator memory **`623.9 MiB`** (not total GPU utilization from `nvidia-smi`).
- **PyTorch-Free Verification:** `.\.venv-cpu\Scripts\python.exe scripts/check_phase1a.py` passes all 4 checks (`manifest_phase1a.json` code & output SHA-256 locks, `12,480` raw deployable rows, `672` deployable metrics, `376` privileged ladder / convergence / correlation metrics).

## Key Verified Results

### 1. Privileged Opportunity-Ceiling Diagnostics (`R_sel = 16`, independent `R_eval = 16`, 24-action structured library)
| Cohort | Always-Escalate | Clean-Front | Two-View (or-read) | `U` (shared) | `V` (`U`+veto) | `G` (reselect+veto) | `B2` (2-menu+veto) | `B3` (3-menu+veto) | `P` (full pers.) | `G - P` [95% CI] | `B2 - P` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Natural-9** | $2.600 | $5.238 | $7.525 | $2.110 | $1.994 | $1.882 | $1.778 | $1.757 | $1.757 | **+$0.125** [+$0.095, +$0.161] | +$0.022 [+$0.010, +$0.036] |
| Natural excl. ResNet-34 (6) | $2.600 | $5.391 | $7.681 | $2.207 | $2.102 | $1.979 | $1.904 | $1.901 | $1.904 | +$0.075 [+$0.048, +$0.106] | +$0.001 [-$0.011, +$0.013] |
| **Cross-Modality-4** | $2.600 | $5.649 | $7.689 | $2.378 | $2.260 | $2.076 | $1.927 | $1.931 | $1.931 | **+$0.145** [+$0.093, +$0.196] | -$0.004 [-$0.027, +$0.016] |
| **Pooled-13** | $2.600 | $5.365 | $7.576 | $2.395 | $2.223 | $2.009 | $1.884 | $1.830 | $1.810 | **+$0.199** [+$0.166, +$0.230] | +$0.074 [+$0.053, +$0.094] |

- **`R_sel = 1` Paradox Explained:** At `R_sel = 1`, Natural-9 reproduces the winner's curse (`P = $2.217` loses to `G = $1.979`, optimism `+$0.755`). At `R_sel = 16`, optimism drops to `+$0.026` and `P` beats `G` by `+$0.125`.
- **Convergence Audit (`R = 16 / 64 / 128`, 15 scenes × 24 actions × 5 family-s1 inspectors):** Mean cohort bias `-$0.0058`; per-action MAE `R=16 vs R=128 = $0.1903` (`p95 = $0.7969`), `R=64 vs R=128 = $0.0646`.
- **Natural-9 Error Correlation:** Mean off-diagonal false-rework correlation `r = 0.496` (`intra-arch = 0.716`, `cross-arch = 0.423`; missed-jam `r = 0.597`) → effective independent count **`N_eff = 1.81`** (not 9.0).

### 2. Deployable Matched Evaluation (Zero Privileged Test Access, `K = 0` vs `K = 16`)
- **Natural-9:** `Rich-CEM (K=16)` achieves `$2.321` raw / **`$2.385` N=100 amortized** (`0.10%` shipped defects, `33.7%` cov) vs `Universal-CEM (K=0)` `$2.511` (`0.13%` defects, `80.0%` cov) — raw saving `+$0.190` CI `[+$0.058, +$0.317]`, net N=100 saving `+$0.126` (knife-edge CI `[-$0.006, +$0.253]`), losing at `N=10` (`$2.961`). On `nat_resnet34`, `Universal-CEM ($1.732)` beats `Rich-CEM ($1.976)` by `+$0.244`; on `natural_excl_resnet34_6`, `Rich-CEM ($2.494)` beats `Universal-CEM ($2.901)` by `+$0.407` largely via selective escalation (`16.4%` coverage).
- **Controlled Cross-Modality-4:** **No deployable `K=16` method beats `Always-Escalate ($2.600)` after N=100 probe amortization** (`Rich-24 = $2.608`, `Rich-Laplace-CEM = $2.626`, `Rich-CEM = $2.658`, `Surr-CEM 3s = $2.709`).
- **Nested Search-Budget Isolation (`B = 4..48` → `288` CEM):** On Natural-9, Adaptive CEM genuinely improves realized cost (`$2.534 → $2.321`, conservative optimism `-$0.157`). On Cross-Modality-4, Adaptive CEM exploits model error (`$2.545 → $2.594`, optimism `+$0.133`, shipped defects `0.27% → 1.03%`), which `Rich-Laplace-CEM` cures (`$2.562`, `0.04%` defects, optimism `-$0.017`).

### 3. Sample Complexity (`K ∈ {0, 2, 4, 8, 16, 32, 64}`)
- Even at `K = 64` paired probes (`128` labeled inspections, `$25.60`), the 12-dim physics logistic model plateaus at `26.5%` / `28.3%` Top-1 accuracy (`31.9%` / `31.7%` within `$0.10`) and **`$0.703` (Natural-9) / `$0.743` (Cross-Mod-4)** downstream decision regret — proving a severe **representation / model-misspecification floor**, not merely a small-`K` calibration bottleneck.

## Artifacts
- `phase1a_summary.json` — Complete aggregated tables & CIs.
- `phase1a_deploy_rows.json` — All 12,480 raw per-seed deployable episode records.
- `phase1a_privileged_cache.npz` — Exact stateless `R_sel=16`, `R_eval=16`, `R_conv=128` report caches.
- `manifest_phase1a.json` — LF-normalized code & raw output SHA-256 locks.
- `fig_p1a_1_opportunity_and_corr.png`, `fig_p1a_2_deployable_and_search.png`, `fig_p1a_3_sample_complexity.png` — Decision figures.
