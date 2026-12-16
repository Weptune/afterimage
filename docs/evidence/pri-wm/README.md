# Post-Reset Identifiability World Models (`PRI-WM`) — Verified Evidence & Provenance Record

All results in this directory are backed by strictly disjoint procedural kit splits, frozen model checkpoints, raw evaluation JSONs, interactive replays, and PyTorch-free independent verifiers.

## 1. Exact Supervision Disclosure
- **`PRIObserverCNN` (`270,445` params, 3 seeds `5101..5103`):** Trained strictly on the 160 training kits (`50000..50159`) from uncropped noisy `96×96×3` RGB frames using simulator per-bay status (`EMPTY / SEATED / JAMMED`), cover bit, and binary empirical seat outcomes. **Zero human `UNREADABLE` labels are supplied:** the discrete 3-way check report `{SEATED, JAMMED, UNREADABLE}` emerges solely from a validation-calibrated confidence threshold (`tau_read = 0.78`).
- **`PRICheckModel` (`175,698` params, 3 seeds `5201..5203`):** Trained strictly on the 160 training kits from opening `96×96×3` RGB frames and matched counterfactual `SEATED`/`JAMMED` wake-up rollouts labeled by simulator truth (`y in {S, J}`) and scored through the frozen visual observer (`r in {S, J, U}`). **Zero defect penalties, zero rework or lock prices, zero interruption rates, and zero cover-type labels enter `PRICheckModel`.**
- **`MatchedNeuralBaseline` (`Neural-VAWM-Fixed`: `538,164` params; `Cond-Neural-VAWM` & `InRange-Neural`: `586,932` params):** Two-stage continuous neural baselines receiving the exact same frozen observer features, public legal-action mask (`lmask`), and (for conditioned variants) 6-dim runtime economics/camera/log vector.

## 2. Completed Held-Out Studies & Headline Results

| Study | Artifact(s) | Held-Out Scope | Headline Result |
|---|---|---|---|
| **Exp 1: Core Causal Reversal & 8 Zero-Shot Regimes** | `pri_wm_val.json`, `pri_wm_test.json`, 15 frozen files in `models/` | 72 unseen kits (`70000..70071`), 3 seeds × 5 trials = 1,080 eps/policy/regime | `default_cam_on`: **PRI-WM `+5.09`** vs `PRI-NoCheck +4.76` (CI `[+0.10, +0.63]`), `Cond-N +3.59` (`[+0.72, +2.39]`), `Fix-N +3.43`, `RecOnly +4.09`, `Verify&Log -0.47`, `Oracle +5.34`. Matched brass `c0_early`: **`0.8%` hides / `76.7%` reveals-fam / `51.7%` neutral / `18.3%` reveals-unfam / `75.3%` steel**. `cam_off_zerolog`: **`+2.50`** vs `Cond-N -5.22`, `Fix-N -16.99`. |
| **Exp 1B: Broad-Price Neural, Heuristics & K-Curve** | `pri_extra_baselines_val.json`, `pri_extra_baselines_test.json`, `extra_models/` | Same 72 unseen test kits, 3 seeds | `PRI-WM` **8-regime mean `+4.85`** beats `Always-Lock +4.65`, `Always-Defer +4.11`, `Always-Early +3.55`, `Cond-N +2.91`, and full-range **`InRange-Neural +2.64`** (`+5.09` vs `+3.26` default). At **`K=1` pair/kit (10s)**, `PRI-WM` hits `+4.76`, saturating at **`K=8` (`+5.10`, 46s)**. |
| **Exp 1C: 2×2 Camera-vs.-Log Factorial** | `pri_access_factorial.json` | 72 unseen kits, 2,592 paired rows | Isolates camera access from command log cleanly: `cam=on` gives **`+5.45` (`lck=0.00`)** under both `log=actions` and `log=none`; `cam=off` gives **`+2.87` (`lck=0.21`)** under both `log=actions` and `log=none`. |
| **Exp 2: Two-Cover Compositional Workbench** | `pri_2cover_val.json`, `pri_2cover_test.json`, `two_cover_models/` | 72 unseen 4-bay/2-cover kits (36 unseen opposing `(hides, reveals)` pairs) | On unseen opposing pairs: `PRI-WM-2C` **`+5.78` (`0.0%` defects, `0.00` reopens)** beats `Recover-Only-2C +1.98` and `Verify&Log-2C -4.76`, and adapts zero-shot on `cheap_lock_ood` to **`+7.10` (`2.00` locks, matching `Oracle-2C +7.10`)** vs `Cond-N-2C +5.78`. Honest boundary: learned `PRI-WM-2C` defers both covers conservatively on `default_cam_on` (`0.0%` joint opposing order vs `100.0%` oracle). |
| **Exp 3A: Hardware-Shift Disentanglement** | `pri_indicator_val.json`, `pri_indicator_test.json`, `indicator_models/` | 72 fresh test kits (`87000..87071`), 3 seeds (864 rows) | Rotation-augmented observer lifts pure flag relocation (`move_flag`) from `32.6%` (frozen) / `39.8%` (unaug) to **`100.0%`**, while simultaneous bezel+flag shift (`both`) stays at `50.0%` for both observers. |
| **Exp 3B: Online Dirichlet Check Adaptation** | `pri_online_val.json`, `pri_online_test.json` | 72 fresh test kits (`85000..85071`), 5 shifts (5,040 rows), zero weight retraining | Under localized Bay-0 grease smear (`bay0_smudge_ood`), post-shift return rises **`+1.19 → +2.79`** and defects drop **`11.1% → 6.5%`** (vs `Cond-N -1.34`, `RecOnly -0.33`), with gradual lock ramp (`0.02` ep 0–4 → `0.15` ep 12–19) and zero clean-camera cost (`+6.22` vs `+6.21`). |
| **Formal Theory Verification** | `theory_verification.json` | 72 fresh kits × 3 seeds × 8 regimes = 1,728 checks | Linear L1 regret bound holds on **`100.0%` (`1,728/1,728`)** of checks with **`97.7%`** exact optimal work-order match. |
| **Interactive Showcase Replays** | `pri_showcase_replays.json`, `pri_showcase_replays.npz`, `website/pri_wm.html` | Paired held-out test traces | Self-contained browser viewer for matched-physics reversals and camera/shift comparisons. |

## 3. Independent PyTorch-Free Verification Commands
```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
.\.venv-cpu\Scripts\python.exe -m scripts.check_pri_wm
.\.venv-cpu\Scripts\python.exe -m scripts.summarize_pri_studies
.\.venv-cpu\Scripts\python.exe -m scripts.check_pri_extensions
.\.venv-cpu\Scripts\python.exe -m unittest tests.test_pri_wm -v
```
*(Verification note: all `PRI-WM`, `Afterimage-VE`, `EPWM`, delayed-question, and split-protection checks pass cleanly without PyTorch; one historical unrelated random-weight test in the legacy archive was noted during cross-environment auditing and preserved transparently in the verification record.)*
