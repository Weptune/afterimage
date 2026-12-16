# Afterimage-VE: Verifiable Execution Under Interruption

[Standalone Paper (PDF)](../../../paper_ve/main.pdf) · [Interactive Side-by-Side Web Replay](../../../website/verifiable_exec.html) · [Prospective Plan](../../VERIFIABLE_EXECUTION_PLAN.md)

Development benchmark, 16 December 2026. Standalone tabletop assembly module (`verifiable_exec/`) preserving all historical Afterimage evidence, locked cohorts (`A–D`), reserved split namespaces, and the 89-page historical archive (`paper/main.pdf`) completely untouched.

## Core Thesis

> Standard world models only predict whether an action finishes the job. They never ask whether the action destroys the evidence you will need if something silently goes wrong.

## What Was Built & Verified

- **Zero-leakage procedural splits:** `160` training kits (`10000–10159`), `40` validation kits (`20000–20039`), and `60` completely unseen held-out test kits (`30000–30059`) spanning 3 kit archetypes (`flat_opaque`, `stacked_notched`, `stacked_opaque`).
- **Exact byte-identical occlusion:** Closed opaque covers (and closed notched covers with `seat_fast`) guarantee exact `0`-pixel difference between `SEATED` and `JAMMED` internal states, while `seat_witness` projects a high-contrast alignment tab through notched covers.
- **3-seed Visual World Model (`BenchVisionNet`, 228K params, uncropped `96×96×3` noisy RGB):** Trained strictly on the 160 training kits (16,000 frames; 0 supplied socket risk scalars or occlusion tables), frozen & calibrated strictly on the 40 validation kits (`100.0%` cover occlusion, notch, and stacking accuracy; learned empirical jam risks `33.4%` brass vs. `4.9%` steel; `98.2%` notch TPR under noisy RGB). All 3 checkpoints archived under `models/` with live SHA-256 verification.
- **Single frozen held-out test evaluation (`benchmark_test.json`, 60 unseen kits × 5 trials × 3 seeds = 900 RGB episodes/condition):**
  - **No interruption (`p_int = 0.0`):** `VAWM` ties `Nominal / Recover-Only` cleanly (`+7.87`, `0.00` teardowns).
  - **Crash + command log (`p_int = 1.0`, noisy RGB):** `VAWM` scores **`+6.74`** (`0.06` teardowns, `4.2%` defect), beating `Recover-Only-WM` (`+5.47`, `0.49` td; **`+1.27 [+0.66, +1.84]`**), `Covers-Last` (`+5.54`), `Nominal-Blind` (`+4.13`, `20.2%` real defects), `Always-Verify` (`+1.94`), and even the exact symbolic post-hoc recovery ceiling `Oracle Recover-Only` (`+5.09`; **`+1.64 [+0.97, +2.35]`**), matching exact symbolic `Oracle VAWM` (`+6.77`).
  - **Zero-log pure-visual shift handoff (`p_int = 1.0`):** `VAWM` scores **`+6.73`** (`0.04` td) vs. `Recover-Only-WM` (`+5.49`, `0.43` td; **`+1.24 [+0.66, +1.86]`**), matching `Oracle VAWM` (`+6.72`).
  - **Emergent strategy (Selective Occlusion Deferral):** On flat kits, `VAWM` closes Cover 0 early `19%` of the time (steel bays only, vs. `83%` nominal and `0%` covers-last) and reorders non-occluding stations first on stacked kits so mid-task power cuts strike before irreversible burial.
  - **Honest boundaries:** Under unseen severe darkening (`dim_ood`, `-34` RGB + 1-px jitter), `VAWM` beats `Recover-Only` (`+2.54` vs. `+1.23`, `+1.31 [+0.66, +2.01]`) yet loses to `Covers-Last` (`+4.26`) due to uncalibrated vision shift; under literal stale-camera wake-up, safe escalation holds defects to `2.2%` (`-1.19` vs. `+0.10`).

## Reproduce Without PyTorch

```powershell
$env:OPENBLAS_NUM_THREADS="1"
.\.venv-cpu\Scripts\python.exe -m scripts.check_verifiable_exec
.\.venv-cpu\Scripts\python.exe -m unittest tests.test_verifiable_exec -v
```
