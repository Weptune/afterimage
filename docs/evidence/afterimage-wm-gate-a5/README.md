# Gate A.5 Evidence — Real Frozen DINOv2-Small Representation Feasibility & Persistent-Residual CUDA Audit

- **Branch:** `exp/afterimage-wm-v1` (preserving all inspector evidence at `2781af8` untouched).
- **Backbone:** Official frozen `dinov2_vits14` (`196 × 196` RGB → `14 × 14 = 196` normalized patch tokens × `384` dim).
- **Environments:** Cloneable standard `PushT` (`pymunk 7.4.0` + `pygame`) and 3D Multi-Object `TabletopMJ` (`mujoco 3.17.0`, with repaired X-axis under-bridge tunnel verified by exact `xpos` assertions: `273/384 = 71.1%` entered under bridge, `237/384` stopped hidden under bridge, `31/384` re-emerged on far side; legacy blocked-arch bug record preserved transparently in `gate_a5_summary.json`).
- **Verification:** `.\.venv-cpu\Scripts\python.exe scripts/check_gate_a5.py` passes **4/4** PyTorch-free checks against `manifest_gate_a5.json`.

## Key Verified Results

### 1. Frozen DINOv2-Small Sparsity, Contextual Leakage & Persistent Branch Residuals (`k = 32` / `196`, `16.3%` Active Tokens)
| Regime (`12` scenes × `32` siblings × `H=12`) | RGB Changed (`t=0/4/11`) | DINOv2 Leak Outside RGB | Oracle Strict-Replace (`ret%` / `cue MSE` / `ρ` / `top1`) | **Oracle Persistent-Residual** (`ret%` / `cue MSE` / `ρ` / `top1`) | Deployable Router Strict (`ret%` / `ρ`) | **Deployable Router Persist** (`ret%` / `ρ`) | MeanRef / ZeroRef Energy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PushT: Contact Push** | 12 / 20 / 25 | 56.6% | 58.1% / 0.112 / 0.933 / 100% | **70.8% / 0.080 / 0.958 / 100%** | 39.9% / 0.788 | **50.1% / 0.843** | 0.483× |
| **PushT: Push-Then-Stop** | 5 / 18 / 18 | 59.7% | 57.1% / 0.049 / 0.955 / 100% | **77.4% / 0.045 / 0.999 / 100%** | 45.6% / 0.972 | **50.7% / 0.959** | 0.510× |
| **PushT: Simultaneous Motion** | 9 / 18 / 21 | 61.5% | 55.1% / 0.022 / 0.963 / 100% | **57.3% / — / 0.966 / 100%** | 33.8% | 33.3% | 0.472× |
| **TabletopMJ: Contact Cascade** | 6 / 14 / 17 | 51.4% | 77.4% / — / 0.974 / 100% | **86.5% / — / 0.993 / 83%** | 54.5% | **61.0%** | — |
| **TabletopMJ: Move-and-Stop** | 6 / 14 / 15 | 51.8% | 78.9% / — / 0.969 / 100% | **88.4% / — / 0.997 / 100%** | 57.1% | **59.6%** | — |
| **TabletopMJ: Under-Bridge Occl (Repaired)** | 6 / 10 / 11 | 51.7% | 75.1% / — / 0.958 / 92% | **89.4% / — / 0.991 / 100%** | 64.2% / 0.857 | **82.5% / 0.966** | — |
| **TabletopMJ: Background Shift Stress** | 6 / 68 / 87 | 34.1% | 75.6% / 0.232 / 0.980 / 100% | **81.7% / 0.164 / 0.991 / 100%** | 47.0% / 0.819 | **48.4% / 0.829** | 0.481× |

### 2. RTX 3050 CUDA Graph Timing & VRAM Audit (`10.66M` params, FP16, `N=196, D=384, L=6, k=32`)
- Exact `k=196` 3-step dense parity: `Strict-Replace RMSE = 0.000000`, `Persistent-Residual RMSE = 0.000911`.
- **`B=256, H=5`:** `Dense = 665.43 ms (723.5 MiB)` | `Strict-Replace = 161.57 ms (4.12×, -53.5% VRAM)` | **`Persistent-Residual = 165.67 ms (4.02×, -47.6% VRAM)`** | `Active-Only (Local) = 119.59 ms (5.56×, -71.5% VRAM)`.
- **`B=256, H=10`:** `Dense = 1491.19 ms (723.5 MiB)` | `Strict-Replace = 395.75 ms (3.77×)` | **`Persistent-Residual = 420.35 ms (3.55×, -47.6% VRAM)`** | `Active-Only = 287.24 ms (5.19×)`.

## Important Diagnostic Boundary
Gate A.5 copies ground-truth future DINOv2 patch values for selected indices (`k` active tokens) to measure representation compressibility and routing feasibility. It does **not** yet prove that a learned transition predictor predicts those future patch features accurately without future access — that is the exact purpose of **Gate B**.
