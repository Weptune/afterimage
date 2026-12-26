# Model Card — Neon Film Dynamics Pilot (`research/neon-film-dynamics`)

- **Base commit:** `03ffdfafa532b2c9b140cc6a9fb1c49b37611975` (`next/unsure`)
- **Date:** 26 December 2026
- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4.29 GB VRAM), PyTorch `2.6.0+cu124`, MuJoCo `3.17.0`, Node `v24.5.0`
- **Status:** Research artifact. **Do NOT replace the frozen analytical dynamics solver in production.** For selective second-film prompting, prefer the lightweight 22-feature non-neural expected-gain model (`AnalyticalResidualLinear.value_reg`) over the 1.23M-parameter neural checkpoint.

## Models Trained & Saved Outside Version Control

| Model | Params | Checkpoint Size | Peak VRAM | Train Time / Seed | Forward Latency (RTX 3050 / CPU) |
|---|---:|---:|---:|---:|---|
| `AnalyticalResidualLinear` (non-neural ridge + Platt logistic + expected-gain ridge) | ~128 scalars | < 2 KB | 0 MB | 0.21 s | < 0.05 ms CPU |
| `DirectNeural` (`FilmDynamicsNet(mode="direct")`, 3 seeds: 11, 22, 33) | 1,230,679 | 4.96 MB | 1,058 MB | ~119 s | ~7.3 ms (b=1) / 45.2 ms (b=128) GPU |
| `PhysicsResidualNeural` (`FilmDynamicsNet(mode="physics_residual")`, 3 seeds: 11, 22, 33) | 1,233,127 | 4.97 MB | 1,097 MB | ~144 s | 7.31 ms (b=1) / 45.18 ms (b=128) GPU; 52.2 ms (b=1) / 500.4 ms (b=128) CPU |

### Checkpoint SHA-256 Digests (`outputs/checkpoints/`, excluded from git)
- `direct_s11.pt`: `94539974b3b35464...`
- `direct_s22.pt`: `a250839590d9028d...`
- `direct_s33.pt`: `d45463729ac3110b...`
- `physics_residual_s11.pt`: `59dd054b18e4077c...`
- `physics_residual_s22.pt`: `23d9ea334e2d2593...`
- `physics_residual_s33.pt`: `bf95a7dfa3f8a844...`

## Intended Use & Strict Limits

- **Domain:** Side-view rigid ball courses over 1–4 rigid planks and a flat table/floor, given ball diameter, solid/hollow inertia class, one observed track/video, noisy clicks on untouched planks, and a requested start or plank-move intervention.
- **Not validated on:** Real smartphone recordings, wobbling/flexible planks, 3D out-of-plane motion, colliding multi-ball courses, or non-rigid physics.
- **Outputs are explicitly labeled estimates (`is_estimate: True`).** Ground-truth physics verification requires running the simulator or filming a physical attempt.
- **Known failure mode:** When a counterfactual trajectory lands on a surface untouched in Demo 1 (unknown bounce `e` and rolling `drag`), 1-film accuracy drops to ~33% regardless of architecture. Requesting a fixed halfway (50%) second film recovers the majority of these cases.
