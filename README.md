# afterimage

**Continue the research** using [GEMINI.md](GEMINI.md) or [CLAUDE.md](CLAUDE.md). The [project plan](PROJECT_PLAN.md) sets out the remaining experiments and paper.

**Current study (development evidence, 9 December 2026).** Across **40 trained models** spanning eight 5-seed families (`gru-baseline`, `blind-gru`, `transformer-blind`, `transformer-tagged`, `transformer-tagged-redark`, `transformer-4L-blind` [4 layers], `transformer-w32-blind` [`W=32` wide context], and `transformer-l0gate` [native first-layer epistemic gate]), fifteen controlled development studies ask one core question — *after a world model sees evidence that corrects a wrong prediction, can the old prediction come back when vision goes dark, and can a gate in the first Transformer layer prevent a consequential mistake?* ([side-by-side executed maze replay](website/replay.html) · [interactive 6-model KV Attention X-Ray](website/afterimage.html) · [executed navigation `dev24`](docs/evidence/executed-nav-20261209/README.md) · [natural own-history recurrence `dev25`](docs/evidence/natural-recurrence-20261209/README.md) · [native gate audit `dev26`](docs/evidence/gate-audit-20261209/README.md) · [cross-architecture report](docs/evidence/arch-compare-20261208/README.md)):
- **Recurrent GRUs (`0/5` donor re-emergence):** Both teacher-forced and blind-trained GRUs overwrite false beliefs upon direct recontact ([matched history](docs/evidence/matched-history-20261208/README.md), [dark re-emergence](docs/evidence/dark-reemergence-20261208/README.md), [dose-response `λ* = 0.20`](docs/evidence/dose-response-20261208/README.md), [blank-fog overwrite](docs/evidence/evidence-strength-20261208/README.md)), with `0/5` dark re-emergence in synthetic and unedited donor rollouts (`r = −0.435 / −0.287`) and `88.2% → 86.6%` (`0/5`) executed net navigation success (`dev24`).
- **Causal Transformers — unedited donor & natural own-history recurrence:** Across 2-layer, 4-layer, `W=32`, source-tagged (`H2`), and re-darkening-trained Transformers, models appear corrected at direct recontact (`h=0`, `0/5`) yet snap back once vision goes dark again (`dev20` donor swaps: `r = +0.75..+0.96`, `5/5`; stationary `dev22` wrong-forward decision rate `81–96%`, probe-free pixel decision error `45–74%`). Crucially, this is **not** an artifact of donor swapping: on **pure own history (`dev25`, 2,500 trials, zero swaps)**, **`85.8%`** of naturally corrected blind errors in `transformer-blind` (`532/620`, **`21.28%` of all worlds**) and **`67.4%`** in training-matched `transformer-tagged-redark` (`415/616`, **`16.60%` of all worlds**) return within dark steps `h = 1..8`, co-occurring with moving navigation failures on `193` and `118` worlds (while the `dev24` donor intervention supplies separate causal evidence on executed actions).
- **Executed closed-loop simulator navigation (`dev24`):** When actions actually move the agent in the raycaster (`T_exec = 20` dark steps; `always_turn` gets `43.0%` net success and `always_forward` gets `56.0%`), conflicting-donor net navigation success drops from **`89.3% → 64.1%` (`−25.2 pp`, `5/5` seeds)** on `transformer-blind` (`88.0% → 75.2%` across all 100 worlds, `4/5`) and **`88.4% → 67.7%` (`−20.7 pp`, `3/5`)** on `transformer-tagged-redark`. Both physical wall collisions (`8.7% → 20.3%` latent, `24.6% → 37.6%` probe-free pixel) and phantom-wall stalls in open corridors (`94.2% → 55.3%` passage, `5/5`) drive the failure.
- **Tested context-window prediction (`W=16` vs `W=32`):** Doubling context width from `W=16` to `W=32` successfully matched the FIFO eviction prediction on those two tested windows — `W=32` still snapped back in `5/5` seeds after `R=8` (`r = +0.885`, `opp_dB = +0.223`) and `R=16` real frames (`r = +0.794`, `opp_dB = +0.189`), while retaining a smaller positive residual at **`R=24`** (`+0.034 [3/5]` on `W=32`, `+0.018 [5/5]` on `W=16`).
- **Native first-layer gate (`transformer-l0gate`) — measured gains, residuals, and foggy-return cost:** Embedding a zero-parameter Layer-0 recontact gate (`epistemic_l0_gate=True`, verified bit-identical between normal inference and `ProvenanceAgent(policy="standard")`) cuts natural own-history recurrence from `85.8% → 18.2%` (`21.28% → 4.68%` unconditional, `−11.92 pp [5/5]` vs training-matched `tagged-redark`, `−16.60 pp [5/5]` vs `transformer-blind`, reducing co-occurring recurrence + moving failure `193 → 23`), holds executed conflicting-donor net navigation success at **`91.0% → 89.8%` (`−1.2 pp`, `0/5`; collisions `8.2% → 9.0%`, `0/5`; all-worlds `90.4% → 91.8%`)**, and suppresses fresh second-cycle contamination (`+0.0006 [0/5]` vs `+0.1384 [5/5]` for `tagged-redark`). Honest limitations verified in `dev26`: a small Cycle-1/`R=1` donor residual remains (`+0.011 [1–2/5]`), consecutive real frames (`R=4, 8`) reset `last_rec` per frame in Layer 0 (keeping own Brier flat at `0.083–0.086`), and when the returning frame is foggy or blank (`SNR ≤ 0.5`), both `tagged-redark` (`29–34%`) and `l0gate` (`28.7%`, `+0.067` own Brier cost vs `tagged-redark` at `SNR=0.5`, `3/5`) lose pre-gap useful memory relative to ungated `transformer-blind` (`56–60%`).
- **Auxiliary benchmarks & lock status:** Calibrated Reality Ledger gains on uncovered views matched a prior-only baseline ([ledger-vs-prior.json](docs/evidence/dream-replication-20261208/ledger-vs-prior.json), `0/5`), and the 5-seed one-glance benchmark on cohort `1850000` ([reality-check-dev12.json](docs/evidence/dream-replication-20261208/reality-check-dev12.json)) found H3 cleanly negative. Final cohorts A (`2000000+`) and B (`3000000+`) remain untouched and verified disjoint from all 33 registered development splits.

**Study 0 (prior pilot):** [Explore the 128-pair wall-memory study](website/scale.html) · [Watch the recorded intervention](website/wall-transplant.mp4) · [Methods, controls and results](docs/wall_memory_study.md). Three trained visual encoders each identified 256/256 withheld walls after blind rotation. Swapping visual codes switched every choice to the donor. A full-RGB geometry control also solved this test. This is background evidence for the new question, not a result about dream contamination.

The current codebase is a working baseline and pilot instrument for that investigation.

afterimage is a small PyTorch research project about the boundary between observation and imagination in a learned world model. It includes a clean Mini Dreamer baseline, an audit, a frozen action-only Dream runtime, and a browser instrument that pairs its predictions with independent simulator frames. The existing wall-recall and rollout results motivate the new question; they do not yet answer whether a model's own dream contaminates its beliefs after sensor recontact.

In the reference CPU smoke study, the recurrent model's mean squared error was **0.0109** at one step and **0.0075** at 100 steps. Last-frame persistence scored **0.0031** and **0.0091** respectively. Persistence still led on MAE and SSIM at 100 steps, and the learned model produced very little visual separation between four different action scripts. Read the [technical writeup](docs/technical_writeup.md) and [raw results](docs/evidence/study.json).

## Windows setup

Use Windows x64, Git, and Python 3.10 available through the Windows Python launcher. FFmpeg is used for MP4 export. The setup script creates a local environment, installs pinned dependencies, checks that PyTorch executes a matrix multiplication on the selected device, and fetches the exact Mini Dreamer baseline.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1
$py = ".\.venv\Scripts\python.exe"
$device = "cuda"
```

Use the explicit CPU setup for smoke tests or playback. The pip installation stays inside its own virtual environment.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1 -Device cpu
$py = ".\.venv-cpu\Scripts\python.exe"
$device = "cpu"
```

The CUDA wheel is about 2.5 GB on Windows. You can pass a previously downloaded official wheel to setup with `-TorchWheel`. Training defaults to CUDA and exits with an error if CUDA is unavailable. On this host the NVIDIA driver reported a GeForce RTX 3050 Laptop GPU with **4096 MiB** of dedicated VRAM. [Official PyTorch wheel installation reference](https://pytorch.org/get-started/previous-versions/).

## Reproduce the reference study

```powershell
$env:PYTHONUTF8 = "1"
& $py -m unittest discover -s tests -v
& $py scripts/baseline.py --device $device --out runs/upstream
& $py -m afterimage smoke --device $device --upstream runs/upstream/model.pt --out runs/smoke
```

The baseline harness collects 105 transitions, trains for two epochs, runs the original evaluator, and drives the original pygame loop with synthetic key events under SDL's dummy display. It saves a trace and screenshots. The last command trains three 120-update runs on identical episode data and executes the six experiments. Omit `--upstream` to run the core study independently of Mini Dreamer. Choose a fresh output directory for another run.

### Collect, train and evaluate separately

```powershell
& $py -m afterimage collect --config configs/local.json --out runs/local/data
& $py -m afterimage train --config configs/local.json --device $device --data runs/local/data --out runs/local/sequence --stop-after 10
# With the full configuration and budget unchanged, resume after the initial 10 updates.
& $py -m afterimage train --config configs/local.json --device $device --data runs/local/data --out runs/local/sequence --resume runs/local/sequence/step-000010.pt
& $py -m afterimage evaluate --device $device --checkpoint runs/local/sequence/step-003000.pt --out runs/local/results
```

| Preset | RGB resolution | Batch × sequence | Updates | Intended use |
| --- | ---: | ---: | ---: | --- |
| `smoke.json` | 32 × 48 | 8 × 5 | 120 | Pipeline and quick comparisons |
| `local.json` | 48 × 64 | 12 × 8 | 3,000 | 4 GiB target, CUDA AMP |
| `extended.json` | 48 × 64 | 12 × 12 | 12,000 | Longer comparisons, CUDA AMP |

On the RTX 3050, two 14-update mixed-precision calibrations measured medians of 0.084 s and 0.107 s per update, with peak PyTorch allocations of 124 MiB and 183 MiB respectively. The corresponding CPU medians were 0.204 s and 0.456 s. Simple update-only extrapolations are **4** and **21 minutes** on this GPU and **10** and **91 minutes** on CPU. Data generation, validation and checkpoints add time. The full presets were not used for the reference results.

## Live interface and recording

```powershell
& $py -m afterimage launch --device $device --checkpoints runs/smoke/sequence
& $py -m afterimage record --device $device --checkpoint runs/smoke/sequence/step-000120.pt --seed 901 --actions forward,right,left,wait --out runs/manual.npz
& $py -m afterimage record --device $device --checkpoint runs/smoke/sequence/step-000120.pt --replay runs/manual.npz --out runs/replay.npz
```

Open [the local instrument](http://127.0.0.1:8765). Use **W/A/S/D** to move, **Space** to toggle playback, **.** to step, and **R** to reset. Timeline scrubbing reviews recorded frames. Running a counterfactual returns to the selected world's common start before applying the chosen repeated action. `Save recording` writes synchronized frames, actions, metrics and checkpoint identity to `runs/interactive`.

## Figures, video and static site

```powershell
& $py -m afterimage figures --results runs/smoke/results --training runs/smoke/sequence/training.json --out website/media
& $py -m afterimage video --study runs/smoke/results/study.json --learning runs/smoke/sequence --device $device --out website/media/demo.mp4
& $py -m afterimage memory --checkpoint runs/smoke/sequence/step-000120.pt --device $device --out runs/memory
Copy-Item -Path runs/memory/* -Destination website/media
ffmpeg -hide_banner -loglevel error -y -ss 25 -i website/media/demo.mp4 -frames:v 1 website/media/video-poster.png
& $py -m http.server 8766 --bind 127.0.0.1 --directory website
```

The static page plays recorded model output and works on ordinary static hosting. Copy the entire `website` directory, including the generated `media` folder. Set the `afterimage-repository` metadata field in `website/index.html` once afterimage has a public repository URL. Repo history excludes virtual environments, datasets, checkpoints and exported video. Reference JSON, selected figures and upstream screenshots are tracked under [docs/evidence](docs/evidence).

## Research notes

- [Technical writeup](docs/technical_writeup.md) and [experimental protocol](docs/experimental_methodology.md)
- [Memory transplantation protocol, initial results and development plan](docs/memory_transplantation.md)
- [Matched observation-head experiment and which-wall recall results](docs/memory_transplantation.md#matched-training-with-a-normalized-observation-head)
- [Full look-and-return training at the same transition budget](docs/memory_transplantation.md#training-through-the-blind-return-view)
- [Upstream audit](docs/upstream_audit.md) and [architecture](docs/architecture.md)
- [Video storyboard](docs/video_storyboard.md)
- [Attribution](ATTRIBUTION.md) and [MIT license](LICENSE)
