# afterimage

**Continue the research** using [GEMINI.md](GEMINI.md) or [CLAUDE.md](CLAUDE.md). The [project plan](PROJECT_PLAN.md) sets out the remaining experiments and paper.

**Current study (development evidence, 8 December 2026).** Across **20 trained models** spanning four 5-seed families (`gru-baseline`, `blind-gru`, `transformer-blind`, `transformer-tagged`, seeds `1729–1733`), nine controlled development studies map what survives sensory recontact:
- **Donor-swap replication & same-action blind ranking** ([report & figure](docs/evidence/dream-replication-20261208/README.md)): before recontact, baseline GRUs ranked the wall-facing maze higher in `70.4%` (`4/5` > 50%) and blind-trained GRUs in `74.4%` (`5/5`) of 54 discordant same-action pairs; after direct recontact, baseline GRU donor-minus-neutral Brier averaged `+0.0076` (`1/5`) vs `+0.0664` (`5/5`) for planted persistence ([dependence-check.json](docs/evidence/dream-replication-20261208/dependence-check.json)).
- **Matched-history intervention, dose–response & SNR overwrite** ([matched history](docs/evidence/matched-history-20261208/README.md), [dose-response](docs/evidence/dose-response-20261208/README.md), [evidence-strength](docs/evidence/evidence-strength-20261208/README.md)): holding observed history, blind actions, and real pixels identical, baseline GRUs showed no reliable positive carryover (`−.025` direct, `1/5`; native RGB `+.00008`), while detecting planted persistence down to `λ* = 0.20` (`5/5`) and wiping `+0.70` blind beliefs even on `SNR = 0.00` uniform gray fog (`−0.0038`).
- **Latent afterimages across architectures & KV provenance mitigation** ([dark re-emergence](docs/evidence/dark-reemergence-20261208/README.md), [cross-architecture report & 4 figures](docs/evidence/arch-compare-20261208/README.md)): when vision goes dark again after direct recontact, **both GRU families show `0/5` dark re-emergence** (synthetic and unedited `r = −0.435 / −0.287`). In contrast, **Causal Transformers** appear corrected at `h=0` (`0/5` positive untagged) yet **re-emerge across `5/5` seeds** once vision goes dark again (`+0.085 / +0.116` synthetic at `h=2`; **`r = +0.874 / +0.894`, `24×` opposite-dream Brier harm `+0.262 / +0.267`, `5/5`** on 100% unedited donor dreams). Soft `source_tags` (H2) fail because Layer-1 attention still routes `70–78%` of post-recontact dark mass onto stale pre-recontact imagined tokens (`76–80%` untagged), whereas inference-time **`provenance_mask`** eliminates dark re-emergence across **10/10 Transformers (`0/5`, `0/5`)** and cuts unedited moving `h=4` Brier (`0.194 → 0.125`) and stationary `h=12` center RGB MSE (`−37%`).
- **Auxiliary repair benchmarks:** Calibrated Reality Ledger gains on uncovered views matched a prior-only baseline ([ledger-vs-prior.json](docs/evidence/dream-replication-20261208/ledger-vs-prior.json), `0/5`), and the 5-seed one-glance benchmark on cohort `1850000` ([reality-check-dev12.json](docs/evidence/dream-replication-20261208/reality-check-dev12.json), [notes](docs/reality_check.md)) found H3 cleanly negative. Final cohorts A (`2000000+`) and B (`3000000+`) remain untouched and verified disjoint from all 27 development splits.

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
