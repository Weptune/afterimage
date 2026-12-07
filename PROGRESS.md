# Progress

## 2026-12-07

- Reframed the central research program as dream contamination: test whether a false open-loop prediction persists as a belief after the same real observations return, then test selective correction with a one-glance reality check. Existing wall recall/transplant results are retained as Study 0, not promoted as evidence for this new thesis. Updated PROJECT_PLAN.md, CLAUDE.md, README.md, assignment traceability and the baseline writeup note. The new benchmark, protocol, Reality Ledger and active-check policy are proposed work and have not been implemented or tested yet.

- Initialized the previously empty workspace and pinned Mini Dreamer at `2ae370b49c6105fd3d2c391b3ec42e69b0ca9e0a`.
- Inspected all five upstream Python modules, the README, dependencies and MIT license.
- Detected Python 3.10 and 3.13, Git 2.49.0, FFmpeg, 15.2 GiB physical RAM, and about 26.1 GiB free workspace disk. NVIDIA driver 596.21 reported CUDA API 13.2. The GeForce RTX 3050 Laptop GPU reported 4096 MiB total and 3962 MiB free at inspection.
- The original CPU baseline collected 105 transitions, exercised all actions, trained two epochs (0.4982 to 0.3266 training loss, 0.4203 to 0.2396 validation loss), saved and loaded weights, and generated predictions, an evaluation grid and screenshots of actual pygame playback. This first run used the available PyTorch 2.2.2 CPU build with the isolated environment's pinned companion packages while the pinned torch wheel downloaded.
- The upstream playback trace recorded 36 real replay writes, five optimizer updates and changed weights. The first Pure Dream movement directly encoded the post-action frame. The other 33 Pure Dream movements used previous generated pixels. The offline evaluator encoded its scored frame on all 16 movements.
- Installed the pinned PyTorch 2.6.0 CPU wheel in `.venv-cpu` and verified the standalone setup script, dependency check and actual tensor arithmetic. Repeated the upstream smoke run with that wheel.
- Ran the three 120-update afterimage smoke trainings and all six studies on the isolated CPU environment. Added raw evidence, eight paired PNG/SVG figures, synchronized prerecorded playback, a local browser instrument, a static research page and a six-scene 72-second H.264 video.
- The browser and loopback API checks exercised Reality, Prediction, Dream, checkpoint selection, single-step, saving, timeline scrubbing and counterfactuals. The static page's counterfactual slider worked with the keyboard and showed no horizontal overflow on a phone-size viewport.
- The automated tests cover transition alignment, recurrent state, frozen Dream, metrics, deterministic resume and recording replay. The project name and entry points are `afterimage`.
- Verified the official PyTorch CUDA 12.4 wheel against its published SHA-256, ran tensor arithmetic on the RTX 3050, and completed the original baseline and all six afterimage smoke experiments on CUDA. Both larger presets finished 14-update AMP calibrations on this GPU.
- Implemented memory transplantation and its static intervention viewer. Eight eligible real world pairs and four delay settings all gave identical learned forecasts across lanes. A probe found complete saturation of the observation posterior in all sampled reveal images. The current suite includes a memory swap wiring test.

## 2026-12-07 (autonomous session, Stage 1 start)

- Cloned the repo, built a CPU environment (torch 2.15.0+cpu, Python 3.13) and ran the existing suite: 16 tests passed. Added 6 contamination tests; full suite is 22 passing.
- Added `docs/related_work_matrix.md` (abstract-level only; Revisit with Evidence unread because of fetch rate limits) and `docs/dream_contamination_protocol.md` (v0.1 draft, not preregistered).
- Implemented the development-only assay: `afterimage/contamination.py`, `scripts/dream_assay.py`. Pilot on the shipped GRU smoke checkpoint, 100 dev worlds, 150 probe worlds (about 35 s on CPU): natural false-dream rate 0.46 (equals the wall base rate, i.e. the dream readout is nearly constant); readout AUC from rebuilt states 0.82 direct, 0.91 partial, 0.55 indirect; DCE vs removal for direct recontact 0.056 Brier, 95% CI [-0.008, 0.115] (not distinguishable from zero); donor-swap DCE about 1e-3. No claim of contamination or its absence is supported.
- The injected-persistence positive control did not raise DCE monotonically, so the end-to-end sensitivity gate is NOT passed. Scoring-only sensitivity passes on synthetic rows. Pilot summaries: `docs/evidence/dream-contamination-v1-pilot/`.
- Not done: five-seed models, a trained non-smoke checkpoint, calibrated/validation/final cohorts, power simulation, Reality Ledger, active-check policy, full-text paper reading.

- Trained two 3000-update CPU checkpoints (about 10 min each, seed 1729, validation loss 0.107 plain head, 0.049 layer-norm head). The plain-head model reproduces the known posterior saturation: its state is identical across worlds, so any readout is constant. Use `configs/dream-contamination-local.json` (layer-norm head).
- Added a mixed-state probe fit and the primary controlled estimand `DCE_false_swap_vs_removal_brier`. On the layer-norm checkpoint (100 dev worlds, one training seed): unmodified model, direct recontact 0.030 Brier [0.013, 0.050], partial 0.044 [0.019, 0.072], indirect not interpretable (probe AUC 0.5). Injected persistence 0.5 and 0.9 raised direct to 0.065 and 0.179, so the sensitivity gate now passes for direct and partial recontact. Summaries in `docs/evidence/dream-contamination-v1-pilot/`.
- Still a development pilot: one seed, no calibration/validation/final cohorts, no power simulation.
