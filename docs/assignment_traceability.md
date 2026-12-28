# Original assignment: traceability and acceptance gates

> December 8 status supersedes the original planning snapshot below. Stages 1–4 have development implementations. The original six studies remain available. The paper and final cohorts are pending. See [the current execution queue](archive/GEMINI.md).

This document audits the original pasted build brief against the repository as it stands on 2026-12-07. The brief's initial name, *Hypnagogia*, was superseded by the owner's explicit choice of **afterimage**. Requirements are preserved; the product and paper name are afterimage.

## Executive audit

The project fits the assignment's **direction and initial implementation scope**: it has a pinned upstream reproduction, a source-level audit, a distinct modular predictor and strict Dream runtime, reproducible training/evaluation commands, all six core experiment families, a local instrument, a static research site, raw evidence, figures, and a rendered demonstration video. This is substantially more than a generic dashboard or a superficial fork.

It does **not yet satisfy the assignment's final-completion bar**. At the original planning date, the central research direction was dream contamination: test whether an incorrect self-generated rollout biases later beliefs after the same real evidence returns, then test selective correction under a one-glance verification budget. The old wall-memory result is retained as Study 0/pilot. Main remaining work is a related-work audit, a leakage-tested protocol and baseline assay, source-aware model/active-check comparisons, independent frozen cohorts, a paper based on those results, and a clean-machine handoff rehearsal. Curiosity is optional and secondary. Novelty is a hypothesis to test, not an established fact.

| Original brief section | Current status | Evidence in this repository | Remaining acceptance work |
| --- | --- | --- | --- |
| 1. Windows, consumer GPU, isolated setup | Implemented and exercised | `scripts/setup.ps1`; `README.md`; `docs/evidence/cuda-memory.json`; CUDA timing records | Recheck setup from a clean clone on a second Windows environment; record exact hardware/software manifest and confirm detected VRAM is used in the chosen preset. |
| 2. Autonomous workflow and tracking documents | Implemented | `PROJECT_PLAN.md`, `PROGRESS.md`, `RESEARCH_LOG.md`, `DECISIONS.md`, `KNOWN_ISSUES.md`; milestone commits | Keep these current during every research run; add a concise run ledger for all candidates, exclusions, failures, and deviations. |
| 3. Faithful Mini Dreamer baseline | Implemented and smoke-run on CPU and CUDA | `upstream/`; `scripts/baseline.py`; `ATTRIBUTION.md`; `docs/evidence/upstream-trace.json`; screenshots | Clean-clone reproduction by another operator; archive environment lock/manifest and compare its outputs against committed evidence. |
| 4. Technical/source audit | Implemented | `docs/upstream_audit.md`; source-linked findings and playback trace | Review audit claims against pinned source at paper freeze; retain precise distinctions between upstream behavior and afterimage behavior. |
| 5. Modular world-model framework | Implemented as a compact deterministic model | `afterimage/`; `docs/architecture.md`; `docs/technical_writeup.md` | Keep architecture claims modest. Add stochastic latent components only if a concrete experiment justifies them; do not expand model size for appearance. |
| 6. Reproducible training pipeline and presets | Implemented; research-scale schedule remains open | `configs/`; `afterimage` CLI; training, resume and CUDA timing evidence; `README.md` | Add immutable full-run manifests and independent training seeds for the paper; publish end-to-end runtime and resource totals, not only update-only estimates. |
| 7. Strict Pure Dream / observation isolation | Implemented and tested | Dream runtime, test suite, `docs/technical_writeup.md`, `docs/experimental_methodology.md` | Preserve the boundary in every new task: only the initial observation initializes Dream; ground truth is a scoring-only side channel; test instrumentation must reject accidental observation/state access. |
| 8. Six required experiment families | Implemented as smoke/reference studies | `docs/evidence/study.json`; `docs/experimental_methodology.md`; figures in `docs/evidence/` | Re-run and broaden for paper-quality inference: independent model seeds, locked splits, map-pair-aware intervals, stronger baselines, and explicit negative/ambiguous cases. |
| 9. Optional curiosity extension | Not started; correctly deferred | Tracked as optional in the original brief; not required for the dream-contamination paper | Consider only after the core paper is stable. Compare equal interaction budgets against random exploration and distinguish epistemic uncertainty from raw prediction error. |
| 10. Visual identity | Implemented | `website/`; `frontend/`; recorded media | Final accessibility, responsive and loading review after content freeze; keep all visuals tied to real outputs. |
| 11. Interactive research instrument | Implemented | `frontend/`; CLI `launch`, README controls; Reality/Prediction/Dream and counterfactual playback | Clean-machine rehearsal; verify mode, observation-input, online-learning, checkpoint, device and latency labels stay truthful in all states. |
| 12. Publication-quality visualization | Partially implemented | PNG/SVG figures and raw JSON under `docs/evidence/` | Regenerate every final figure from frozen pair-level data; show uncertainty, sample unit, exclusions and configuration; add final cohort and movement/generalization plots. |
| 13. Recording and 60–90 s video | Implemented for the current result | `scripts/`; `docs/video_storyboard.md`; `website/wall-transplant.mp4` | Regenerate the final film only from locked results; verify narration/labels, attribution, timing, and synchronized metrics after final experiment. |
| 14. Technical writeup | Draft exists; publication-ready version pending | `docs/technical_writeup.md`; `docs/wall_memory_study.md` | Consolidate methods/results into the paper outline; replace provisional language only after the frozen experiments; add related work, limitations, citations, artifact instructions and author-approved first-person framing. |
| 15. Website-ready static research page | Implemented | `website/`; `website/scale.html`; recorded assets | Final export check from a copied static folder with no Python server; check keyboard access, mobile layout, links, media size and GitHub metadata. |
| 16. Project structure, attribution, artifact hygiene | Implemented | `README.md`, `ATTRIBUTION.md`, `LICENSE`, `.gitignore`, source/config/docs layout | Keep large generated runs/checkpoints out of Git; attach release artifacts/manifests separately if needed; validate exact upstream license obligations. |
| 17. Automated critical tests | Implemented and executed during initial build | `tests/`; `PROGRESS.md`; setup/reproduction commands | Run full suite on clean CPU and GPU environments at release; add test coverage for final manifest integrity, train/test split disjointness and the full intervention matrix. |
| 18. Research integrity | Process documented; final paper checks pending | `docs/experimental_methodology.md`; `docs/memory_transplantation.md`; `KNOWN_ISSUES.md` | Preregister final cohort and exclusions; report all attempted seeds; preserve failed runs; label oracle controls; avoid generalization/novelty claims beyond measured scope. |
| 19. Ordered execution phases | Initial phases completed; scale-up phases remain | `PROGRESS.md`, `PROJECT_PLAN.md`, commit history | Follow the staged gates below. Do not let the optional curiosity or movement extension delay a publishable, narrowly scoped result if the extension fails. |
| 20. Final deliverables | Initial complete vertical slice; research release pending | README, runnable code, evidence, interface, static page, video, draft writeup | Meet all final gates below, then tag a reproducible research release and prepare the paper submission package. |

## Final acceptance gates

Each gate should leave a committed artifact and a dated entry in `PROGRESS.md` and `RESEARCH_LOG.md`. A gate is passed only on observed execution, never because the code appears ready.

### Gate A — Reproduction and handoff

- Clone the private repository into a fresh directory or second Windows machine. Follow only `README.md` and `CLAUDE.md`; record every missing step.
- Run setup and the automated suite on CPU. If a compatible CUDA device exists, run the GPU smoke path and record exact GPU model, detected VRAM, driver, CUDA runtime, PyTorch, Python, and package lock hashes.
- Reproduce the pinned Mini Dreamer smoke trace and the committed reference afterimage run. Compare machine-readable outputs with defined tolerances and explain nondeterministic operations.
- Validate each run manifest, checkpoint hash, dataset hash, source revision, action stream, and output archive before scoring. A partial or corrupt run must fail loudly and be resumable without silently changing its configuration.

### Gate B — Dream-contamination protocol and benchmark

- Define observation, imagination, inference, unknown, and scoring-only ground truth as separate streams. Pair the same post-recontact real inputs across no-dream, correct-dream, natural-false-dream, and controlled dream-swap/removal conditions.
- Separate development, calibration, validation, and final worlds by map fingerprint. Freeze and hash final cohorts before checkpoint or threshold selection.
- Choose sample size through a documented development-only power/precision simulation. Use at least five training seeds and two independent final world cohorts, subject to preregistered resource limits.
- Preregister natural-error selection, decisive/weak/ambiguous/no-evidence conditions, the DCR threshold rule, DCE estimand, correction latency, collateral memory loss, calibration metrics, exclusions, and exact commands.
- Include same-world placebo, no-dream, source-blind baseline, source-tags-only, ledger/update variants, reset/overwrite, crossed dream/observation interventions, random/fixed/uncertainty/oracle reality checks, and labeled retrieval/geometry/oracle ceilings.
- Treat a world/map pair as the primary unit. Report seed variation separately, all forecast probabilities/images, and every failure. Keep raw float outputs and record the full observation/action/provenance trace.

### Gate C — Core paper result: dream contamination and correction

- Estimate whether changing/removing only a false dream trace changes downstream predictions after recontact observations and actions are held fixed; report Dream Contamination Rate, paired Dream Carryover Effect, correction latency, selective repair, calibration, and proper scores.
- Test whether source-aware updating corrects false dream-origin facts without clearing correct observed facts or becoming globally uncertain. Report no-effect and negative results honestly.
- Report natural model errors separately from deliberately counterfactual false-dream interventions. The latter identify causal effects; they do not estimate natural hallucination frequency.
- Reproduce every table/figure from raw versioned outputs. Have a second analysis pass independently verify values, cohort hashes, captions and exclusions.

### Gate D — Ambitious one-glance reality check and scale-up

- Give the model one and then a small fixed number of reachable real observations to verify competing imagined hypotheses. Compare random, fixed-route, uncertainty/information-guided, learned, and simulator-oracle selection under equal budgets.
- Score errors corrected per glance, information gain, reward/accuracy, correction latency, unresolved ambiguity, and damage to previously verified facts.
- Scale from fixed-position rotations to translation/revisits, uncertain odometry, partial overlap, dynamic edits, dream-memory poisoning and multiple interacting false hypotheses.
- Only add a second simulator or recorded visual domain after the controlled causal assay works in the raycaster. Keep simulator access evaluator-only.
- Make each capability a separate ablation; do not combine pose estimation, belief update, ledger design and verification policy in one change.

### Gate E — Research artifact and paper release

- Complete the paper with abstract, precise task definition, related work, methods, preregistration, results, uncertainty, failure cases, limitations, compute statement, attribution, references, reproducibility commands, and a data/model card describing what is and is not included.
- Publish pair-level analysis data, benchmark-generation/scoring scripts, configs, manifests and figure scripts where licensing and privacy permit. Large weights/video may be separate release assets with hashes.
- Export the static page into an empty directory and verify it works offline or from ordinary static hosting without a local inference server. Check keyboard use, responsive layout, link integrity, captions/alt text and media payload.
- Re-render the 60–90 second video exclusively from stored, hashed experiment outputs. Include actual checkpoints/metrics, the sensor-disconnect moment, failures and attribution; no synthetic illustrative model footage.
- Tag the source and artifact release. Update the README with the exact frozen commands and expected output files. Only the repository owner changes visibility or chooses a venue/submission date.

## Work order and decision rules

1. **Now: protect and reproduce.** Run the fresh-clone baseline. Preserve Study 0 and create a fresh dream-contamination run namespace.
2. **Compare the closest literature and freeze the assay.** Write `docs/related_work_matrix.md` and `docs/dream_contamination_protocol.md`; validate source separation on development worlds.
3. **Test the phenomenon before proposing a fix.** Measure natural false dreams and causal post-recontact carryover. If there is no robust effect, revise the thesis instead of adding an elaborate architecture.
4. **Then test selective repair and one-glance verification.** Compare matched controls and independent seeds/cohorts.
5. **Finish science before polish.** Freeze data, verify analysis, write methods/results/limitations, then regenerate plots, page and video from the frozen release.
6. **Keep curiosity out of the critical path.** Revisit it as a separate project only after the memory study has a stable conclusion.

## Novelty status

The crowded-field audit and the candidate dream-contamination contribution are now maintained in [`PROJECT_PLAN.md`](archive/PROJECT_PLAN.md#novelty-position-and-related-work). Novelty is unproven until the related-work matrix compares the exact temporal intervention, equal recontact evidence, causal carryover estimand, and budgeted verification outcome with current hallucination, memory, and evidence-conditioned generation work.

Current working title: *Afterimage: Can a World Model Tell What It Saw from What It Dreamed?* Possible subtitle: *Measuring and correcting dream contamination after sensory recontact.* Keep this title provisional until the related-work comparison and preregistered assay validate the question. If the exact intervention is already studied, refine the research question or frame the result as a replication/diagnostic contribution.

The paper should remain valid if the active reality-check policy fails: dream carryover and selective repair are separable claims. Target venues should be selected only after the literature review, result strength, artifact policy, and current calls for papers are checked.
