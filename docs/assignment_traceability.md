# Original assignment: traceability and acceptance gates

This document audits the original pasted build brief against the repository as it stands on 2026-12-07. The brief's initial name, *Hypnagogia*, was superseded by the owner's explicit choice of **afterimage**. Requirements are preserved; the product and paper name are afterimage.

## Executive audit

The project fits the assignment's **direction and initial implementation scope**: it has a pinned upstream reproduction, a source-level audit, a distinct modular predictor and strict Dream runtime, reproducible training/evaluation commands, all six core experiment families, a local instrument, a static research site, raw evidence, figures, and a rendered demonstration video. This is substantially more than a generic dashboard or a superficial fork.

It does **not yet satisfy the assignment's final-completion bar**. The most important unfinished work is not another interface feature. It is (a) independent and frozen-cohort replication of the wall-memory result, (b) broader controls and statistical reporting, (c) a translation/revisit task with realistic pose uncertainty, (d) finishing the paper from the final data, and (e) a clean-machine handoff rehearsal. Curiosity is explicitly optional and secondary. Publication-level novelty is a hypothesis to test, not an established fact.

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
| 9. Optional curiosity extension | Not started; correctly deferred | Tracked as optional in the original brief; not required for the memory paper | Consider only after the core paper is stable. Compare equal interaction budgets against random exploration and distinguish epistemic uncertainty from raw prediction error. |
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

### Gate B — Frozen memory benchmark

- Separate development, validation, and final worlds by map fingerprint. Freeze and hash two independently generated final cohorts before choosing final checkpoints or thresholds.
- Target at least 256 matched pairs per cohort, subject to a documented power/compute check. If the RTX 3050 cost is prohibitive, preregister a smaller defensible cohort before looking at final outcomes; never weaken the cohort after seeing results.
- Use multiple independently initialized training seeds and report both seed-to-seed variation and pair-level uncertainty. A pair, not each lane/recipient/view, is the primary independent unit.
- Preregister pair eligibility, ambiguity/tie handling, main outcome, secondary metrics, exclusions, checkpoint rule, stopping rule, and exact commands.
- Include matched controls: empty/random/wrong-heading/time-shuffled memory; visual-code, recurrent-state, full-state and placebo swaps; nearest-frame/exact-copy baselines; geometry-aware full-RGB control; and an oracle renderer labeled as privileged ground truth.
- Report recipient and donor errors, donor-preference margin, exact ties, pixel metrics, capacity in bytes, latency, and representative failures for every eligible pair. Keep unrounded model outputs as the analysis source.

### Gate C — Core paper result

- Answer one falsifiable question: does an intervention on encoded visual memory change an action-conditioned blind prediction toward the world whose visual evidence supplied that memory, beyond recurrent-state and retrieval controls?
- Make the fixed-position task's scope explicit. Do not describe this as general mapping, navigation, physical understanding, or robust memory until those tasks are tested.
- Report a clear result even if it is mixed: recall, withheld-view prediction, transplant causal effect, and failure/ambiguous strata. Compare against persistence, nonrecurrent, upstream and simple image retrieval controls on the same frozen inputs where meaningful.
- Reproduce all tables and figures from raw, versioned outputs with scripts. Have a second person or a fresh analysis pass independently verify every table value and caption.

### Gate D — Ambitious extension

- Build a translation/revisit benchmark with common-start, walk-away, detour, return-from-new-heading, partial-overlap, and no-overlap cases. Start with privileged relative pose as a clearly labeled ceiling, then evaluate action-derived pose and controlled odometry noise/drift.
- Add a hidden world edit only after revisits work: change a wall/object while it is unobserved, then test persistence of unchanged regions, update of edited regions, and retention after another occlusion.
- Evaluate whether transplanting memory transfers only edit-relevant predictions. Include same-world placebo, unrelated-region edits, incorrect edit memory, and a geometry/oracle control.
- Treat learned write/retrieval as a separate comparison against fixed geometric memory at matched storage and compute. Do not entangle pose estimation, memory writing, retrieval and decoder changes in one ablation.
- This extension is a route to a more distinctive follow-up paper; it is not a prerequisite for accurately publishing the fixed-camera result if it proves too costly or does not work.

### Gate E — Research artifact and paper release

- Complete the paper with abstract, precise task definition, related work, methods, preregistration, results, uncertainty, failure cases, limitations, compute statement, attribution, references, reproducibility commands, and a data/model card describing what is and is not included.
- Publish pair-level analysis data, benchmark-generation/scoring scripts, configs, manifests and figure scripts where licensing and privacy permit. Large weights/video may be separate release assets with hashes.
- Export the static page into an empty directory and verify it works offline or from ordinary static hosting without a local inference server. Check keyboard use, responsive layout, link integrity, captions/alt text and media payload.
- Re-render the 60–90 second video exclusively from stored, hashed experiment outputs. Include actual checkpoints/metrics, the sensor-disconnect moment, failures and attribution; no synthetic illustrative model footage.
- Tag the source and artifact release. Update the README with the exact frozen commands and expected output files. Only the repository owner changes visibility or chooses a venue/submission date.

## Work order and decision rules

1. **Now: close handoff gaps.** Run the fresh-clone reproduction; repair only concrete failures; add manifest/split validation. Update this matrix with actual outcomes.
2. **Lock the study before tuning.** Generate and freeze final cohorts, publish the protocol and primary estimand in the repository, then run the registered independent seeds and controls.
3. **Decide the paper's claim from the frozen result.** If the intervention effect replicates, lead with causal behavioral evidence about visual-memory use in a narrow action-conditioned task. If it does not, report the failed replication and diagnose it; do not substitute a hand-picked cohort.
4. **Only then expand to pose and edits.** First establish pose-aware revisits with an oracle, then remove privileged pose, then introduce hidden edits and memory transplantation. Each addition has its own benchmark and ablation.
5. **Finish science before polish.** Freeze data, verify analysis, write methods/results/limitations, then regenerate plots, page and video from the frozen release.
6. **Keep curiosity out of the critical path.** Revisit it as a separate project only after the memory study has a stable conclusion.

## Novelty and paper-positioning guardrails

The preliminary literature check finds direct overlap with important parts of this proposal. *Interactive Neural Computers* (submitted 24 Nov 2026) explicitly transplants donor memory to causally alter a world model's rendered output. MIND evaluates memory consistency, revisitation, and action control in interactive video worlds. MemoBench evaluates objects that change while out of view and return in an updated state. WorldMem and other spatial-memory systems retrieve views for consistent revisits. Therefore, neither memory transplantation, persistent visual memory, revisiting, nor out-of-view edits can be claimed as novel by themselves.

The candidate distinction is narrower: a matched pair of hidden maps has the exact same anchor image; the model takes the same blind action script; the scored target is an unseen angular view; and visual-code and recurrent-state swaps are crossed to test what evidence determines the counterfactual forecast. This may be a useful controlled evaluation protocol, but it is **not yet established as novel**. Before submission, compare the exact task, intervention controls, estimand, and baseline suite against the closest papers. If the difference is only the toy domain or implementation, position the work as a replication/diagnostic portfolio study rather than a novel method.

The hidden-edit extension also needs differentiation from MemoBench: test whether uncertain-pose memory transfer selectively changes edit-relevant geometry while preserving unrelated facts, and compare explicit memory, recurrent state, pose oracle, retrieval baselines, and matched capacity. This is a research hypothesis until it produces a result the existing benchmarks do not measure.

Primary references added in the 2026-12 novelty check:

- [Interactive Neural Computers](https://arxiv.org/abs/2611.32811)
- [MIND: Benchmarking Memory Consistency and Action Control in World Models](https://arxiv.org/abs/2602.08025)
- [MemoBench: Benchmarking World Modeling in Dynamically Changing Environments](https://arxiv.org/abs/2606.27537)
- [WorldMem: Long-term Consistent World Simulation with Memory](https://arxiv.org/abs/2504.12369)
- [Video World Models with Long-term Spatial Memory](https://arxiv.org/abs/2506.05284)

Potential paper titles, chosen only after results settle:

- *Afterimage: Causal Tests of Visual Memory in Action-Conditioned Prediction* — appropriate for a successful fixed-view intervention study.
- *Afterimage: What Persists When a World Model Loses Its Sensors?* — broader framing only if multiple tasks support it.
- *Afterimage: Counterfactual Memory for Revisiting Edited Worlds* — ambitious follow-up title only if pose uncertainty and selective edit transfer are measured convincingly.

The paper should remain publishable if the ambitious extension fails: the main claim is the narrow benchmark result, and the extension is a separately reported stress test. Target venues should be selected only after the literature review, result strength, artifact policy, and current calls for papers are checked.
