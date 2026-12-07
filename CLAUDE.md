# Claude handoff for afterimage

Read README.md, PROJECT_PLAN.md, docs/assignment_traceability.md, docs/wall_memory_study.md, docs/memory_transplantation.md, docs/experimental_methodology.md, and docs/technical_writeup.md before changing experiments. Keep the project and paper name **afterimage**. The fixed-position wall-memory study is Study 0/pilot; the new central research direction is dream contamination and a budgeted reality check. Follow the staged queue in PROJECT_PLAN.md; do not continue the old paper plan as the main thesis.

## Working rules

- Keep the GitHub repository private unless the owner explicitly requests public release.
- Preserve upstream attribution and the pinned source under ATTRIBUTION.md.
- Never overwrite locked cohort data or committed evidence. New runs go in fresh directories under runs/.
- Check train, validation and test map fingerprints before fitting or evaluation.
- Save config, seed, training budget, precision, hardware, source commit, data and checkpoint SHA256 with every result.
- Treat both members of a matched map pair as one statistical unit. Report seeds separately from maps.
- Do not select showcase cases from final test results. Keep a preregistered first case plus full-cohort results and failures.
- Dream receives actions only after its initial observation. Keep assertions that fail if target frames reach the inference path.
- Treat actual observations, model-generated imagination, inferred facts, unknowns, and simulator-only scoring truth as different data types and streams. Never promote a generated dream to a new sensor observation.
- The central new experiment tests whether a false open-loop dream causally biases later predictions after the model receives matched real evidence. Preserve no-dream controls, dream swaps/removals, ambiguous evidence, and correction/preservation metrics.
- First implement the protocol and baseline assay. Do not build a large architecture until natural errors, the post-recontact outcome, and intervention are measurable and leakage-tested.
- When changing the architecture, preserve checkpoint loading for existing models and run the existing unittest command.
- Make CPU the first setup path. CUDA is an optional accelerator and should fail clearly when unavailable.
- Keep the fixed-position wall-memory result intact as Study 0. Update PROJECT_PLAN.md, the new protocol, PROGRESS.md and RESEARCH_LOG.md as the thesis and claims evolve; do not overwrite committed evidence.
- Be explicit about whether a result is measured, a simulator oracle, an inference, or a future proposal. Do not claim general 3D memory from the current fixed-position turn experiment.

## First session

1. Check git status and read the current private GitHub repository description.
2. Create a fresh environment as described in README.md. Use the CPU setup first.
3. Run the current tests and reproduce the bundled CPU result using artifacts/rotation-v1.
4. Read the Claude first implementation queue in PROJECT_PLAN.md. Start by building the related-work matrix and dream-contamination protocol; keep all new outputs in a fresh run namespace.
5. Reproduce the baseline assay on development worlds first. Before any tuning, ensure development, calibration, validation and locked test map fingerprints are disjoint.

## Current study entry points

- Fixed-position memory model: afterimage/view_memory.py
- Recurrent world model and checkpoint format: afterimage/model.py and afterimage/training.py
- Matched pair assay: afterimage/memory.py
- Locked rotation stress cohort and scorer: afterimage/stress.py
- Column-code training: afterimage/calibration.py
- Independent withheld-heading analysis: afterimage/view_study.py
- Interactive measured study: website/scale.html
- Frozen checkpoint and cohort files: artifacts/rotation-v1/
- New paper direction and staged experiments: PROJECT_PLAN.md
- Dream contamination protocol (to be created in Stage 1): docs/dream_contamination_protocol.md
- Related work matrix (to be created in Stage 1): docs/related_work_matrix.md

## Research integrity checklist

Before a paper result is called confirmatory, create the test cohort and hash it before choosing models or thresholds. Freeze hypotheses, inclusion rules, tie tolerance, primary metric and analysis script. Report candidate flow and all exclusions. Use at least five training initializations and two independent map cohorts. Bootstrap at the map-pair level. Keep all forecasts in float precision. Report empty, cache, known-geometry and oracle controls. Archive every run manifest and include the exact code commit and checkpoint hash.
