> **Historical document.** For the current project, see the [README](../../README.md) and [contributor guide](../../CONTRIBUTING.md).

> **Latest development update, 14 December 2026.** See [STATUS.md](STATUS.md), [evidence and reproduction](../evidence/second-question/README.md) and [the revised paper](../../paper/main.pdf). The earlier handoff below records a previous stage.

# Afterimage handoff (next cycle)

Read this file first. It is kept current; older handoffs (`HANDOFF_SAME_ODDS.md`, `CLAUDE.md`) describe
earlier stages. The assignment is `CLAUDE_AFTERIMAGE_NEXT_CYCLE.md` (owner's checkout, untracked there).

Branch: `claude/next-cycle` (cloud workspace `/home/claude/afterimage`), started from `5a37a4f`.
Live status: `STATUS.md`.

## What exists

| Area | Code | Tests | Evidence |
|---|---|---|---|
| Four-door simulator | `afterimage/fourdoor.py` | `tests/test_fourdoor.py` | renders in `paper/figures/` |
| Exact passive and parity problems | `afterimage/fourdoor_tasks.py` | `tests/test_fourdoor.py`, companion cross-check | |
| Noisy parity, active inspection (exact + rendering) | `afterimage/fourdoor_noisy.py`, `afterimage/fourdoor_active.py` | `tests/test_fourdoor_active_noisy.py` | |
| Four-door image models (24-arrangement filter, comparators) | `afterimage/fourdoor_models.py`, `scripts/fourdoor_structured.py` | `tests/test_fourdoor_models.py` | `docs/evidence/fourdoor-development/` |
| Symbolic, noisy and active learners | `scripts/fourdoor_symbolic.py`, `scripts/fourdoor_noisy_learners.py`, `scripts/fourdoor_active_learners.py` | | same |
| Filter interventions | `scripts/fourdoor_interventions.py` | | same |
| Run ledger and coverage | `scripts/ledger.py` | | `docs/evidence/ledger/` |
| Carousel timing v2 | `scripts/carousel_timing_v2.py`, `scripts/report_timing_v2.py` | | `docs/evidence/carousel-timing-v2/` |
| One-number memory | `afterimage/compact.py`, `scripts/compact_equivalence.py` | `tests/test_compact.py` | `docs/evidence/carousel-folds-development/compact_equivalence.json` |
| Transition projection | `scripts/carousel_transition_projection.py` | | `.../transition_projection/` |
| Component substitution | `scripts/carousel_component_substitution.py` | | `.../component_substitution/` |
| World-model diagnosis | `scripts/carousel_wm_diagnostics.py` | | `.../world_model/` |
| Paper | `paper/main.tex` and `paper/s*.tex`, `paper/make_numbers.py`, `paper/make_cycle_figures.py` | | |

## Commands

    # tests (development-safe)
    python -m unittest tests.test_fourdoor tests.test_fourdoor_models tests.test_fourdoor_active_noisy tests.test_compact \
        tests.test_carousel_doors tests.test_carousel_pairs tests.test_carousel_score tests.test_carousel_folds tests.test_splits
    # exact puzzles, independent companion
    python tests/reference/check_puzzles_companion.py
    # queues (see jobs/README.md)
    bash jobs/run_queue.sh jobs/fourdoor_parity_images.txt
    # analyses
    python -m scripts.ledger --out docs/evidence/ledger
    python -m scripts.carousel_timing_v2 --runs <run dirs> --out runs/carousel/timing_v2 && python -m scripts.report_timing_v2
    python -m scripts.carousel_transition_projection --runs runs/carousel/structured/f*-learned-i? --out docs/evidence/carousel-folds-development/transition_projection
    python -m scripts.carousel_component_substitution --checkpoints runs/carousel/folds/fixed-f{0,1,2}-components-i1/step-006000.pt --out docs/evidence/carousel-folds-development/component_substitution
    python -m scripts.fourdoor_interventions --runs runs/fourdoor/parity/f*-filter-i* --out docs/evidence/fourdoor-development/interventions
    # paper
    python paper/make_numbers.py && python paper/make_cycle_figures.py && (cd paper && latexmk -pdf main.tex)

## Weights and large files not in Git

Checkpoints and pools live under `runs/` in the cloud workspace and are ignored by Git. Each run's
`manifest.json` records the checkpoint SHA-256. Archived rows are enough to rebuild every table.
See `STATUS.md` for what has been transferred to the owner's PC.

## Boundaries

Reserved ranges (historical A-D, latch 7.9M, carousel 90M, four-door 190M) are untouched. No public
release, submission or upload. Predictions are committed before runs; failed predictions are kept.
