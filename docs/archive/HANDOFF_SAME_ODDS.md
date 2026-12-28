> **Historical document.** For the current project, see the [README](../../README.md) and [contributor guide](../../CONTRIBUTING.md).

# Handoff: same-odds continuation (14 December 2026, 10:10 IST)

Branch `claude/same-odds`. The assignment is `CLAUDE_SAME_ODDS_CONTINUATION.md`. The record is in:
- `RESEARCH_LOG.md`;
- `docs/evidence/same-odds-development/CORRECTIONS.md`;
- `FOLD_PREDICTIONS.md` and `LATCH_MATCHED_PREDICTIONS.md` (predictions committed before runs, with outcomes).

## Settled (development, raw rows archived)

**Audit.** All eight corrections verified, plus one new: the colour component labels were dominant-channel labels.

**Recolouring** (`docs/evidence/recolor-development/`). The blue-membership rule predicts all 6,144 choices of both frozen mixed-curriculum models. Exchanging green and blue flips 256 of 768 decisions; exchanging red and green flips 0.

**Carousel three folds** (`docs/evidence/carousel-folds-development/folds_table.md` and `runs/`):

| Model | Held-out pairs |
|---|---|
| Structured filter, learned perception, decision only | 100%, 5 seeds × 3 folds |
| Learned 6×6 transition | 100%, 5 × 3 (92% of each row on rotations) |
| Same weights with marginal memory | 0% |
| MLP or equivariant head, same perception | 0%, including 4× budget |
| Equivariant head + privileged perception labels | 96–100% |
| MLP head + privileged perception labels | does not fit |
| Symbolic MLP / GRU | 0% (they copy the photo) |
| Symbolic circular | 100% |
| RGB Transformer + component labels | 100% seen, 0% held |
| RGB Transformer, decision only | 0% |
| Pixel world model, imagined outcomes (fold 0, one seed) | 0 of 432 pairs; 33.6% of episodes, choosing bay 2 or 1 regardless of evidence (as predicted) |

**Common solver.** Composing the RGB models' own components gives 98.3% / 93.1% / 22.6% on held-out episodes (folds 2 / 1 / 0), against native 7.6% / 1.7% / 0%.

**Latch interventions v2.** Joint input consistency 768/768 in each solving seed. Real state edits flip far more than norm-matched noise.

## Not finished (were running when the session ended; rerun with the queues)

- `runs/queue/q1.txt`, last 4 lines: mixed-curriculum seeds for the recolouring replication (predictions `fda7816`).
- `runs/queue/q3.txt`: matched latch target comparison (predictions `85b53e0`).
- `runs/queue/q4.txt`: per-layout-colour structured runs (the fold-0 pilot is 144/144) and image equivariant seeds 2–3.

To resume: `runs/queue/run.sh runs/queue/q1.txt` and similar. Finished runs are skipped only by `run1.sh` (it checks for `summary.json`). Pools are regenerable: `scripts/carousel_pool.py`, streams 0 and 1.

## Paper

New sections are drafted but not yet wired into `paper/main.tex`:
- `intro_v2.tex`, `latch.tex`, `carousel.tex`, `related_v2.tex`, `discussion_v2.tex`, `conclusion_v2.tex`, `references_additions.tex`.
- Placeholders are marked `[[...]]`.

Fill them from `folds_table.md` and the rows. Then:
- move `mechanism.tex` to the supplement;
- add the figures `docs/evidence/carousel-folds-development/filter_pair.png`, `generalization_matrix.png` and `recolor_pair_six.png`;
- build and proofread.

## Next science

- Four-door carousel: the three-door task's joint structure is one orientation bit.
- Remove the supplied event timing and crop boxes from the filter.
- Locked preregistration for the carousel comparison. This needs the owner's approval.
