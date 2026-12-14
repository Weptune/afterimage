# Four-door predictions (written before any four-door learner was trained)

Date: 14 December 2026, about 10:40 IST (the commit time is authoritative; an earlier version of this line said 10:50 IST, a guess made before checking the clock). Status: development. Commit hash of this file is recorded in
each run manifest as `predictions_commit`. Wiring runs of at most 200 updates were executed only to
check that scripts run; their outputs were not inspected.

## Exact facts (theory, verified by enumeration in `tests/test_fourdoor.py`)

T1. Passive four-door: 384 cases, 96 direct-photo controls, 288 decisive; in each decisive sextet
    three answers appear twice each (12 changing and 3 preserving comparisons of 15).
T2. Parity: even and odd arrangement classes have identical singleton and ordered-pair tables
    (and, for n = 3..6 doors, identical tables of every order up to n - 2). With the early
    arrangement (or only its parity) the optimal success is 1/4, 1/3, 1 with 0, 1, 2 photographs;
    with only the pre-photo singleton and pair tables it is 1/4, 1/3, 1/2. Under a movement law that
    mixes all 24 permutations it is 1/4, 1/3, 1/2 whatever is remembered.
T3. Consequence for matched pairs: any rule that receives identical inputs for both members of an
    opposite-parity pair (for example a memory that kept only singleton and pair tables before the
    first photograph) answers both members the same way and therefore gets at most one of the two
    right. Its decisive pair success is exactly 0.

## Perfect-perception learners (`scripts/fourdoor_symbolic.py`)

Design: parity task, six folds (each holds out two fault-bay x photo-pair combinations with both
photo orders), five initializations (1-5), 3,000 updates, batch 128, Adam 1e-3, shared data order
per fold. Passive task, six folds, same budget. Metric: decisive matched groups with every member
right (pairs for parity, sextets for passive), seen and held-out reported separately, plus episodes.

P1. MLP on flat one-hot inputs: fits seen parity pairs (>= 90% of seen pairs) and fails held-out
    combinations (<= 25% of held-out pairs). Same for the GRU. Reason: the three-door symbolic MLP
    and GRU memorised seen combinations and copied the photographed door on held-out ones.
P2. Event-token Transformer: uncertain. In the three-door task it did not fit seen cases at this
    budget. I predict seen >= 50% and held-out <= 25% (low confidence).
P3. Bay-set Transformer (one token per bay, no position code, hence equivariant to relabelling
    bays): held-out within 20 points of seen, because every held-out combination is a bay
    relabelling of seen combinations and the correct rule is invariant to relabelling. Low
    confidence that it fits seen pairs at all: parity of a hidden permutation is a global
    cycle-structure property.
P4. Passive task: MLP and GRU as in P1 (sextet success held-out <= 25%); bay-set seen and held
    within 20 points.

Failure conditions: P1 fails if held-out pair success exceeds 25% for the MLP or GRU in a majority
of folds. P3 fails if the held-out minus seen gap exceeds 20 points in a majority of folds.

## Image models (`scripts/fourdoor_structured.py`, to be committed before its runs)

Same supplied assistance as the three-door filter: event frame times and crop boxes from renderer
geometry. Decision-only training, 3,000 updates, batch 16, six folds.

P5. 24-state filter with the even movement law supplied: >= 95% of held-out decisive pairs in every
    fold and initialization trained (the perception problem is the same kind as in three doors).
P6. Same weights with the memory compressed to pre-photo singleton and pair tables (iterative
    proportional fitting projection): exactly 0 decisive pairs (T3) and 45-55% of episodes.
P7. Same weights with the memory compressed to one parity probability q: probabilities equal to the
    full filter within 1e-6 (an identity of the even law, not a learned property).
P8. Learned 24 x 24 transition: >= 90% of held-out pairs; at least 0.9 of each row's mass on
    arrangements of the same parity class.
P9. Unstructured MLP head on the same perception: <= 10% of held-out pairs.

Failure conditions are the stated bounds. All outcomes are kept, including runs that fail to fit.

## Addendum, written after the seed-1 runs of P5-P9 for folds 0-1 and before any run below

Observed so far (development, not yet summarised): filter and learned-transition models answer every
held-out pair in folds 0 and 1; the MLP and bay-set heads stay near chance even on seen pairs
(decision-only training). P8's bound on same-parity mass is missed (0.77 in fold 0) although
its accuracy bound is met. To separate perception learning from combination, the comparators are
rerun with privileged perception labels (identities per bay in the early view and the reveal, each
photograph's identity and bay, the flash bay), one initialization per fold, same budget.

P10. MLP head + perception labels: <= 20% of seen and of held-out pairs (the three-door analogue
     reached 0-7%).
P11. Bay-set head + perception labels: low confidence. I predict >= 50% of seen pairs, and, if so,
     held-out within 20 points of seen.

## Assistance ladder, first rung (learned event times), written before its runs

`scripts/fourdoor_learned_time.py`: the filter with supplied event times versus the same filter whose
event frames are chosen by a causal GRU over all frames seen up to the reveal (softmax per event type),
crop boxes still supplied. Reduced pool (4,000 episodes, stream 1), 8 development layouts (384 matched
pairs), fold 0, initialization 1, 3,000 updates, batch 16.

P12. Supplied times on the reduced pool: >= 95% of held-out pairs (as P5).
P13. Learned times: low confidence either way. I predict >= 80% of held-out pairs, with at least half
     of each event's selection weight on frames pixel-identical to the true event frame. Failure
     condition: either bound missed. A failure would be reported as a limit of decision-only credit
     assignment through soft selection.

## Visual shift evaluation of frozen filters (written before running `scripts/fourdoor_shift_eval.py`)

Frozen supplied-law filters (initialization 1, every fold available), 8 development layouts, matched
opposite-parity pairs, evaluation only.

S1. New sign colours (eight colours never used in training): >= 80% of pairs (identity is matched to
    the board, but the encoder only saw eight hues). Low confidence.
S2. Grey strip over the left 30% of every sign: >= 90% (hue and two stripes remain).
S3. Camera turned 3 degrees (supplied boxes shift by about 3 pixels): >= 70%.
S4. Camera turned 6 degrees: < 50% (boxes now straddle neighbouring signs). This would show the
    dependence on supplied boxes, not a memory failure.

## Long-budget perfect-perception learners (before running; the 3,000-update symbolic run is still in progress and unread)

Because every generic learner trained so far on parity-based tasks stayed at chance (image heads,
noisy-task learners), a ten-times budget is run for the symbolic MLP and GRU, fold 0, initializations 1-2,
30,000 updates.

L1. Low confidence. I predict the MLP fits seen pairs (>= 90%) at 30,000 updates, with a delayed,
    abrupt drop in loss (as for sparse parities), and stays <= 25% on held-out pairs. The GRU: same.
