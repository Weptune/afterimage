# Noisy-parity and active-inspection predictions (written before training)

Date: 14 December 2026 (commit time is authoritative). Development only. Learners here receive
exact event tokens (perfect perception); they are not visual results.

## Exact facts (tests/test_fourdoor_active_noisy.py)

N1. Conflict posteriors: cue 1 at reliability 0.60 then a contradicting cue 2 at 0.75 gives 1/3
    (reverse); cue 1 at 0.90 gives 3/4 (hold).
N2. Accuracy of the full posterior: 33/40 overall, 7/10 on the conflict subset. Any memory that keeps
    only which class cue 1 favoured: at most 3/4 overall and exactly 1/2 on conflicts (the two
    reliability levels cancel; 0.5 x 0.60 + 0.5 x 0.90 = 0.75 = r2).
N3. Sealed two-photograph offer at cost 0.40 before cue 2: calibrated 3/8, always buy 7/20, never
    1/4.
A1. Active worked example: immediate 1/4, less informative inspection 2/5, best fixed 13/20,
    remembered-route adaptive 9/10.

## Noisy-parity learners (`scripts/fourdoor_noisy_learners.py`)

Tokens: cue 1 arrangement and lamp, cue 2 arrangement and lamp, flash, two photographs, reveal.
Target: repair bay. 3,000 updates, batch 128, five initializations. Conditions: `lamp` (reliability
shown as a categorical lamp) and `numeric` (oracle: reliability given as a number).

NP1. Unconstrained GRU and MLP reach within 3 points of 33/40 overall and within 7 points of 7/10 on
     conflicts, switching on most amber conflicts (>= 70%) and holding on most green ones (>= 70%).
NP2. A GRU forced through a one-bit bottleneck after cue 1 stays within 3 points of 1/2 on conflicts
     (it cannot exceed the exact bound by more than sampling error), and within 3 points of 3/4 overall.
NP3. The same GRU with a one-number (real-valued) bottleneck matches NP1.
NP4. Numeric condition, held-out reliabilities 0.55, 0.70, 0.80, 0.95: the exact rule reverses for
     r1 < 0.75 and holds above. I predict the numeric GRU reverses at 0.55 and 0.70 and holds at 0.80
     and 0.95 in a majority of conflict episodes (medium confidence: interpolation in one scalar).

## Active-inspection learners (`scripts/fourdoor_active_learners.py`)

Tokens: initial route, visible cable exchanges (0-2), flash, offer (two bays and price), then the
bought photograph if any, reveal. Three folds hold out one of the three opposite-bay pairings
(eight final routes each) from training. Training uses all-action simulator logs (the outcome of
each query and of each repair is observed), never an oracle query label. Prices 0.1, 0.3 and 0.8
in training; 0.2, 0.5 and 0.9 held out.

AP1. Predictive agent (learns to predict the photographed identity for each bay and the jammed
     identity, then plans by expected value): seen route families >= 0.85 mean net reward on the
     decisive price-0.1 subset (oracle 0.90); held-out families < 0.70 (generic MLP predictors have
     no reason to transfer the notion of an opposite slot to an unseen pairing).
AP2. Model-free Q network on the same logs: seen within 0.05 of the predictive agent; held-out
     families no better than the best fixed query (0.65).
AP3. No-history control (route tokens removed): at most 0.65 + 0.02 on the decisive subset.
AP4. Declining at high price: at price 0.8 the optimum is to commit (0.25 > 0.20); both learned agents
     commit on >= 80% of such seen episodes. Unseen price 0.9: commit; 0.5: inspect.

## Addendum before a longer active run (14 December, after inspecting one retrained fold-2 agent only)

A deterministic retrain of the fold-2, initialization-1 predictive agent (for the replay figure) shows
that after 3,000 updates its jammed-door predictor ignores the route: it predicts the door opposite
the photographed one for every offered bay (argmax right on all opposite-slot photographs, on about a
quarter of neighbouring-slot ones), with mean top probability 0.59. The planned values for the two
worked-example histories are therefore nearly equal. The archived five-seed run was not inspected
before this note. One longer run tests whether this is a budget limit:

AL1. Fold 2, initialization 1, 20,000 updates (6.7x): predictive agent on seen route families
     >= 0.80 mean net reward on decisive price-0.1 cases; held-out family <= 0.70.

## Outcome of the first active run, and a corrected design (written before the corrected runs)

The v1 run (3 folds x 5 initializations, archived as `active_v1`) is a design failure, kept as such.
With and without the route, both agents scored the same on seen route families (predictive 0.656
versus 0.657 mean net reward on decisive price-0.1 cases) and chose the neighbouring bay on every
held-out-family case (net -0.10, query value 0.40). Cause: holding out one opposite-bay pairing makes
the offered pair informative in training. For a flashing bay f, each pairing puts f's opposite in a
different bay; once one pairing is excluded, an offer that contains the held-out pairing's opposite
bay can only be decisive one way, so (f, offer) predicts the informative button without the route.
The agents learned that cue. AP1-AP3 are therefore not tested by v1; AP3 (no history <= 0.67) failed.

Corrected design (`--offers balanced`): decisive training and seen-test offers are always the two bays
that are opposite f under the two seen pairings, so the informative button is a coin flip given f and
the offer (checked: 50/50 for every (f, offer)). Held-out-family offers contain that family's opposite
bay and are never seen in training.

AV1. No-history agent on seen families: within 0.03 of the best fixed query (0.65).
AV2. Predictive agent with the route, 3,000 updates: seen <= 0.70 (the v1 retrained agent's jammed-door
     predictor ignored the route; I expect the same without the shortcut) -- i.e. no better than no
     history. Low confidence.
AV3. 20,000 updates (fold 2, initialization 1): seen >= 0.80; held-out family <= 0.70.

## Noisy learners: outcome of the arrangement-token run, and a parity-token condition (before running it)

Outcome (lamp condition, 4 models x 5 initializations, archived as `noisy_lamp`): every learner is at
chance between the two completions, overall and on conflicts (49.8-50.4% in every cell; exact optimum
75.7%/90.1% overall by lamp, 67.7%/75.8% on conflicts). NP1 and NP3 failed; NP2 is uninformative (the
unconstrained models are at the same level as the one-bit model). The learners did not discover the
parity of the cue arrangements from the repair signal at this budget. The numeric condition was
stopped before completion for the same reason (no rows written).

Parity-token condition (`--tokens parity`, privileged): each cue is given as the class it favours, and
the later evidence as the repair bay of the even and of the odd completion, so only the memory format
is tested.

NQ1. GRU, MLP and one-number bottleneck: within 2 points of 33/40 overall and of 7/10 on conflicts;
     reverse on >= 90% of amber conflicts and hold on >= 90% of green conflicts.
NQ2. One-bit bottleneck: within 2 points of 1/2 on conflicts and 3/4 overall.
NQ3. Numeric reliability, held-out values 0.55, 0.70, 0.80, 0.95: GRU reverses on most conflicts at 0.55
     and 0.70 and holds at 0.80 and 0.95.

## Correction to the theory used in NP2/NQ2 (written after the parity-token lamp run)

N2 is correct for a memory that keeps only cue 1's vote. It is not a bound on every one-bit memory:
the bottleneck learner may store any function of (vote, reliability). Exhaustive search over all 16
one-bit codes (`best_one_bit_memory`, tested) gives at most 63/80 overall and 3/5 on conflicts, with an
asymmetric code ("cue 1 voted confidently for one particular class"). The four-valued (vote,
reliability) memory, equivalently the log odds, is lossless (33/40, 7/10). NQ2 was stated against the
vote-only bound; it is kept as written and scored as failed if the learned bit beats 1/2 + 0.02.
