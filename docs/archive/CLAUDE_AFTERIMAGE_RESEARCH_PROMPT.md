> **Historical document.** For the current project, see the [README](../../README.md) and [contributor guide](../../CONTRIBUTING.md).

# Afterimage | One paper about what a world model remembers and what it can use

**Fresh checkout of main.** Follow the first setup paragraph in [CLAUDE.md](CLAUDE.md) to prepare `runs/latch` from [the included checkpoint and analysis](../../artifacts/latch-v1). This checkout includes the research through `f4c5db2`. The ZIP is optional.

Claude, take ownership of the next research cycle. Work in the actual repository. Implement the experiments, train the models you can support, inspect the episodes, try to disprove your explanation, and integrate the strongest evidence into **one paper**. I want a technically serious study a first-time reader can understand from a few seconds of real simulation. You have room for sustained work. Spend it on comparisons that could overturn the story.

**Start executing in this session.** First reproduce the independent review on the frozen latch checkpoint. Then build the comparison between the model's current summary, learned access to its history, and access to the correct moments. While those experiments run, implement the three-door reference experiment in Section 6. Give me actual results and a watchable replay at the first substantive milestone. Keep going through the next justified experiments and manuscript work. A plan by itself is an intermediate artifact.

## 1. The question I want the reader to take away

Imagine watching a latch jam behind a shutter. You saw where it happened. The door's sign was hidden. Later a record tells you which door occupied a particular bay at the time. You can now act on something you saw several seconds ago. What did you have to keep in memory for the later clue to be useful?

Here is the harder version. You watch two different histories. In both, each of three doors has exactly a one-in-three chance of being damaged. You receive **the same photograph** in both histories. In one history the photograph proves B was damaged. In the other it proves C was damaged. A list of three probabilities cannot tell those histories apart. What else should a world model remember?

Make this the intellectual center of the investigation. Test how a model preserves the relationships that determine what an observation will mean later. Follow the evidence from camera pixels, through stored observations and their retrieval, to a prediction and an executed decision. A successful paper could identify a reproducible failure, explain how to fix it, or show that a strong ordinary model solves a task that seemed to require specialized memory. The data decide which paper we write.

Treat these as distinct levels of evidence throughout:

1. Some input feature varies with a fact.
2. A reader fitted on separate data can recover the fact from the model.
3. The model's own prediction or policy uses it.
4. A controlled intervention on the proposed mechanism selectively changes the predicted fact and the action.
5. The behavior transfers to unfamiliar combinations and survives competing explanations.

Use the strongest level actually demonstrated for each claim. Every impressive number needs its denominator, supervision, comparison, and the test that would make its interpretation weaker.

## 2. Recover the exact starting state

At handoff the owner's checkout is `C:\Users\abhin\afterimage`, branch `claude/door-sequence-pilot`, commit `f4c5db2d35cc0209216c7b52229a87f6791329e6`. A descendant may contain newer work. Check the working tree and ancestry. Preserve local edits, untracked files and historical results. The older portable handoff ending at `2313192` predates the sequence and latch experiments. Look for the local research branch if a remote clone is behind.

Read in this order:

1. `runs/latch/INDEPENDENT_REVIEW.md`, `independent_audit.py`, `independent_probe.py`, `independent_probe.json`. These local files are Git-ignored. If supplied as a ZIP, inspect the archive first and extract to a separate folder. Copy missing files under the matching paths only after checking for existing versions. Compare hashes before using any imported checkpoint. Preserve the original probe output before running its script, which writes the same filename.
2. `docs/evidence/latch-development/PROTOCOL.md`, `README.md`, archived CSVs and JSON, contact sheet, video and trace. The review revises several interpretations in that README. Trace a complete episode through `afterimage/latch_doors.py`, `afterimage/door_world_model.py`, `afterimage/model.py`, `scripts/latch_data.py`, `latch_controls.py`, `latch_readers.py`, `latch_forks.py`, `latch_prediction_error.py`, `latch_replay.py` and `tests/test_latch_doors.py`.
3. `CLAUDE.md`, `CLAUDE_ONE_PAPER_BRIEF.md` if available, `RESEARCH_LOG.md`, `docs/evidence/door-sequence-development/`, `scripts/door_correspondence_rescue.py`, `scripts/score_door_sign_pairs.py`. Use this new assignment to prioritize future work. Use original protocols, code, hashes and raw rows to establish historical outcomes.
4. Read the current `paper/main.pdf` from beginning to end. Map its editable sections from `paper/main.tex`. Review `paper/REVIEW_PLAN.md`, the C/D protocol and manifest, the actual A/B verdict, and the split registry. The existing manuscript is the starting point for a unified rewrite.

The latch checkpoint is `runs/latch/s1729-tagged-c24/step-006000.pt`. Expected SHA-256 is `9ad407ccf741590490728a0d1acd143baa38a9d7c8e11aedb04d560c4a271532`. The adjacent training log identifies the original CPU run. Load trusted weights with the repository's safe loading pattern. Inventory available CPU, RAM, disk, CUDA, Python and PyTorch. The previous cloud run used two CPU cores. The owner's local GPU has limited memory. Measure this machine.

Typical Windows commands from the repository root, after saving the supplied JSON separately:

~~~powershell
git status --short --branch
git log -6 --oneline
git merge-base --is-ancestor f4c5db2 HEAD
Get-FileHash runs/latch/s1729-tagged-c24/step-006000.pt -Algorithm SHA256
$py = (Resolve-Path .venv-cpu/Scripts/python.exe).Path
& $py -m unittest tests.test_latch_doors -v
& $py -m runs.latch.independent_audit
& $py -m runs.latch.independent_probe
~~~

On Linux use the available compatible interpreter. If any files are missing, identify them by path and hash, continue the independent generator and scorer work, and separate replacement runs from historical reproduction. Promote useful analysis scripts into normal repository entry points with tests, versioned outputs and explicit arguments. Preserve the original review as an audit trail.

## 3. Facts that must survive the rewrite

- The original rotation memory study demonstrated controllable recall. A simple geometric reference also solved it. The earlier A/B study ended `UNREPLICATED_OR_INCONCLUSIVE` under its combined rule. Report that outcome accurately. A stationary wrong-forward decision, a simulator collision, and a scripted cart route have different meanings.
- In locked C/D, selective gating answered both passages correctly on 74.06% and 71.56%, versus 47.81% and 48.28% for whole-frame gating. Whole-frame did better on the newly visible passage alone. A fixed heading cone was competitive on development layouts. This is the original reason we needed moving objects.
- In the seed-1729 large-sign sequence study, the spatial model ranked the relevant earlier view correctly on 99.5% of stable-sign cases. On the separate partly covered divergent test it changed its hidden prediction on only 32/864 pairs and got both versions right on 16/864. Preserve the distinction between appearance conditions.
- On the standard-sign selective model, swapped divergent hidden accuracy was 16.3% native, 30.7% with deliberately wrong hard routing, and 59.9% with correct hard routing. The wrong intervention also helped. Across all cases, the approximate weighted scores were 74.6% native, 64.9% hard correct and 77.1% after reassigning existing strengths correctly. The spatial model's softer intervention had a different overall result. These post hoc aggregates come from rounded subgroup summaries. Recover raw paired rows for inference.
- Latch v1 has one full-history Transformer world model, seed 1729, 855,763 parameters, 6,000 updates and 1,584,000 transitions. The 96 control layouts produced 1,536 episodes. The model was scored on 48 development layouts, 768 episodes, 192 four-case groups and 384 pairs per intervention. The sign rendering diagnostic used 16 layouts. Room geometry is fixed. The model plus its image scorer chose left 768/768 times, scored 50%, got 0/192 complete groups and changed its choice on 0/384 pairs in either family. The lamp answer was always off.
- Changing the recorder altered at least one scoring margin in 245/384 pairs. Changing the fault did so in 183/384. The largest change in relative preference was about 0.024 against a minimum left preference of about 0.625 in these distance units. A changed score and a changed decision are different observations.
- The independent review fitted supervised readers on 96 separate layouts starting at 7,500,000 and evaluated them on the same 48 examined development layouts. With correct timing, fault side, recorder color and final left sign color were each recoverable perfectly from their respective stored or current latent features. Adding a hand-written rule recovered the safe bay on 768/768 episodes. The lamp was readable from the decision summary on 767/768. The network's own output failed both tasks. Preserve the distinction between cached tokens and the current summary. The architecture keeps those earlier observations in its context by construction.
- A direct linear safe-bay probe reached 50.3%. Three small nonlinear fits on aligned tokens reached 77.9%, 69.0%, 64.5%. Their training scores were also limited. The same reader on the current summary stayed around chance. These were three probe fits on one backbone. Random encoder features plus a fitted reader and rule also reached 100%, and random latent features plus that pipeline reached 81.3%. Every interpretation of learned memory has to survive this control.
- The earlier standardized full-pixel reader had about 7.08 million parameters, supervision and the exact key frames. Its 100% score and the geometry-assisted tracker's 100% establish visual solvability with those advantages. The original CNN reader failed even on training data. Record both.

## 4. First experimental milestone | Where does use of the evidence fail?

**Do this before another expensive world-model sweep.** Freeze the original checkpoint. Cache the complete allowed pre-decision state for each example. Index every feature by episode, model, stage, and time. Confirm cached features against direct rollouts on all schedules. Verify the cache contains no post-choice frame, outcome, future action, target-derived metadata or hidden simulator variable. Match inference timing to the native policy. A readout trained on teacher-forced future states answers a different question.

### A. Audit the decision rule

The world model produces images. A separate rule compares two imagined outcomes with rendered alternatives. Feed the rule true outcome frames as a positive control and identical or neutral pictures as negative controls. Score the raw floating-point predictions alongside the archived quantized scoring. Mirror the scene, exchange action labels consistently, and exchange the order of the two candidates to expose hard-coded preferences or tie handling. Verify masks, candidate order, action timing, channel order and post-turn occlusion. Show distributions of the raw left and right scores and paired changes. Compare a fixed independent decision readout and, if useful, a calibration fitted only on separate data. Include the original metric in every comparison.

In the current controls, the solver field copies the true bay. Build an independent symbolic solver whose only inputs are evidence available so far. Separately run an RGB reader of events. Unit-test each against enumerated cases and force a wrong clue to check that the reference actually responds. Report which reference uses geometry or labels.

### B. Run an information-access comparison

Use the same layouts, labels, validation policy, training examples and comparable capacity for the supervised readers. Compare:

1. Current memory and latent summary immediately before the choice.
2. All stored tokens including the reveal, with learned temporal pooling or cross-attention and **no event indices**.
3. Identical history supplied with annotations marking the relevant times.
4. The three exact aligned tokens used in the review.
5. Predicted component facts followed by the explicit rule.
6. Standardized RGB, frozen random encoders, independently initialized random backbones and trained backbones under equivalent access.

The final observation may still live in the current latent before transition. Check this in code. Give the history reader the same visible evidence as the others. Match trainable head capacity or plot a small capacity curve. Overfit a tiny balanced dataset first. Include a trivial parity diagnostic so a failed optimization run cannot be mistaken for missing information. Report training, validation and test scores. Show how results change with the amount of supervision. Freeze choices before evaluating further development holdouts.

Measure the lamp, fault side, clue identity, final arrangement, safe choice, complete four-case performance, both-correct pairs and actual action. Include a prefix-removed control built from a fresh initial state. A short context window can still transmit earlier information through later latents. Compare natural history against a shuffled-time control that preserves per-frame roles where appropriate.

V1's original development solve rule is at least 90% safe choices, at least 75% complete four-case groups, at least 90% lamp accuracy and at most 5% lamp changes. Preserve it for eligible systems. A supervised head that only predicts the route earns a route result. Label the 1/16 four-case chance rate as an independent random-guess reference. A deterministic shortcut has different paired behavior.

### C. What should change our minds?

- If calibration or mirroring largely rescues the policy, make the scorer sensitivity visible and re-evaluate the memory claims.
- If learned full-history access succeeds while the summary fails, test whether a better retrieval mechanism also improves the native world-model predictions.
- If only marked timestamps help, vary distractors and delays to measure temporal selection.
- If perfect events with a trainable combiner still fail, debug optimization, target balance and parity before building a richer visual architecture.
- If random features are as strong as trained features, quantify sample efficiency and transfer. Narrow the claim about what world-model training contributed.

## 5. The causal experiment | Change a remembered event

Use matched histories from the same base scene, with a fixed final arrangement. On a model that can actually solve cases, test the following predictions. Also run the failed baseline to expose floor effects.

| Intervention | Expected task effect | Expected unrelated fact |
|---|---|---|
| Replace the full fault event with its opposite | Route reverses | Lamp preserved |
| Replace the recorder evidence with its opposite | Route reverses | Lamp preserved |
| Replace both | Original route restored | Lamp preserved |
| Replace the lamp state | Same route | Lamp answer changes |
| Same-value donor or sham | Same route | Lamp preserved |

Each event may occupy multiple frames. Keep the evidence window explicit. Compare three interventions: a valid alternative input followed by full replay, a replacement at the time of the event followed by downstream recomputation, and an isolated change to the stored representation at decision time. Later tokens can carry redundant evidence. An isolated replacement can create a state no natural history produces. Quantify those differences and show a matched natural counterfactual beside every edited state. Verify the edit touched only the intended channels and that the model actually reads that state after the edit.

Score agreement with the natural counterfactual, action reversals in the correct direction, double-edit restoration, lamp specificity and changes in continuous scores. Report all eligible pairs and a separately defined baseline-correct analysis. A constant policy passes restoration and invariance trivially. Require joint success on both single reversals and restoration for the same group. Include matched perturbations, same-value replacements, and unrelated-token replacements. For a serial model without addressable tokens, identify the nearest valid intervention and disclose its scope.

Revisit the old door gate in the same framework. Finish the feasible missing standard and large-sign comparisons. Establish which architectures expose a faithful hook. Match the number of modified keys, total penalty and original magnitude distribution where feasible. Compare correct, wrong, permuted, native, and no-glimpse conditions. Show the price paid on convergent and stationary cases. Recover per-scene rows and attention diagnostics. The no-glimpse trajectory is a retention proxy. Measure the state immediately before the glimpse separately.

## 6. The flagship experiment | Same odds, same clue, different answer

This is the highest-priority new scientific idea. Build the symbolic version and a human-readable replay early. The mechanism is related to inference over permutations. Investigate earlier work before making any priority claim.

### Ground identity first

In v1, exchanging both door appearances and internal names can preserve every camera pixel and change the internal A/B answer. The physical bay remains identifiable. Keep v1 as the historical route benchmark. In a versioned new environment, show the camera each unique sign in a neutral inspection area. Define identity by its order in that reference sequence. Randomize placement afterward. Ask identity questions by offering the reference images in newly randomized positions. Query branches must be read-only copies of the saved state. The operational policy must never see the answer to a diagnostic question. Add automated relabeling tests.

### Three doors on a carousel

Let A, B and C denote the three reference signs. The model sees their cyclic order on a carousel, either A → B → C or A → C → B, from a neutral viewpoint. The start of the displayed cycle is randomized. During occlusion the carousel turns by a uniformly random offset. All motion traces, sounds if any, timing, shadows and textures that could reveal this offset must be controlled. The model then sees a flash at bay 2. A later photograph identifies the object occupying bay 1 at the exact time of the flash. A further independent rearrangement can determine where the repair cart must go now.

For the simplest case, enumerate the possibilities in bay order:

| Earlier observed order | Equally likely arrangements at fault time | Probability A, B, C jammed before clue | Identical later photograph | Jammed object |
|---|---|---|---|---|
| A → B → C | ABC, BCA, CAB | ⅓, ⅓, ⅓ | A occupied bay 1 | B |
| A → C → B | ACB, CBA, BAC | ⅓, ⅓, ⅓ | A occupied bay 1 | C |

Every object has the same probability of occupying each bay in both histories. Their **joint possibilities differ**. A model preserving only the table of individual object-to-bay probabilities has lost information needed for the update. A tiny algorithm remembering cyclic order can solve it. Implement that cheap algorithm and report its performance. The demonstration alone cannot establish that a neural network represents a full probability distribution over permutations.

With identities indexed from zero, a hidden offset r and direction s in {+1, −1}, the identity at bay i is (r + s·i) mod 3. A clue that bay j held k makes the fault identity at bay f equal to (k + s·(f − j)) mod 3. Independently verify this formula by enumerating the compatible worlds. For the decisive paired test choose f different from j. Across all three fault bays, both distinct clue bays, three clue identities and both earlier orders there are 36 elementary cases before varying final positions and nuisances. Include f = j as an easy control.

**Two complementary forks are required.** For the same early order and fault, save one state and vary the possible later photographs. For opposite earlier orders, keep the fault, later photograph and final arrangement pixel-identical and compare the two separately constructed states. The second test necessarily uses different earlier histories. In each case save the actual model inputs, verify expected pixel differences and prove that the required answer changes.

Use a **repair cart** that must reach the one jammed door. Two safe doors would otherwise make a wrong identity compatible with a successful route. At the intermediate time ask which sign jammed. Before the independent final reveal, the physical destination should still be unknown. After it, execute the repair decision. Keep the original two-door safe-cart scores separate.

### Specify the correct comparison populations

A system that receives the photograph and knows the flash was at another bay can exclude the photographed object. On that slice, guessing between the two remaining objects succeeds half the time. Unconditional one-in-three chance is the wrong reference for that comparison. Derive every partial-information ceiling by enumeration. Distinguish a model that forgets earlier order but knows the one-to-one rule from a restricted updater that retained only marginal probabilities. State exactly what the restricted algorithm can carry. Verify that its implementation has no hidden route around the restriction.

Test previous-order only, flash only, photograph only, final view only, all evidence except order, all except flash and all except photograph. Hold out combinations of reference patterns, starting order, fault location, clue location, final permutations, motion delays and nuisance appearance. Include a randomized-order control where the early view genuinely cannot help. The expected behavior there is residual uncertainty.

### Make memorization difficult

The smallest paired task admits a one-bit orientation shortcut. Vary the photographed bay, faulty bay, reference ordering, starting point, camera direction and final permutation independently. Include a direct cyclic-order algorithm. Teach the basic case before testing new combinations. Then implement **one** decisive extension:

- Four or five objects whose actual cyclic order is freshly sampled from many possibilities. Show the physical order using local overlapping views. Ask about an object a variable number of positions from the photographed one. Hold out compositions of relative displacement, object identities and order. Use a variable-size output or reference-image selection head so testing an extra object is meaningful.
- Alternatively, add a visible exchange of two neighbors before the unknown rotation. Train on single operations and test unseen compositions. A reliable solution must preserve and update more than one orientation bit. Verify solvability and identifiability after every operation.

If the ordinary model solves every clean case, make the harder test about memory under distractors, occlusion or bounded context, with a full-history baseline. If it fails, use exact event inputs and matched visual readers to identify which stage broke. Avoid expanding into more scenes until the first result has a clear interpretation.

## 7. Build a serious model comparison

I want at least one action-conditioned RGB world model that predicts future images, receives no hidden simulator state at inference, and produces a testable decision. Keep a supervised sequence classifier, a fitted diagnostic reader, and a world model with an auxiliary decision objective separately identified.

Use the minimum model set needed to answer the central question:

1. Exact posterior by enumeration, a cheap relational algorithm, and a visual version with explicit event extraction. Report component errors.
2. A strong ordinary full-history Transformer with adequate context, plus a recurrent or fixed-budget memory baseline. Include the original tagged model as a historical anchor. Train the ordinary comparator competently before interpreting failure.
3. A model restricted to independent probabilities or premature hard assignment, with its state and access precisely documented.
4. A model retaining relational evidence or multiple consistent assignments. Begin with exact alternatives for small problems. A candidate implementation stores an event at an observed bay, a visual representation of the ordered objects, and weights on compatible mappings. Each observation contributes evidence to reweight those mappings. Predictive outputs marginalize over possibilities. Make explicit which operations are programmed, which are learned, and whether the prior is known.

An important alternative is a compact memory of observed relations plus learned retrieval when the query arrives. It may be cheaper than maintaining explicit hypotheses. Test it if the two approaches make distinct predictions or have different scaling costs. If they are equivalent in this setting, say so.

Use a supervision matrix in the paper. Record the exact RGB inputs, sequence length, event labels, timestamps, masks, query labels, identity labels, auxiliary objectives and ground-truth geometry available to every method during training and inference. Give the strongest generic model the same privileges in the main comparison. Provide both predictive quality and decision quality. Report model and trainable-head parameters, total transitions, unique underlying histories, tuning trials, compute, peak memory and inference cost. A structured method may encode the right solution by design. Its value must be visible in transfer, data efficiency, calibration, robustness, or computational efficiency.

## 8. Let the model decide whether to look again

If the clean paired test is reliable, add an active-information experiment that naturally follows from it. In some worlds the recorder photograph is blurred or missing. In others it is clear. Give the cart a choice to commit or pay a known time cost to view one of two additional records. The records should sometimes be redundant and sometimes resolve exactly the uncertainty that remains.

Aim for a second striking pair. Two agents have the same current confidence about the damaged object and face the same inspection costs. Earlier evidence makes different records useful. A fixed confidence threshold cannot choose the correct record in both. Construct this pair with the exact solver first. Prove by enumeration that the two optimal actions differ, including inspection cost. If this pair is infeasible in the chosen generator, give the reason and use a simpler verified inspection test.

For a one-step inspection, compare the best expected utility available immediately with expected best utility after each possible observation minus its cost. For repeated inspection use a finite horizon and exact dynamic programming for small scenes. Publish the utility table. Include always inspect, never inspect, random, confidence threshold, ordinary learned policy and exact planner. Report success, cost, net utility, regret, and the choice of what to inspect. A system given an analytic planner gets that credit explicitly. Show one trajectory where inspection pays, one where it wastes time, and one honest failure.

Use known observation reliability, an uninformative clue and at least one intermediate reliability. Score distributions against exact posteriors with a proper score. If one jam is guaranteed, a model restricted to one jam receives a structural advantage. Measure the joint assignment or query predictions that actually distinguish the competing histories. A constant one-third answer before the clue is a mandatory baseline.

## 9. Make the result difficult to dismiss

Write an experimental plan with predictions and falsifiers before selecting the next models. Preserve an exploratory log of design changes. Use fresh versioned development ranges after inspecting all registered splits. Protect historical A–D artifacts and the latch range beginning at 7,900,000. Keep any new reserved evaluation sealed until the design, weights, code, thresholds, sample size, runner and owner authorization are in place. Continue all development, pilots, writing and rehearsal autonomously while that decision is pending.

Choose a short list of primary claims. My preferred behavioral measure is the proportion of matched opposite-history pairs for which **both** actions are correct under the same late evidence. Report the component episode accuracies, any reversals, correct reversals, intact unrelated facts and performance after both histories are intentionally made equivalent. Decide before confirmation whether the main test is a capability threshold or an advantage over a matched baseline. The latter requires a justified meaningful effect and a paired uncertainty interval. Do not make every exploratory question a co-primary hurdle.

Use development variance to size the comparison. Aim for at least five independently trained seeds for central learned comparisons if resources permit. Separate training-seed variation from uncertainty over scenes. Pair models on identical generated worlds, keep all branches and nuisance variants of a base scene together when resampling, and report how intervals were constructed. Treat repeated frames, queries and replays as dependent. Report each seed, the aggregate, effect sizes, counts, denominators, exclusions and failed fits. Qualify small-seed claims.

The confirmatory runner must reject mismatched checkpoint hashes, code drift, incomplete groups, duplicate IDs, missing branches, mixed cohorts, unexpected settings and changed scoring definitions. Include a clean development-only rehearsal, independent scoring from saved rows, test cases that fail each criterion separately and an untouched historical reproduction. For floating outputs specify tolerances where justified. Record raw probabilities and continuous margins before rounding. Store every result needed for a CPU-only reconstruction with package versions, commands, source revision and hashes.

## 10. Read the closest research before writing the novelty claim

Investigate retrospective hypothesis disambiguation, Bayesian smoothing, multi-object data association, perceptual aliasing, partially observable control, predictive state representations, belief-state probing, causal interventions in sequence models, object-centric video memory, compositional generalization and value of information. Start with the papers and projects below and follow citations forward to current related work.

- [Hypotheses Disambiguation in Retrospective](https://indelman.github.io/ANPL-Website/Publications/Shelly22ral.pdf)
- [Probabilistic data association starting point](https://arxiv.org/abs/1909.11213)
- [iSEE project](https://insait-institute.github.io/iSEE/)
- [Active perception starting point](https://roboticsproceedings.org/rss09/p19.pdf)

Verify titles, authors and what each method actually does from primary sources. Search directly for counterexamples to our proposed contribution. Build a short overlap table covering observations, ambiguous histories, whether marginal beliefs match, interventions, action consequences, and transfer. Identify the closest existing experiment and explain in two sentences exactly what additional question ours answers. Classical inference already handles many of these cases. One plausible contribution is a controlled, reproducible way to measure whether RGB world models retain relationships needed for later decisions. A new algorithm deserves a headline only if it earns one in matched comparisons.

## 11. Write one excellent paper

Working title: **Afterimage — What must a world model remember for a later clue to matter?** A shorter candidate is **Afterimage — Same Odds, Different Decisions**. Let the final results determine the title. Keep the existing research identity, authorship, prior-version history and bibliography accurate.

Build the argument around the reader's experience:

1. Open with the paired three-door puzzle if it works. Let the reader make a prediction before revealing the answer. Explain in ordinary language why the probabilities can agree even though the correct later decisions differ.
2. Ask what visual revision requires in the simpler setting. Use C/D to show why evaluating only the visible passage hides damage elsewhere. Present the fixed heading alternative in the same section.
3. Let the doors move. Show that a readable sign and a correctly updated hidden answer can come apart. Include the intervention and its collateral effects.
4. Present the two-door latch failure and frozen-checkpoint rescue. Show the trained and random controls side by side. Trace which information survives and how a decision is obtained.
5. Return to the opening puzzle. Define the two sets of compatible worlds, why the histories require different updates, which shortcuts fail, and how ordinary and structured models compare. Make the strongest transfer or inspection result the culmination if it changes the conclusion.
6. Close with a precise statement of what the model can do, what was engineered into the task, and which plausible explanations remain.

Edit by subtraction as well as addition. Move rotation history, extended A/B analyses, exhaustive tables and architecture minutiae to a coherent supplement. Keep the inconclusive historical verdict findable. The main text should read as one argument. Avoid turning experiment dates, branch names, seed shorthand and internal milestone labels into narrative. Keep the same vocabulary for objects, positions, events, observations, model outputs and readouts. Define a term through a concrete episode before using its mathematical form. Write the abstract last with actual effect sizes and scope.

### Visual standard

Build the figures from deterministic simulator recordings and saved model outputs. Give every showcased trajectory an ID, selection rule and matching raw trace. Preserve pixel truth inside the camera panels. Place annotations, hidden ground truth and estimates in clearly distinct regions. No manufactured successful outcomes.

- **Opening figure:** two aligned history strips, equal pre-clue probabilities, the identical late photograph, and different correct repair destinations. A reader should understand it in ten seconds. Show the actual earlier relations at legible size.
- **Evidence figure:** the locked update trade-off and moving-door result. Mark which results are exploratory. Include uncertainty and actual counts.
- **Mechanism figure:** a single trace showing observed inputs, stored evidence, the native prediction, an intervened prediction and the actual selected trajectory. The current contact sheet shows the reference route even for failed choices. Correct that ambiguity explicitly.
- **Main comparison:** per-seed points, matched differences, reference ceilings and uncertainty. Show the strongest simple baseline and the failure case that most limits our interpretation.
- **Final replay:** a short silent-friendly video and an interactive or step-through local replay if practical. Let viewers pause, choose, see the model's answers and compare both futures. Show a real failure alongside a real success. Keep ground truth hidden until the choice. The viewer should be able to tell what information the model had at every instant.

Use consistent colors and shape cues, restrained annotation, readable legends and a clear visual hierarchy. Avoid tiny text and tangled arrows. Test grayscale, chapter transitions and actual column width. Use vector charts, nearest-neighbor enlargement for low-resolution camera data and a cross-platform font fallback. Inspect the compiled PDF page by page, including the supplement. Check clipping, math, references, cross-links, units, denominators and every numerical claim against generated tables. Recompile the source bundle from an empty directory and run the public reproduction instructions independently.

## 12. Execution order and handoff

Work in small reviewable commits. Keep long runs resumable. Log wall time, throughput, device, memory and checkpoint integrity. Benchmark one complete short run before launching a multi-seed sweep. Avoid regenerating the large training stream until the frozen experiments justify it. If the CPU is the limiting resource, cache features, vectorize balanced alternatives and spend accelerator time on updates that require gradients. Verify optimized paths against direct simulation. Preserve existing raw data and keep sensitive local information out of public artifacts.

At the first milestone give me the independent reproduction, the full-history reader comparison, a calibrated or mirrored decision audit, the exact three-door truth table, one real paired replay, and the strongest explanation the data support. If one is pending, state its status and continue. At subsequent milestones give me changed evidence, the actual comparison, the strongest counterargument and the next test you are running. Avoid progress messages that repeat a queue without a finding.

If the work spans sessions, keep a concise handoff with the active commit, exact commands, completed results, pending jobs, paths, failures, unresolved decisions and the next executable command. Continue with the most informative open question. Preserve the distinction between written code, executed experiments, reproduced results and hypotheses.

The final package should contain one polished PDF, a clean buildable source archive, replay assets, the experiment code and tests, machine-readable results, a CPU verifier, a model and data inventory, a claim-to-evidence table and the remaining limitations. Leave public release and submission to my explicit direction.

**Start now. I care most about whether the same later evidence can rationally mean different things because of what an agent remembers. Make that visible to the reader, make it measurable in the model, and make it possible for another researcher to prove us wrong.**
