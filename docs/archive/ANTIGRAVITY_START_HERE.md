> **Historical document.** For the current project, see the [README](../../README.md) and [contributor guide](../../CONTRIBUTING.md).

# Afterimage | Continue the research from zero context

**Current entry point, 16 December 2026.** Read the [durable continuation guide](../ANTIGRAVITY_RESUME.md) for the physical-record pivot and verified pre-pivot archive. This assignment below documents the preceding research snapshot.

**Assignment from the project owner, 15 December 2026.** You are taking over Afterimage as the primary researcher, experimenter, scientific critic, engineer and paper editor. You have no previous chat context. Treat this document as a self-contained work order. Read it through the final section before launching long jobs. Then do the work. I want a serious, ambitious, scientifically defensible **single paper**, readable by someone seeing the project for the first time.

The project name is **Afterimage**. Use that spelling. The working paper is *Afterimage — What Must a World Model Remember Before It Knows the Question?* Keep the byline already in the paper. The research snapshot this assignment describes is `a7c07c1` on the local branch `codex/integrated-paper`. Later handoff commits and research descendants are expected. Do not rewind to that hash.

## 1. The question that holds this project together

Imagine a cart in a dark building. It glances down a side passage. It turns back and sees a wall. Its next photograph might correct its belief about the wall, while saying absolutely nothing about the passage behind it. Later the building changes. Doors move, signs are repainted, lights give misleading answers and the cart's own camera or motor may fail. What history must it retain to make the right decision when it finally learns what somebody wants to know? How can it choose an experiment when it also doubts the equipment used to run the experiment?

The central idea is that **two histories can look equivalent for the current task and require opposite answers to the next question**. A model can forecast familiar images, choose an excellent action and still be wrong about how the world works. A new observation can make an old distinction useful. A carefully chosen intervention can expose that distinction. Sometimes no available action can expose it. We want to show all of these cases, explain which is which, and test whether a learned agent can approach the achievable limit.

Use the same experimental discipline throughout. Construct histories that share the visible present. Control exactly what changed. Ask a second question or offer a different action. Derive what a model retaining only a proposed shortcut could possibly achieve. Measure the actual learned model. Intervene on its memory or the evidence it receives. Carry the most revealing failure forward into the next experiment. Keep returning to the opening question.

The immediate frontier is this.

> Can an agent learn from what it sees after acting, compose a useful diagnostic experiment when it doubts its own instruments, and preserve enough information for a question revealed only after the experiment? Can it learn when further tests are pointless, when an entirely different intervention is needed, and when to resume acting after an apparent failure?

Our strongest new demonstration concerns a small finite prediction problem. The next contribution should join adaptive experimentation back to the original memory question, test whether it changes real simulated decisions and progressively remove the scaffolding. A result that isolates an impossibility or a shortcut can earn its place in the paper even if a large model fails. Do not pursue an attractive percentage by quietly simplifying the evaluation.

## 2. Land in the right workspace before touching anything

Use the existing Windows checkout `C:\Users\abhin\afterimage`. Local work matters. The remote is `https://github.com/Weptune/afterimage.git`. At handoff the integrated branch has no configured upstream and no local remote-tracking branch contains the research tip. The local `main` was an earlier latch snapshot. The older `codex/dream-study-handoff` contains valuable early work. Neither is the current research tree. Do not assume a new clone, branch checkout or TeX archive contains everything. There is also another registered worktree. Avoid switching it.

Run these read-only checks in PowerShell and record the actual results.

```powershell
Set-Location -LiteralPath 'C:\Users\abhin\afterimage'
git rev-parse --show-toplevel
git status --short --branch
git log -10 --oneline --decorate
git branch -vv
git worktree list
git merge-base --is-ancestor a7c07c1 HEAD
$hasResearch = ($LASTEXITCODE -eq 0)
$hasResearch
Test-Path -LiteralPath 'paper\unnamed.tex'
Test-Path -LiteralPath 'docs\evidence\unnamed-states\sequence-1.npz'
Get-Command tectonic -ErrorAction SilentlyContinue
```

If the ancestor check fails, first inspect the actual files and local branch history. A transfer or squash might have changed hashes. Find the integrated checkout and compare the latest evidence and manuscript before proceeding. If only an old clone is available and the required files are missing, report exactly what is missing and what you can still verify. Do not recreate undocumented outcomes or regenerate old locked worlds. Preserve existing changes. `CLAUDE_AFTERIMAGE_NEXT_CYCLE.md` and `Claude outputs/` were already untracked here. Leave them alone. Avoid staging unrelated files or deleting local outputs. Use explicit paths in Git. Keep new milestones on the integrated branch if this is still the correct checkout.

Operate autonomously on local development work, including writing code, running experiments, testing, local commits, maintaining logs, editing the paper and rebuilding it. No remote publication, submission, paid service, branch merge, destructive cleanup, release or new locked evaluation is authorized by this prompt. Do not keep asking me for approval on ordinary reversible research choices. If you find an ambiguity you can resolve from the data, resolve it and record the rationale.

## 3. Read in this order and avoid the historical traps

1. Read this document, [current status](STATUS.md) from the top, [paper guide](../../paper/README.md), [evidence map](../AFTERIMAGE_EVIDENCE_MAP.md) and the [claim ledger](../CLAIMS_LEDGER.md). This project has multiple generations of instructions. The top of STATUS supersedes earlier status blocks.
2. Read [main.tex](../../paper/main.tex) to see the actual order, then the [paper](../../paper/main.pdf) or the included TeX files. First pass through pages 1–6, 13–20, 25–30, 49–60, 62 and 67–72. Read the intervening sections before changing their interpretation. Page 2 is a linked guide. Page 67 is an evidence index. Appendix K explains the latest methods. Page references use the 72-page research snapshot and will move as you edit. Use labels in the sources as stable anchors.
3. For the next code changes start with [unnamed states](../evidence/unnamed-states/README.md), [the staged plan](../UNNAMED_STATES_PLAN.md), [physical tests](../evidence/physical-audit/README.md), [image-based diagnostics](../evidence/visual-diagnostic/README.md) and [the fallible reference](../evidence/fallible-reference/README.md). Read the scripts in section 7 and their tests. Trace how a particular board becomes a chosen command, an observation, a posterior and a scored action.
4. For the motivation read [questions after training](../evidence/second-question/README.md), [memory and action](../evidence/memory-action/README.md), [calibration](../evidence/active-calibration/README.md), [active rechecking](../evidence/active-recheck/README.md) and [scale](../evidence/visual-scale/README.md). Follow each file's plan links if available. Read [A/B](../evidence/confirmatory-final/README.md) and [C/D](../evidence/confirmatory-r3-cd/README.md) for the exact earlier verdicts.
5. Search [RESEARCH_LOG.md](RESEARCH_LOG.md) by experiment name and commit. It spans different eras and ordering conventions. [DECISIONS.md](DECISIONS.md), [KNOWN_ISSUES.md](KNOWN_ISSUES.md), [ATTRIBUTION.md](../../ATTRIBUTION.md), [old related work](../RELATED_WORK_NOTES.md), [older comparison matrix](../related_work_matrix.md), [wall study](../wall_memory_study.md) and [upstream audit](../upstream_audit.md) are useful when checking provenance. Check actual files, tests and archived rows for any quantitative claim.
6. Old instructions in GEMINI.md, CLAUDE.md, HANDOFF.md, HANDOFF_SAME_ODDS.md, PROJECT_PLAN.md, PROGRESS.md, older prompts, archive folders and docs/paper_draft.md describe previous starting points. Some refer to main, a different branch, an obsolete protocol, or a once-pending run. Preserve their historical value. Do not execute a historical assignment as your current assignment. The current paper lives in `paper/main.tex` and `paper/main.pdf`.
7. Do not spend the context window loading bulk JSONL or thousands of predictions. Inspect schemas and small examples with Python, compute summaries programmatically and write down evidence paths. Use the evidence map to recover details as needed. Never treat an assistant progress message, including this one, as stronger evidence than a saved result or an independently reproduced calculation. When sources disagree, locate the version, measurement, denominator, intervention, cohort and model responsible before changing any prose.

## 4. Ground rules for interpreting the story

- **A world model** predicts some consequence of an action or future observation. This project contains several kinds of model. It is not a claim that one network trained continuously from the first maze to the final experiment. Identify the architecture and training signal for each result.
- **A pair** often means two histories with indistinguishable later inputs and different correct answers. Pair accuracy commonly requires both answers to be right. A constant deterministic answer can score half the individual trials and zero pairs. Check the scorer for the precise unit. Two branches or repeated draws on the same board are dependent.
- **Available versus used information.** A reader trained after the fact can expose a stored fact. A causal claim about use requires an intervention, a change of action, or a similarly direct test. A correct native action, a probe, a hand rule and a symbolic oracle are different results.
- **Supplied structure.** Describe exactly what is given, trained, discovered or supplied only for evaluation. Important examples are timestamps, camera crops, correspondence between tiles and commands, event symbols, candidate locations, known symmetry, informative action objectives, repair labels, possible faults, the known chance of a check succeeding and the output readout.
- **Unidentifiability.** If two hidden causes give identical conditional distributions of observations for every accessible action after every shared history, the entire transcript of any adaptive policy has the same law under both. An equal-prior forced binary cause decision is then capped at one half. Predicting the next observable event can still be easy. The cap changes with priors, abstention, scoring and additional actions. Establish model equivalence over the actual observation space before claiming this result.
- **Kinds of evidence.** Exact finite enumeration, a proof for a specified process, a model trained on a development generator, a post-hoc diagnosis and a locked empirical study have different scopes. Preserve that distinction on every table, figure and public statement. The more recent door work is exploratory. An exhaustive calculation can be exact for this simulator without demonstrating broad generalization.

## 5. The research history, including the results that changed our minds

Use [the evidence map](../AFTERIMAGE_EVIDENCE_MAP.md) for individual folders, quantitative sources and the corresponding TeX files. Each stage is a reason to do the next one.

### 5.1 Can we make a stored memory change a forecast? Page 3

We began with action-conditioned visual prediction in small rendered environments. Low image error did not tell us if the important wall had been remembered. In a pair of mazes the initial side views differed, the current front view was identical and the model had to turn back in darkness. Normalizing a saturated observation head removed saturation. Matching training clips to the entire look, return and blind prediction still gave 8/16 at each tested delay with seed and 4,800 transitions matched. Different states need not produce different decisions.

A turn-indexed bank with 24 bearings solved 256/256 selected recipient worlds in three learned-code runs. Replacing just the recurrent state left this intact. Replacing just the visual bank changed it to 0/256. A full-image geometry baseline also solved it. The bank clears on translation. This is strong local intervention evidence for a stationary camera memory. It leaves open the harder problem of updating a now-invalid memory.

### 5.2 Can a corrected error come back? Page 4

Old files use the terms dream, contamination, transplantation, persistence, recontact, dark and redark. These refer to model-generated state, substituting history, a deliberate persistence control, a real observation and prediction without fresh vision. Do not anthropomorphize them. The original five training checkpoints were unavailable. Later GRU work used replacement fits and reused some development worlds. A whole donor swap can change more than one predicted fact. A matched-history test needed independent calibration and equal-size orthogonal shams after a naive random comparison shifted the readout just as much. Direct recontact did not give compelling ordinary GRU contamination evidence. Effects could reappear later in darkness, particularly with Transformers.

Keep natural recurrence separate from a donor intervention, and a stationary wrong-forward decision separate from an executed collision. The moving test used 20 simulated actions and scored both avoiding collisions and making progress. A stalled cart can avoid all walls. One cannot infer that a particular naturally returning error caused a collision from parallel branches.

**Locked A/B completed. Overall UNREPLICATED_OR_INCONCLUSIVE.** Recurrence passed in both. The gated model had 4.15% and 3.45% recurrence against 19.60% and 23.80% ordinary, 16.40% and 20.05% matched training without gate. The denominator is all 400 worlds per cohort, five training seeds. The navigation endpoint on 200 pairs per cohort missed criteria. All-pair changes in percentage points were −3.80/−6.40 ordinary, −1.90/−5.30 matched and −4.50/−3.10 gated. Large effects on conflicting donors cannot rescue the registered verdict. See `docs/preregistration_draft.md` and `docs/confirmatory_v2_manifest.json`. Treat the historical `docs/final_freeze_manifest.json` separately.

### 5.3 What should a new observation overwrite? Pages 5–6

A global reset can throw away useful information in poor visibility or erase a side passage the returning front image never shows. Training introduced visibility estimates, degraded recontact and longer turn-and-return curricula. At the junction the prior front view can be wrong while the side memory is useful. Test two branches after one update. A model that maximizes front accuracy can perform worse on both answers together.

**Locked C/D completed. CONFIRMED, 8 of 8 criteria per cohort.** With 128 layouts and five seeds per cohort the selective gate got both answers right in 74.06% and 71.56% versus 47.81% and 48.28% for the global one. The selective model's front-only accuracy was lower. A fixed heading rule later reached 68.6% versus 67.0% learned on separate development data. Earlier-view substitutions during training rewarded heading. The gate is not established as a general detector of contradictions. See `docs/preregistration_round3_cd.md` and `docs/confirmatory_r3_cd_manifest.json`. This motivated moving doors.

### 5.4 Does the cart follow a location, a colour or an identity? Pages 7–13

Two doors can trade bays while vision is absent. A returning view can correct one door while the other remains hidden. Changing signs, repainting and partly covering stripes separate recognition from location. The learned identity matcher reached 97.6% against 97.1% stripe alignment and 50.3% colour on partially covered signs. The difference against the strong simple method was uncertain. The route replay uses supplied steering. A sequential pilot still struggled to retain or use relevant information. Do not turn it into a multi-seed success.

In the two-door latch test, a fault flashes, doors can exchange, and a recorder supplies earlier identity information. We want the intact passage. The frozen pixel model always chose left and got 50% of 768 episodes. Separately fitted readers could recover several necessary facts, and a rule combining aligned readers reached 93.4%. Other rescues use privileged labels or known times. Recolouring exposed a blue-channel shortcut. A three-door pixel predictor later failed to depict the effect of repairs even when a scorer with true outcome images succeeded. Poor forecasts need not tell us which part of a memory failed. In the later puzzles the job changes to repairing the jammed door.

### 5.5 What information actually survives hidden motion? Pages 13–20

The formal spine is the distribution over arrangements after a known uniform hidden group action. The mass assigned to each orbit suffices to reconstruct that distribution under the assumed law. This mathematical fact and the limits of marginal representations have prior art. The contribution here is their use to build controlled pairs, readout tests and memory interventions.

On the three-door carousel, a hidden rotation removes absolute orientation but preserves circular order. Individual door probabilities can agree while a single photograph makes different repairs correct. Across three folds and five initializations the structured visual filter solved 2,160/2,160 held decisive pairs and its marginal projection solved none. Inputs and supervision differ among filters, symbolic models, image Transformers and recomposed predictions. Keep the fold breakdown. A comparator that also fails familiar combinations tells us little about generalization.

With four doors, even versus odd permutations let all single-door and pairwise probabilities agree. The same two photographs can demand opposite repairs. A visual filter with a supplied state space, timing, crops and update structure solved 1,152/1,152 held pairs across six folds at one initialization. Retaining only pair tables got zero pairs. Compact parity sufficed in the clean construction. A second initialization on fold zero reproduced that comparison. Watch the subtlety that an arbitrary committed arrangement can encode a class bit even if it is a poor probabilistic belief. Check `paper/s6_mechanism.tex`, `paper/numbers.tex`, `docs/evidence/fourdoor-development/interventions/` and learned-law runs before making claims about a representation. The reserved test in `docs/PROTOCOL_DRAFT_fourdoor.md` is still a draft.

### 5.6 How much confidence should memory preserve? Which photograph should it buy? Pages 21–26

With uncertain clues the first vote and its reliability both matter. For one specified task a full posterior gives 82.5% overall accuracy and 70% on conflicts. A vote alone gives 75% and 50%. The best one-bit code for overall accuracy reaches 78.75% and 60%. That 60% is not a universal conflict ceiling. A different code attains 70% on conflicts at 65% overall. Later message-capacity experiments vary the future question. Always name the utility being optimized.

The first active split accidentally allowed a shortcut using flash and offered cameras. High inspection accuracy could coexist with poor final repair. Rebuilt pairs have identical later instructions, flash and offer, while two changed old connections reverse the useful photograph. Training has zero or one exchange and evaluation uses two distinct exchanges, with 5,760 matched pairs per model sharing factors. Five learned routing systems reached the 0.90 optimum at price 0.10. Rounded operators also supported the tested longer compositions. Only 4/30 operators exactly matched their physical moves, while all 30 preserved the task-relevant pairing. Exact event symbols and visual replay involve different levels of supervision.

### 5.7 Ask a second question after training. Pages 27–33

Ask which original slot now supplies a bay. The best lookup on the rounded state after two exchanges scored only 26.7–33.3%, despite optimal inspection. Unrounded states allowed perfect lookup on the same finite grid. That leaves robustness and unseen generalization unresolved. The 24 moves fall into six groups of four for the inspection task. Six physical labels, one per symbol, disambiguate the right representatives given the symmetry and group information. Deliberately wrong calibration can preserve perfect inspection value while changing physical answers. The visual version depends on registration, supplied event syntax and supervised components. A three-degree camera shift can disrupt the setup.

Compound measurements can identify all 4,096 wiring tables with six chosen checks. Nine are necessary and sufficient for worst-case correction of one false reply under this measurement model. Two errors can break it. A small learned tick reader and a hand rule both worked on new angles and both suffered from cropping. This sequence motivates evaluating the reliability of the diagnostic device itself.

### 5.8 What if the source of evidence is broken? Pages 34–39

A chosen observation improved exact wiring recovery under clipping from 44.84% to 90.52%. A frequency monitor can notice some faults yet miss swaps that leave a uniform population unchanged. Occasional trusted comparisons can help. Checking whether an earlier correction is still necessary reached 95.71% in the first 32 episodes after an unexpected repair in the designed study. A sparse learned controller reached 61.00% against 50.78% with random fields at the same purchase events, but a common-label control tied it. Identical healthy pictures can provoke the same wasteful checks. Across 30 width runs from 705 to 530,433 parameters, forced one-check accuracy stayed 62.24% near the 64.34% known-direction expectation. Width changed whether the agent bought the check. This does not settle scaling in the visual tasks.

### 5.9 Did small networks cause the limitations? Pages 40–44

The 112K recurrent model on the focused latch prediction improved from 49.90% after 600 updates to 100% with six times the updates. The largest 30.6M model saw three selected frames. Neither experiment establishes full-video scaling. Full images, normalization, frame selection, a plain image objective and paired intervention training give different results. Preserve all inputs, labels and budgets in comparisons. With temporal summaries and matched intervention targets some models recovered the intended behaviour without supplied event timestamps.

A 32-bay transfer failure could be localized by swapping the inspection policy versus the repair network. The old RGB repair head with the new policy reached 99.96%. The reverse exchange left it at 75%. There were only two plausible targets in that study. Increasing the number of distractors differs from increasing genuine ambiguity.

### 5.10 More suspects and an unreliable reference. Pages 45–48

Later experiments increase to 16 plausible targets among 32 bays. When a reference can reverse its answers, two candidates can leave truth and polarity indistinguishable. A door already known to be wrong becomes a useful control. A separate controller with supplied candidates and up to four checks scored 94.65% on both 90% and 10% truthful instruments at .03 per check. In the changing two-target task, exchanging check schedules lowered net reward from .706 to .686. A random device can waste money. A device stuck on no passes every negative control. A comparison must have some way to disagree with the fault being tested.

### 5.11 Can images reveal which checks repeat one another? Pages 49–51

A 36 by 36 RGB board has a record tile and eight doors. A repeated sign leaves two candidates. Visual networks trained on partially inspected boards learn repair and lamp forecasts. The first family averaged 90.50%. A colour-preserving network could anticipate redundancy while a planner using incomplete predictions still bought redundant evidence. A designed ordering from learned forecasts plus a joint table estimated on 8,192 additional training boards enabled a stronger search.

On 256 fresh layouts each of three fits solved 4,096/4,096 cases with at most one faulty group, then failed all 4,096 cases with a faulty majority. The opposing lamp worlds give identical responses to every available query. Replaying independent schedules at the same average spend gave 90.22% in the nominal study. The search, possible lamp colours, image registration and ordering procedure were supplied. Perfect in-family performance exposed an assumption, not universal reliability.

### 5.12 What can contradict every lamp at once? Pages 52–55

Add a physical push. A jam stays still. A free door slides with probability .8. Comparing registered before and after RGB tiles gives a bit. Costs are .03 per lamp and .24 per push in the main comparison. Correct repair pays 1, wrong repair pays 0, deferring pays .70, and every purchased observation is charged even if the agent defers. Three earlier vision models induce the same actions across 2,048 layouts and count once downstream. Sessions use 256 streams of 192 boards sampled with replacement.

A 64-board planner using working calibration solved 95.15% while pushing on 20.03% with occasional reversals. With a supplied permanent-failure hypothesis, the fifth silent push targeted a door already ruled out in ten calibration refits. The saving was small and sometimes the restriction helped. When the motor stops on board 65, lamps reverse at 97 and the motor restarts at 129, a supplied restart model defers throughout boards 97–128. A displayed motion result that merely echoes the lamps can defeat this strategy completely. We then removed the supplied hardware states.

## 6. Current frontier at a7c07c1, pages 56–60 and Appendix K

These are separate experiments with different information access. Keep them separate in future writing.

**First exposure.** Starting with working equipment only, we supplied a generic likelihood-ratio alarm and four audit policies. Testing a door expected to move once every five boards flagged all 256 hard outages by board 91, median 86, after onset on board 65. Four of 256 healthy sessions raised a false alarm. Testing the most likely jam missed every hard outage. The alarm assumes change is possible. It was not learned from scratch. With an explicit pause-and-retest response on fresh streams, all 8,192 decisions in the hidden-reversal window changed from wrong to deferred. Net reward rose .662 to .737 but 43.59% of repairs after restart were skipped, and stable healthy reward fell .853 to .802.

**Learning from repeated unlabelled malfunctions.** Random pushes in mixed streams provide only a ranked action and whether pixels changed. The learner has a generic persistent hidden Markov model, no motor labels, known hazard, repair outcome, fault identity or fault clock in this fitting step. Use 256 training and 128 validation streams of 192 boards. Fit K=1…5, 36 EM updates, three starts for K>1, lowest training loss then smallest K within one paired stream standard error of best validation loss. Three independent experience samples selected three states each. Two resemble opposite lamp interpretations. One predicts almost no movement for every rank.

On fresh uniform-action streams, thresholding the least mobile state's filtered probability at .5 after each push gave 96.75% agreement with motor availability, 93.65% sensitivity for disabled boards, 1.71% false positives. Retrospective attribution used simulator truth only after fitting. The working-only fit selected two states, shuffling within streams selected five because stream differences remain, and shuffling pairs across all positions within each split selected one. The states explain responses. A stalled motor and a frozen after-frame can yield identical records.

**Repair transfer.** We supply a mapping from new motion patterns to working-only calibration anchors with training outcomes, then use a supplied approximate planner. Entire pipeline supervision is therefore mixed. On new fixed-outage streams, working-only reward .6718, forced two-state mixed .7000 by always deferring, selected three-state .7610, supplied restart .7802. Gain against working-only .0892 with paired stream interval [.0866,.0918]. The first learned fit deferred on 49.07% overall and 35.14% after recovery. Stable equipment with changing lamps reduced reward from .805 to .778. The learned policy does not uniformly dominate. Do not mix these streams with the first exposure gate cohort.

**A ninth command.** We supplied an independent flash of an unlit lamp, visible with probability .95 through the same diagnostic camera. A stale after-frame hides both a push and a flash. Ordinary lamp readings are still accessible. Train with a quarter of actions replaced by flashes in expectation, using action numbers and change bits alone. Two independent samples selected six and four states from K=1…6. Paired push-only logs selected three each. After four silent pushes of excluded ranks both fits chose light and predicted a subsequent flash correctly in 482/512 cases across 256 matched pairs. Simply copying the last flash bit ties that accuracy. Both fits also choose a flash from their initial priors. A working motor with four slips mimics the stopped motor on the light test. A shared power failure still looks like a stale camera. Hence the fresh sequence test.

**The strongest new result.** Three checks are freely chosen, then a uniformly selected fourth command is scored by squared error for predicting whether the image will change. There are nine available commands. The four equally weighted stationary test conditions are a working motor with the first possible door jammed, working with the other jammed, stalled motor, and stale after-frame. The time-varying training process and this stationary test are different. Evaluation enumerates every possible response history exactly under this toy law. The agent chooses maximal one-step mutual information about its fitted state. That objective, command vocabulary and pixel-change detector are supplied. It typically flashes, repeats if dark, tests an excluded door if light appeared, and tests a candidate if motion succeeded. The ordering is learned through predicted consequences.

| Three checks | First fit | Second fit |
| --- | ---: | ---: |
| Three flashes | .18127 | .16808 |
| Replay a sequence independent of current answers, matched spending | .12095 | .11588 |
| Best of 729 fixed sequences with the fitted predictor | .09586 | .09282 |
| Choose each command from the previous answers | .08781 | .08612 |
| Exact best fixed sequence given the true law | .09054 | .09054 |
| Exact best adaptive policy given the true law | .07881 | .07881 |

Lower is better. Adaptive mean diagnostic fees .397, best fixed for each fitted predictor .720. Ordinary lamp costs common to all triples are omitted. The error itself contains no price term. On the restricted two-failure mixture alone the informed fixed and adaptive optima tie at .002645. Both fitted systems beat the informed fixed limit only in the specified balanced comparison. This is exact conditional on those fits and law, not a confidence interval across training populations or a proof about real cameras. The three-check experiment was added after seeing that the initial choice was also a flash. It is exploratory.

## 7. How to reconstruct the current result safely

Run the following after checking the project path. This block passed at handoff with Python 3.10.0, NumPy 1.26.4 and PyTorch 2.6.0 CPU. All 30 tests in this startup subset passed. The last broader targeted suite had 145 tests. Do not call those counts the entire historic test suite.

```powershell
$ErrorActionPreference = "Stop"
$py = ".\.venv-cpu\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& $py -c "import sys,numpy,torch; print(sys.version, numpy.__version__, torch.__version__, torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw "Check Python environment" }
& $py -m scripts.check_unnamed
if ($LASTEXITCODE -ne 0) { throw "New evidence did not reproduce" }
& $py -m unittest tests.test_unnamed tests.test_physical_audit tests.test_splits
if ($LASTEXITCODE -ne 0) { throw "Investigate baseline failures" }
```

Use the local environments as found. A CPU build reporting no CUDA tells you about that interpreter. Check `.venv\Scripts\python.exe` separately, as well as `nvidia-smi` and free memory and disk, before deciding on visual training. Inspect requirements and installed packages before making changes. Avoid reinstalling the working environment. The exact enumerations and HMM fit are small CPU computations. Favor a single GPU worker for visual pilots on limited memory. Report actual device, throughput, ETA, seed and live log. Never infer a job finished from elapsed time.

**Source map.** All paths below are relative to the repository.

| Read | What to trace |
| --- | --- |
| `scripts/visual_diagnostic.py`, `scripts/diagnostic_search.py`, `scripts/diagnostic_joint.py` | RGB predictor, hypothetical lamp views, action order and outcome table |
| `scripts/physical_boards.py` | Layouts, ranked doors, paired truth, 12 by 12 tile, discrete slide, change bit, working calibration |
| `scripts/physical_policy.py`, `scripts/physical_monitor.py`, `scripts/physical_reset.py` | Costs, basic policy, supplied equipment models, point-based planning and recovery |
| `scripts/first_encounter.py`, `scripts/unnamed_gate.py` | Working-only predictions, change alarm, audit schedules, pause and recovery |
| `scripts/unnamed_fit.py`, `scripts/unnamed_repeat.py` | Unlabelled collection, model search, forward/backward inference, shuffle controls and repeats |
| `scripts/unnamed_policy.py` | Learned-state transfer, working anchors, rank handling, action receipts, physical and camera twins |
| `scripts/unnamed_light.py` | Flash action, change-bit training logs, entropy objective and four-silence challenge |
| `scripts/unnamed_sequence.py` | Exact four-condition experiment, all triples and response branches, replay fees |
| `scripts/check_unnamed.py`, `scripts/check_physical_audit.py` | Reconstruct from stored outputs, compute exact informed bounds and bootstrap paired streams |
| `tests/test_unnamed.py`, `tests/test_physical_audit.py`, `tests/test_splits.py` | Brute-force paths, state rename, first alarm, twins, costs, calibration and data boundaries |
| `paper/make_unnamed.py`, `paper/make_physical.py` | Actual simulator frames and saved paths used for the newest plots |
| `afterimage/splits.py`, `scripts/freeze_final.py` | Historical namespaces and restrictions. Read before allocating any layouts. |

**Data conventions.** In `docs/evidence/unnamed-states/`, `observations.npz` and the repeat files store codes equal to twice the zero-based action plus the observed bit. Ranks 0 and 1 are the lamp recommendation and alternative. The other six are excluded targets. Action 8 is a diagnostic flash for the nine-action task. The paper numbers doors and ranks from one. The five-field decision receipts in the repair experiments instead store command, pushed door, change, chosen repair and lamp count. There command 0 defers, 1 is a physical-only comparison, 2 uses lamps and 3–10 add a push of rank 0–7. Value 255 means absent or deferred. Do not interchange the encodings. `sequence-*.npz` includes all 729 fixed triples and a last adaptive row. Its fifth condition is shared power loss, excluded from the four-way mean. Hidden truth, failure state, availability, switch times and future outcomes belong only in simulator and audit paths.

Follow the evidence READMEs for older checks. The ten following modules support targeted reconstruction under `python -m scripts.NAME`. Run those needed for touched results and note any missing artifact. They are `check_memory_action`, `check_second_question`, `check_calibration`, `check_recheck`, `check_recheck_scale`, `check_visual_scale`, `check_fallible`, `check_visual_diagnostic`, `check_diagnostic_joint` and `check_physical_audit`. Inspect code before running any script with write flags. Many generators have hardcoded evidence output directories. Use separate fresh directories or a scratch copy for regeneration and compare before replacing anything. Keep `--write` off the archived scorer. Some older untracked training files are absent and the TeX ZIP is a typesetting package only.

## 8. The next research programme I want you to execute

Aim for one decisive continuation. The next pages should feel inevitable after page 60. Resist adding an unrelated benchmark or a catalogue of small extensions. The instructions below are proposed development work. None of the proposed results has been measured by this handoff. You may change tactics based on evidence. Write down the change and why. Keep going through meaningful milestones while time and compute permit.

### Milestone 0 — Reproduce and challenge the strongest claim first

Complete the startup block, inspect both `sequence-*.npz` files and independently reconstruct at least one path from the original fitted initial distribution, transitions and emission matrix. Print prior, action scores, selected command, observed bit, posterior, next prior, all nine fourth-action forecasts, fees and conditional loss. Explain in plain language why the first choice alone is weak evidence, and what the independent replay removes.

Write a second small reference enumerator for the proposed extension, using separate code from the policy and original oracle. Validate against the published numbers on the original four cases before using it for new claims. For every fixed triple and each adaptive branch, weight outcomes by their actual conditional probabilities. For event rate r and forecast q, expected squared error is (q−r)² + r(1−r). Verify path masses sum to one and expected spending matches the replay. For the informed fixed optimum, enumerate every legal sequence with an optimal posterior predictor. For the informed adaptive optimum, recurse on the exact posterior over the known simulator states. Verify optimal adaptive risk ≤ optimal fixed risk with identical budgets, actions, priors and information. Include a one-action toy example and an unidentifiable example. Cross-check by Monte Carlo separately. Keep the oracle isolated from training.

Create a fresh development plan, e.g. `docs/ADAPTIVE_DIAGNOSIS_PLAN.md`. Before outcomes, record the central claim, falsifiers, distributions, budgets, estimands, seed allocations, selection rule, controls, stop rules and primary plots. Record the current Git base and hashes for input arrays. Commit the plan locally before measuring new outcomes. This is an internal development record. Do not present it as an external preregistration.

**Deliverable for your first substantive update:** actual repository and test status, independently recovered numbers, the precise failure you will test first and where the first new code or plan lives. Do not stop after sending that update.

### Milestone 1 — Find the boundary of the adaptive advantage

This is the first new experiment to run. Keep both old fits frozen. Use the exact finite simulator to ask whether the tiny advantage over the informed fixed predictor survives realistic changes of assumptions. Start with inexpensive computations. Make the new analysis a different module and folder so the old comparison stays exactly reproducible.

1. **Vary the equipment mixture.** Include the published uniform case, working-heavy and failure-heavy conditions, an asymmetric jam prior, stalled-versus-stale only, and a shared power-loss control. Sweep the total mass on working equipment from 0 to 1 with a predeclared grid. Within the failure mass vary stalled versus stale. Keep rates fixed first. Then vary push success, light success and independent noise in a separate block. Include a regime with no useful adaptive gap. Disclose precisely whether the learner knows the evaluation mixture. A comparator with the true prior is an informed bound. A frozen learner uses its own prior unless adapting from a separate prefix.
2. **Separate information from price.** Keep three free choices and the original forecast score as the primary replication. In separate comparisons apply equal action caps, equal hard monetary budgets, price-sensitive utilities, and stop/defer options. If a path spends less than its cap, account for unused resources consistently. Fixed triples are no longer an exhaustive fixed comparator when shorter plans or early stopping are legal. Recompute the appropriate optima. Distinguish a fixed list with response-dependent stopping from a fully precommitted list. For expected-budget claims consider randomized mixtures of fixed schedules on the cost–risk frontier.
3. **Is the policy using its observations?** Include uniform random, always flash, repeat the last observation, always push the most informative fixed rank, the best fixed sequence for each fitted predictor, a simple human-written flash-then-push rule, a short history lookup learned from the same data, replayed schedules from independent histories, and exact fixed and adaptive predictors. Include a simple conditional model or direct policy strong enough to fit the training data. Test a trained state model with its posterior reset, with action/answer correspondence broken, and with only frequency summaries. Randomly relabel commands consistently and check permutation handling. For each ablation name the information it removes and check it has not changed the budget or leaked the answer.
4. **Rule out seed luck.** Preserve both original models and all outcomes. On fresh development streams use at least five independent experience draws for the main replication if feasible. Cross a smaller subset with independent fit initializations so these two sources of variation are distinguishable. Evaluate every fit on the same exact grid. Avoid selecting a seed by evaluation results. Report selected K, validation loss, failure modes, first action, tree frequencies and per-fit gaps. Compare training on unlabelled mixed equipment versus working-only, pooled shuffle and within-stream shuffle where applicable.
5. **Show when the result reverses.** Report signed risk differences, such as informed-fixed risk minus learned-adaptive risk. Positive means learned adaptation beats even the informed fixed predictor. Separately report the adaptive benefit with identical fitted predictors, the cost-matched replay gap and the distance to the informed adaptive optimum. Report irreducible loss and excess loss when possible. Never divide by a zero oracle gap. Do not average away mixtures where a fixed rule wins. Exact grids have no Monte Carlo error conditional on fit. Variation over fitted policies is different.

Output a readable map showing where adapting earns its keep, where it merely matches a fixed sequence and where it loses. Mark the original four-condition point and the known tie. Use an honest zero-centred scale. If a two-line hand rule ties the system, publish the tie and use it to drive the next experiment. If the original result fails to reproduce, diagnose and correct the underlying issue, preserve both versions and revise the paper before building on it.

### Milestone 2 — Make the experiment answer a question the cart has not heard yet

This is the most important conceptual bridge. We started with memories that were sufficient for one question but insufficient for a second. Now ask whether the cart can **choose experiments before it knows which answer it will need to give**. This should connect the new sequence study directly to the earlier parity, noisy-memory and wiring experiments.

Build a minimal exact version first. A trial contains one hidden physical situation, persistent across the allowed interventions, and a history available to the cart. The cart may spend a small budget. Once it stops, freeze its internal state, fork identical copies and only then reveal a question. No new observations are allowed before answering. Keep the question identity and scoring keys out of the collection policy. In training distinguish knowing a distribution of future questions from observing the actual future question. Give the informed upper bound the same constraint.

Candidate questions, to refine before collecting data:

- Which command would visibly change the image next? Use proper probabilistic scoring. This connects to page 60.
- Which door should the cart repair, or should it defer at a price? Define a true target even during hardware failure. The original four-condition response table merges cases that differ in target. Extend the generative model to retain target identity separately from motor, camera and light state. Do not infer a repair label from a merged response state.
- If power were restored, which experiment would now discriminate the remaining candidates? Define the counterfactual transition and the channel it affects explicitly. Independently evaluate the actual outcome in a cloned simulator. Do not leak the restoration or hidden cause into the pre-question history.
- Which causes are still observationally equivalent under the current tools? Elicit a posterior or equivalence class. Where labels are unknowable, grade calibrated uncertainty or justified deferral. Avoid demanding a lucky choice between exchangeable causes.

Use an interpretable matrix crossing question known before testing, drawn from a known mixture and revealed only after testing, and a genuinely held-out question asked after training. Separate a new decoder trained with anchors from zero-shot transfer. Compare equal memory capacities and equal action budgets. Include an unconstrained history oracle, the exact best fixed plan, an informed adaptive policy, the best policy told the question in advance, a generic information-gain policy, targeted expected decision improvement, and a learned counterpart. Demand the same observation access within each comparison. Report each question separately alongside any preregistered weighted utility. A forecast Brier score and a repair reward are different quantities. Define normalization or a Pareto frontier before combining them.

Construct at least one pair of histories where the obvious current answer and current picture agree but the next useful intervention differs. Check the complete available prefixes. If they are literally identical, a correct policy cannot choose different actions without new evidence. Preserve that as a negative control. Build a positive case where the distinction is present only in earlier observations. Mask, exchange or intervene on the relevant stored state and compare with equally strong irrelevant edits and a history-blind model. Avoid placing the answer in branch IDs, action order, elapsed time, layout index or a precomputed candidate list.

A particularly valuable result would be a small exact example where an agent optimal for forecasting alone systematically chooses a different experiment from one protecting a future repair question. Search for it on development grids, then fix the construction and test on fresh draws. Compare what can be decoded with what the native policy uses. If the optimal objectives coincide under the initial design, explain why instead of claiming a trade-off.

### Milestone 3 — Render a diagnostic puzzle with no privileged change bit

Remove help in controlled steps. Maintain a matched ladder with one change at a time. Use actual simulator renders.

1. Retain clean registered images and the existing change-bit system as a reference. Audit whether previous screen regions outside the putative diagnostic area leak answers.
2. Replace the hard comparison with a model receiving RGB before and after views and an anonymous action. Begin with clean images. Then add independent illumination variation, sensor noise, distractor motion, alignment jitter, occlusion and delayed or replayed frames. Factor transport noise separately from physical failure. A stale after-frame with independently added noise must not be solved by exact image equality. Check histograms, borders, compression, timing, blank frames, action durations and random-number streams.
3. Progress from known tile crops to full images and held-out layouts, signs, viewpoints and positions. Distinguish labels for movement, an auxiliary visual correspondence loss, self-supervised prediction and end-to-end decision supervision. Preserve a strictly unlabelled dynamics condition. A frozen supervised visual rank is still supervision upstream. Explicitly name which stage has removed it.
4. Learn which variables respond to which actions. Evaluate visually grounded action-conditioned prediction and calibration before using the model to plan. Include a raw pixel-difference threshold tuned only on development training, registration or optical alignment, a frame-only baseline, a simple temporal network and a structured predictor. Compare shared encoders and matched budgets. Start small, get familiar training examples right, then scale parameters, data and updates independently. Use several seeds for conclusions.
5. Test transfer to delayed failures, correlated faults, weak hardware, intermittent recovery and shifted priors absent from training. Include one realistic condition where a new source of information should work and one in which every accessible channel is coupled and cannot work. If the observation distributions differ even slightly, characterize practical difficulty instead of declaring exact equivalence.

For the strongest version, randomize which physical command does what between sessions while preserving coherence inside a session. Distinguish a consistent global renaming check from learning an unknown new mapping. Give every policy the same allowed calibration prefix or active budget. A completely random opaque remapping with no informative experience can make the problem insoluble. Establish what can be inferred first. Report new-layout and new-action transfer separately from interpolation.

### Milestone 4 — Can it compose a new diagnostic procedure?

Move past a menu item called “test camera”. Use a limited vocabulary of mundane primitives with actual consequences in the simulator. For example, move the viewpoint, operate a switch, briefly illuminate a surface, push a panel, wait, or return to a previous view. Define exact physics, cost, duration, reset rules and observation access. Do not implement a hidden diagnostic that returns a fault class or a magic reliable sensor. Only expose primitive actions and their outcomes.

Design matched situations in which the best plan requires a short composition and no single primitive is enough. One candidate is a visible marker whose appearance can be changed with a switch, then revisited from a different heading. Another is a target that should move relative to a fixed mark if the actuator works. These are hypotheses for a pilot. Use a physically consistent renderer and a baseline that can exploit simple image registration. Demonstrate exactly which pair a composition separates. Where all observations pass through a shared stale camera, show the resulting impossibility or explicitly add a paid independent channel.

Hold out useful compositions, some primitive combinations, equipment mappings or geometry while retaining training support for their parts. Include open-loop search, a matched fixed sequence, greedy one-step information, a recurrent policy, a learned predictive planner and a small exact benchmark. Quantify whether a later action changes under a counterfactual result of the first, holding the rest of the world fixed. A sequence that was directly scripted, labelled as a named diagnostic, or memorized from training cannot establish invention. Use restrained language such as “assembled a previously unseen sequence of supplied actions” only after checking exposure and transfer.

### Milestone 5 — Turn better forecasts into better action and recovery

Return to an actual closed-loop repair problem. Primary practical question: can a cart avoid a costly wrong repair without becoming a cart that never repairs anything? Keep the original costs as an anchor and sweep others prospectively. Score unconditional correct, wrong, deferred, attempted, successful conditional on attempt, diagnostic actions, delay, missed repairs, recovery, actual resource use and net reward. Preserve a defer-only baseline, act-now, random, periodic check, old basic planner, supplied restart planner, learned-state transfer, history-independent replay, and a strong cheap adaptive rule. Compare honest information access and compute. Include stalls that begin after a successful check. Randomize onsets and recovery durations so board number cannot answer the problem.

Focus on the current 35.14% post-restart deferral weakness. Try learning the recovery hazard, modelling uncertainty about duration, and choosing retests by expected future repair value. Pair by common physical episode and action-specific randomness. Quantify how quickly the agent returns to sustained correct action after recovery, including sessions where it never resumes. Treat those as censored or report explicitly. Compare against a policy that resumes quickly but increases false repairs. Test immediately failing hardware, healthy sessions, weak and changing failures, shared power, misleading replay and the exact echo. Exposing more observations or adding a new primitive changes the old equivalence argument. Recheck it.

A strong end-to-end showcase would replay two actual episodes side by side. Identical-looking failed pushes lead to the same first test. A new visual consequence changes the next action. One cart repairs and the other waits or seeks a different source. Under a common-cause control, both should stay uncertain. Include raw images, highest-probability alternatives, action fees, truth for the reader only and a real failure case. Choose examples by a recorded deterministic rule. Show the population result adjacent to the example.

## 9. Execution standard for every milestone

**Protect data.** A/B and C/D have already been evaluated under their own locks. Never rerun, tune on, expand, relabel or overwrite them. Never generate reserved latch, carousel or four-door layouts, even for an illustration, a smoke test or a seemingly harmless seed check. The four-door reserved layout interval is 190,000,000 through 190,999,999. Consult `afterimage/splits.py` for all reserved and historical namespaces. Use the protected allocator for new layouts. Add disjoint development namespaces and tests if needed, without changing exclusions. Keep training, validation, development evaluation, model initialization and rendering randomness separate. Distinguish pre-existing reused layouts, fresh streams over old layouts and truly new layouts. Verify content disjointness where procedural generators can collide. Do not treat a seed difference as proof of visual independence.

**Make leakage hard.** Give model code a narrow interface with current legal observations and its own past choices only. Keep the simulator, logged truth and scorer separate. Never give the learner the seed, sampled failure type, true target, future responses, set of legal repairs narrowed using truth, test-specific hints or privileged action names in the unlabelled condition. Check caches and data loaders. Run negative controls with hidden variables shuffled or removed, future branches changed, doors consistently permuted, layout identifiers decoded from images, and action order randomized. Verify paired histories at the byte or distribution level appropriate to the claim. An independent evaluation reader must be able to reconstruct the outcome from raw actions and truths without importing trained weights when possible.

**Account for dependence.** Predefine the experimental unit. Pair variants on the same layouts, streams or counterfactual branches using explicit IDs. In stochastic comparisons use stable per-world, per-time, per-action potential outcomes to avoid one policy consuming different random numbers solely by checking more often. Keep policies blind to the outcomes they did not purchase. Cross-check marginal laws against independent sampling. Resample at the actual independent level. Use the current convention of 5,000 paired bootstrap draws where appropriate. Shared training fits, inputs, histories, paths, photographs, time steps, actions and seeds are not interchangeable independent replications. Show each seed, mean, spread and relevant intervals. Avoid significance claims from a handful of seeds or from every point on an exact grid. Report all planned contrasts, denominators and what was selected after seeing outcomes.

**Keep a durable trail.** Suggested new paths are `docs/ADAPTIVE_DIAGNOSIS_PLAN.md`, `scripts/adaptive_diagnosis*.py`, `scripts/check_adaptive_diagnosis.py`, `tests/test_adaptive_diagnosis.py`, `docs/evidence/adaptive-diagnosis/` and `paper/make_adaptive_diagnosis.py`. Reuse established modules where sensible. Keep frozen old outputs untouched. Write working logs and checkpoints in a fresh `runs/` directory. This directory is Git-ignored. Archive the compact inputs, representative replays, learned weights when practical, machine-readable results, independent scorer, reproduction commands, provenance, source hashes and dependencies needed for published claims under tracked paths. Exclude secrets, environment directories, huge disposable caches and unrelated changes. Report precisely which assets are only local.

Every saved job should identify its command, revision, dirty changes, seed roles, device, start and stop times, output location, configuration, data counts and hashes, checkpoint hash and selection criterion. Make long jobs resumable. Start with shape and leakage checks, a tiny overfit test or an exact toy, a measured pilot and a runtime estimate. Verify resume equivalence where applicable. Scale only once the setup is valid. If a job fails, save the failure, diagnose it and continue useful independent work. Do not silently drop failed runs, modify controls after the fact or call a partially completed sweep a finished study.

**Keep me informed without handing routine work back.** Send a short first update once the current evidence is reproduced. For long runs give real measured progress, what remains, what result would change the plan, and where the log is. Report meaningful milestones and failures. Avoid repeatedly telling me that something is still running. If context or usage becomes limited, write `docs/ANTIGRAVITY_RESUME.md` containing the exact last good commit, current branch, jobs and process IDs, how to check them, changed files, completed evidence, unresolved failures, hypotheses and next runnable command. Update it before any context reset. A future agent should be able to resume without searching any chats. Preserve this onboarding prompt as a dated snapshot.

## 10. One paper, high visual and scientific standards

Continue updating **`paper/main.pdf`** via **`paper/main.tex`**. I do not want a new parallel paper, a disconnected report or another competing PDF. Keep all previous experiments discoverable and the reader's chain of reasoning intact. As the project grows, consolidate repetitive narrative or move technical detail into the same paper's appendices with explicit pointers. Never erase contrary results to improve the story. Do not let the paper become a diary of every run.

Before writing a section, answer in ordinary language what the previous experiment left unresolved, what changed, what stayed fixed, what the model was actually told, what evidence would defeat our interpretation and what happened. Start with the concrete cart and the decision it faces. Explain math after the example. Distinguish the result, its interpretation and the strongest surviving alternative. Define terms on first use. Say how many independent layouts, fits and histories were evaluated. State whether a score measures both members of a pair, a single choice, an average over a finite grid, or net reward after fees.

Build high-effort figures from actual logged simulator episodes. Favor aligned before/after panels, consistent camera geometry, a small readable action tree, a single clear comparison plot and a failure example. Show which information belongs to the reader and which the cart saw. Check every label against the archived world and model output. Keep fonts readable at final page size. Use the current palette and typography, vector charts, nearest-neighbour for discrete simulator pixels and redundant cues for colour. Explain the takeaway in the caption. No invented screenshots, decorative pseudo-data, placeholder diagrams, tiny text, overlapping arrows or unreadable grids. For a demonstration outside the paper, export an actual reproducible simulation replay with commands and IDs after the underlying study is complete.

Update the abstract, page-two reading guide, affected TeX sections, related work, limitations, conclusion, evidence table, methods, `paper/README.md`, `STATUS.md`, `RESEARCH_LOG.md`, root README, `docs/CLAIMS_LEDGER.md` and `docs/AFTERIMAGE_EVIDENCE_MAP.md` when results warrant it. Check whether older generated-ledger scripts would overwrite manually added sections before invoking them. Extend the research-stage order in `paper/build.py` when adding a stage. Rebuild using the local Python environment from the repository root.

```powershell
& .\.venv-cpu\Scripts\python.exe paper/build.py
if ($LASTEXITCODE -ne 0) { throw "Manuscript build failed" }
git diff --check
git status --short --branch
```

The build creates `paper/afterimage-tex.zip`, extracts it in isolation, compiles it with Tectonic and updates the canonical PDF. At handoff the paper has 72 pages, 65 source files in the archive, 49 checked stages, 106 internal links and 67 bookmarks. Those are reference counts, not targets. Check the output independently. Inspect rendered pages at final size, captions, guide destinations, references, margins, table alignment, figure legibility, bookmarks, blank pages, clipped text, appendix numbering and ZIP contents. Confirm each headline number against a saved scorer and update page numbers wherever they move. Keep earlier page counts only when explicitly identified as historical.

## 11. Novelty, scientific review and future publication

Be ambitious and skeptical at the same time. A hidden Markov model, entropy-based action selection, Bayesian experimental design, active perception, state aliasing, posterior inference, optimal stopping, fault diagnosis and value of information all have established literatures. The current result does not prove an unprecedented algorithm or a general capacity for scientific invention. The potentially distinctive contribution is a chain of matched visual histories, exact representation and intervention limits, deliberately changed future questions, and learned experiments that can be tested against explicit lower and upper bounds.

Before making a novelty claim, perform a fresh primary-source search and read the closest papers. Include predictive state representations, task-dependent abstraction, belief compression and bisimulation, active hypothesis testing and controlled sensing, adaptive versus non-adaptive experiment design, dual control, model-based information seeking, fault detection and isolation, active system identification, causal representation learning, world model benchmarks, visual memory and partial observation. Keep an evidence matrix with primary links, exact claim, closest overlap, conceptual difference, whether prior work already establishes it, and what experiment would distinguish the contributions. Verify citations and theorem scope. If a result is known, cite it and focus on what the experiments actually add. Never fabricate references, guarantee acceptance or mistake a development protocol for a locked result.

Before suggesting a new confirmatory study, present the smallest meaningful primary claim, strongest fair baseline, expected effect and variability, disjointness audit, sample-size rationale, thresholds and exact failure rule, compute budget, public evidence strategy and what would count as a negative result. Draft the protocol only. A new lock, any opening of protected cohorts and external publication require separate explicit owner direction. The existing four-door draft is a different study.

## 12. What I want back and when to stop

At each completed milestone give me a first-time-reader explanation, one concrete episode, the numbers that matter, the strongest baseline, what was supplied, one serious caveat, what broke, what changed in the paper, reproducible file locations, test results and the next investigation. Distinguish completed work, active jobs and ideas. Make local commits at meaningful checkpoints. Keep track of what is and is not on GitHub.

If time is constrained, prioritize a fully reproduced baseline, an exact adaptive-versus-fixed robustness map, one decisive delayed-question counterexample with matched controls, honest negative results and an updated single paper. These are more valuable than ten incomplete sweeps. With more time progress through raw vision, new action compositions and live recovery. Make the evidence stronger even when the measured score goes down.

**Begin now.** Verify the checkout and run the startup block. Read the current evidence and trace the learned tree. Then implement Milestones 0 and 1 and continue into the delayed-question experiment. Do not end the session by returning this assignment as another plan. The standard is verified research, working code, reproducible evidence and one clearer paper.
