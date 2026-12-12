## Trained matching, encoder transfer and continuous routes (2026-12-12)

- Added a five-seed study on disjoint training and evaluation glyphs, including hand-written alignment, color matching, masked signs, frozen original image encoders, random encoder controls, and sign enlargement. A second training run reproduced all five matchers' individual choices.
- Added the two-junction route, camera-cue ablation, simulator replay, and a table rebuilt from archived choices. The paper distinguishes supervised sign matching, the original frozen image encoder, and the locked memory-gate result.

## Combined paper with same-heading door pilot (2026-12-12)

- Added one development experiment to the manuscript, with rendered paired episodes, explicit pixel checks and deterministic controls over 4,096 cases. The heading and bay controls score 62.5% joint. Matching the painted sign to a prior image scores 100%.
- Corrected the margins over the 50% floor and retained separate paired gains over the whole-frame gate. Rebuilt the paper from its source archive, independently reconstructed the locked C/D result from the evidence archive, and regenerated the mechanism tables from the development summary.
- The existing DOI resolves to the earlier published PDF. The revised title page identifies the link accordingly.

## Abstract and introduction rewrite: lead with the problem, plain prose (2026-12-11)

- **Abstract.** Now states the problem (a frame carries information only about its field of view, so an update should revise contradicted views and keep views of places the frame does not show), why scoring the visible region tests only the first requirement, the test, one rounded headline result (74% and 72% against 48% on the locked cohorts, from 74.1/71.6 and 47.8/48.3), the mechanism finding, and the evaluation recommendation. Removed the development-world figures (timing 78.9 to 58.0, cone 68.6 against 67.0) and the ungated and task-trained baseline sentences; they remain in Section 6 and Appendix F.
- **Introduction.** The opening paragraphs now set out the problem before the junction appears: a wall can be missing from a frame because the world changed or because the camera points elsewhere, an update can fail in either direction, and scoring only the visible region cannot detect the second failure. The locked percentages moved out of the introduction; Section 5 reports them. Contributions go from four to three (the matched baselines and the gate audit are one contribution) and carry no numbers.
- **Style pass.** Replaced short rhetorical sentences, cleft constructions ("what helped was...") and "X, not Y" reveals with plain statements in the abstract, introduction, conclusion (first paragraph, mechanism summary, and the former "Takeaway" paragraph, now "Implication for evaluation"), the Section 6 heading on overlap, one Section 6 sentence on timing, and the Section 7 heading on stale views.
- **Zenodo DOI.** Title page now carries the reserved DOI 10.5281/zenodo.25075704 (Zenodo draft record 25075704); the uploaded PDF is this build (md5 b841f6cb5992c6e6591a8f3f4e94f072).
- No result, number, figure or table changed. Page count unchanged (19).

---

## Post-review revision: matched baselines, gate audit and honest reframing (2026-12-11)

**Previous draft preserved at commit:** `12c4630` (17-page PDF, title *Revising Contradicted Beliefs Without Erasing Unseen Memories*).
**Revised manuscript:** `paper/main.pdf`. Locked Cohort C/D numbers are unchanged; every new number comes from development worlds and is pulled into the text by macros generated from `docs/evidence/dev32-baselines-and-angles/summary.json` (`scripts/report_dev33.py` writes `paper/dev33_tables.tex`).

What changed and why:
1. **Title and framing.** The old title claimed the gate revises *contradicted* beliefs. The dev31/dev34 audit shows it penalizes an agreeing earlier front view as much as a contradicted one (16.02 vs 16.64 nats, front query; 20.95 vs 21.36, side query). New title: *What a Partial Glimpse Should Not Erase: A Pixel-Isolated Test of Memory Updates in a Small World Model*. The abstract, introduction and conclusion now present the evaluation lesson plus what the gate actually computes.
2. **New sections.** Related work (occupancy grids, AGM revision, Neural Map, GQN, Memory Maze, Dreamer, Never Look Back, attention forgetting incl. First Passage Attention); Models (with the three dev-only baselines); Section 6 *What the selective gate computes* (overlap not contradiction, action dependence, token-position dependence, matched baselines, position-matched angle sweep); Appendix F (dev tables) and a name-mapping table (Table 1) in Appendix A.
3. **New figure** `figures/gate_heatmap.pdf` (Figure 6), rebuilt from `scripts/dev34_gate_profiles.py` outputs so both post-glimpse queries are shown. The earlier dev31 heatmap mixed front-query values with a caption implying side-query values.
4. **Corrections.**
   - Confidence head: only the encoder input is stop-gradient; the head also receives prediction-loss gradients (the text said it was trained *solely* from reconstruction error).
   - Replay-10 gate trace: 0.39/21.84 nats are the side-query values (reproduced exactly, 85.7% layer-0 attention on keys 0-2); the front-query values are 3.95/17.12. The old trace JSON had no generating script; `paper/data/gate_trace_replay10_both_queries.json` now comes from `scripts/dev34_gate_profiles.py`.
   - Two-glimpse failure is curriculum-wide (all Round 3-curriculum models 33-39%, including the whole-frame gate at 34.8/36.1 and the retrained pixel gate at 34.5/33.3), not specific to applying the selective gate twice.
   - Whole-frame gate's side answer is history-independent (identical 49.06/50.31 in primary and reversed arms); stated explicitly, and the ranking reversal is described as what its design predicts.
   - Collisions described as the same answers executed, not independent evidence.
   - Noise claim now names the recalibrated pixel threshold (0.169/0.149 at sigma 0.15) and puts the learned head's advantage at sigma 0.30; the old conclusion's third finding (about the confidence head shared by both models) is folded into Section 7.
   - Figure 3 text referred to "top/middle/bottom bars" of a left-to-right chart; fixed. Legend now says *50% line* with the read-front floor explained.
   - Abstract no longer lists an untested alternative as a cost of preserving memory.
   - `m_t` defined; capped-logit bound stated precisely; training timing (returning frame always at token 10) disclosed; dev32 augmentation masks disclosed as drawn from a separate generator.
   - DreamerV3 reference: Nature 640(8059):647-653 (was 638:642-649).
   - Wrong-to-right side flips (41/123 C, 23/98 D) reported with the front-to-side readout bleed explanation.
5. **Prose.** Removed all em dashes, the repeated headline numbers, "exact same", and promotional adjectives; internal model codes replaced by descriptive names in the main text (Table 1 in Appendix A maps them).

---

## Visual polish, title, author, conclusions page, and Appendix F spacing

- **Title & Author:** Retitled to *Afterimage: Revising Contradicted Beliefs Without Erasing Unseen Memories* and updated author line to `Weptune`.
- **Redesigned Figures 3 & 4 (`paper/make_reader_figures.py`):** Replaced bare horizontal line charts with sculpted vertical grouped bars + 5-seed dot overlays + paired-gain pills in `figures/answers.pdf`, and 100% stacked Kept-vs-Lost segmented bars in framed cards in `figures/memory_loss.pdf`; added matching hairline frames and card styling to Figures 1, 2, and 5.
- **Standalone Conclusions page (`paper/conclusion.tex`):** Added Section 6 (`Conclusion`) on its own page summarizing the three locked findings, honest trade-offs, next heading-overlap experiment, and evaluation takeaway.
- **Appendix F spacing (`paper/supplement.tex`):** Removed all negative `\vspace` hacks below Table 5 and placed Appendix F cleanly on its own closing page (17 pages total; clean-room ZIP rebuilt with `conclusion.tex` and verified).

---

## Expanded simulation-first research paper pass

**9-page baseline preserved at commit:** `90bf971` (5 pages main + references, 4 pages supplement, 3 figures).  
**Expanded manuscript:** `paper/main.pdf` (15 pages: 10 pages main text + 1 page references + 4 pages technical supplement, 5 zero-PyTorch vector/pixel figures, 5 tables).

What was expanded and why:
1. **Worked chronological opening on one episode (`Section 1`, `Figure 1`):** Expanded the opening through Development replay 0 (`seed 1998000`), walking step by step from the open south side passage to the turned east front wall and the returning open front glimpse. Explicitly explained *why* the earlier front view disagrees with the current maze (deliberate controlled front-gate swap keeping the side gate fixed, contrasted later with the separate own-mistake arm) and separated *"the simulator contained," "the camera showed,"* and *"the model predicted."*
2. **Tangible proof of memory reliance (`Section 2`, new `Figure 2`):** Added `figures/pixel_isolation.pdf`, rendered directly by the pure-NumPy simulator on the exact same junction (`seed 1998000`) with World A (side open) vs. World B (side blocked) converging onto a single shared front glimpse (`0 of 9,216 pixel values differ`, asserted in code). Expanded the three simple controls (`50%`, `0%`, `100%`), explained the 150-world linear wall readout and why a readout change does not prove physical erasure, and clarified that the two dark answers come from separate post-glimpse state copies before simulator execution.
3. **Intuitive model & training explanation (`Section 3`):** Explained the learned whole-frame model vs. selective model through the concrete front-vs-side decision before introducing attention, then answered *how training gave the model a reason to remember the side passage* (50% exploration / 50% turn-away-and-return clips, 35% partial history mismatch using `cos Δθ > 0.7`, 35% returning-frame corruptions withholding the center occluder, zero simulator wall labels during training).
4. **Three-step ranking-reversal results & post hoc common-start figure (`Section 4`, `Figures 3–4`):** Expanded Cohort C & D results into Step 1 (front alone: `97.7%/95.3%` vs. `85.3%/82.7%`), Step 2 (both passages: `74.1%/71.6%` vs. `47.8%/48.3%`, `+26.25 pp [17.19, 34.69]` and `+23.28 pp [14.69, 31.56]`, plain-English explanation of `128` layouts × `5` trained versions = `640` trials and paired layout resampling), and Step 3 (`figures/memory_loss.pdf` — post hoc descriptive common-start check: `4/323` vs. `162/323` on C and `6/341` vs. `171/341` on D, explicitly labeled as added after the registered verdict).
5. **Upgraded worked success + failure replay (`Figure 5`, `figures/recorded_routes.pdf`):** Gave the open-junction failure (`Development replay 0`) equal visual care alongside `Development replay 10`, pairing large native 4:3 simulator glimpses and reader maps with step-by-step dark front wall probability plots (`1.00 → 0.83` vs. `0.10 → 0.67 → 0.69` jumping across the `0.5` decision threshold on dark step +1) and consistent teal model color.
6. **Expanded failures, open geometric alternative, and supplement sync (`Section 5`, `Supplement A–F`):** Gave full weight to preserved wrong hidden memories (`13.6%/18.4%`), sequential two-glimpse degradation (`33.1%/35.0%` vs. `52.2%/52.7%`, separating observation from proposed explanation), unseen occluder (`0.332/0.349` vs. whole-frame `0.252/0.258`), sequential single-corridor navigation (`85.7→83.8%` and `83.4→82.0%`), sparse natural errors (`n = 5` C, `n = 11` D), the untested fixed heading-overlap rule (with the non-perpendicular / partial-occluder test that separates it), and proportionate A/B context. Corrected two pre-correct denominator typos in Supplement Table 1 (`r3-v2-seq16`: `243/506 | 240/529`, `v2-recal`: `225/451 | 202/475`) verified directly against `paper/afterimage-cd-rows.zip`.
7. **Verification:** Passed all 6 first-time-reader checks from the main text alone; rebuilt `paper/afterimage-tex.zip` (10 files) and compiled cleanly in an empty temp dir; verified `paper/afterimage-cd-rows.zip` (`CONFIRMED`, PyTorch disabled) and live manifest lock (`8b433b3b21204db9...`).

---

## Reader and simulation pass

Reviewed the 15-page PDF at revision 3b9c8aa. Its first figure on page 3 divided attention among five columns. Page 6 joined three different questions with trend lines, and the mechanism figure on page 8 mixed an architecture diagram, a single episode and population results. The abstract introduced implementation details before a reader had seen the task.

The nine-page revision opens with three actual frames and maps, gives one matched-model comparison its own chart, then shows simulator paths from a recorded success and a recorded failure. Five pages carry the narrative and references. Four hold the equations, tables and supplementary measurements. Antigravity provided an editorial pass on the opening and discussion. The figures and final prose were edited and inspected locally.

Current figure entry point: run the project Python on paper/make_reader_figures.py from the study checkout. The camera sequence draws on website/data/selective_replay.json, development replay 0. The two routes use replays 10 and 0 from that file. Their decision traces are executed simulator actions. The colored wedges and maps are reader aids; the agent receives camera frames and actions. The results chart reads both locked cohort summaries. The standalone source ZIP includes the rendered vector figures.

For subsequent Antigravity edits: keep one question per figure. Show the observation before naming the measurement. Explain any internal model term through an operation the reader can picture. Keep model-world counts, confidence intervals and negative results accurate. Inspect the actual compiled PDF after each layout change. The previous publication pass is documented below.

# Editorial Change Note & Review-Readiness Assessment

**Baseline preserved at commit:** `6cf7703` (7-page manuscript draft, 2 figures, 1 main table + 1 appendix table).  
**Revised publication manuscript:** `paper/main.pdf` (15 pages: 11 main + 1 reproducibility/references + 3 supplement; **0 LaTeX warnings**, **0 overfull/underfull hboxes**, **4 vector publication figures**, **5 tables**).  
**Locked confirmatory evidence revision:** `dbc46db` (pre-outcome lock `0343eb8`, candidate `516198a`, canonical SHA-256 `8b433b3b21204db966c89651110ae4fb7ae364f8bdb23c6eb1635b6c737b9136`).

## 1. Key Changes From the 7-Page Baseline (`6cf7703`)

1. **Reframed around the model-ranking reversal from Page 1:** Elevated the Cohort C visible-vs-joint reversal (`97.7% vs. 85.3%` visible reversing to `47.8% vs. 74.1%` joint) into the Abstract, Introduction, and Figure 2A, with three explicit numbered contributions and proportionate integration of the earlier Round 1 A/B result (`CONFIRMED` natural recurrence vs. `UNREPLICATED_OR_INCONCLUSIVE` overall).
2. **Complete redesign of Figure 1 (`fig1_task.pdf`):** Replaced the bare 6-image grid (`glimpse.pdf`) with a self-explanatory counterfactual layout pairing exact simulator-derived top-down junction maps (with 60° FOV cone, `F`/`S` gates, and explicit *World Truth (Reader Only)* vs. *Agent Observations* headers), integer `4×` nearest-neighbor upscaled 48×64 simulator frames across the 4-stage timeline, a verified `Pixel-identical across rows (0 / 9,216 diffs)` callout, and explicit required dark answers.
3. **New results, mechanism, and failure figures (`fig2_reversal.pdf`, `fig3_mechanism.pdf`, `fig4_failures_stress.pdf`):**
   - **Figure 2:** Side-by-side model-ranking reversal across Visible / Hidden / Both (C `●` and D `□` separately) paired with world-clustered joint gain forest plot (`+26.3 / +23.3 pp` vs. Learned whole-frame; `+25.8 / +18.4 pp` vs. Frozen v2; plus both ablations).
   - **Figure 3:** Shared-vs-diverging gate computation diagram + exact real gate trace (`dev30 #10`, seed `1729`, showing $f_9$, $s_{9,j}$, additive bias $B_{14,j}$ in nats, and Layer-0 attention weight `85.8%` on side keys vs. `0.0%` on old front) + pooled and **post hoc common-start** hidden-answer loss counts (`4/323` vs. `162/323` on C; `6/341` vs. `171/341` on D).
   - **Figure 4:** Honest failure regimes (visible-correction cost, retained false hidden priors, sequential `both_visible` drop) alongside visual stress & unseen center occluder Brier comparison (showing both where Selective beats pixel gates and where simpler Learned whole-frame wins).
4. **Mathematical, statistical, and bibliographic hardening:**
   - Verified every equation (`Eq. 1–5`) directly against `afterimage/model.py`, adding explicit observation decoupling (`r_t`, `w_t`), action-integrated motion scaling (`/6`, `±π/12`), and logit soft-capping (`c=8.0, α=32`).
   - Added pooled `Lost / Pre-ok` counts to Table 1 and the verified **post hoc common-start analysis** (`Table 5`, matched on exact `(seed, world_id)` where both models began pre-correct) to resolve unequal pre-glimpse denominators while keeping the locked verdict untouched.
   - Verified all 9 bibliography entries (venues, authors, arXiv IDs/PMLR), adding *Selective Attention* (Leviathan et al., 2024) and *Titans* (Behrouz et al., 2025) alongside *Backprop KF*, *Active Neural SLAM*, *FoX*, *WorldMem*, *FiX*, *MEND*, and *Revisit with Evidence*.
   - Built a 3-page Supplement (Appendices A–D): exact 8-criterion scorecard (`Table 2`), per-seed breakdown (`Table 3`), full 9-degradation + single-corridor navigation stress matrix (`Table 4`), post hoc common-start + A/B history + three-perspective skeptical review (`Appendix C`), and clean-room reproduction map + venue checklist (`Appendix D`).

## 2. Data-to-Figure Mapping (100% Zero-PyTorch)

| Figure | Script Entry | Source Data |
|---|---|---|
| `paper/figures/fig1_task.pdf` | `make_fig1_task` in `paper/make_figures.py` | Pure-NumPy raycaster (`afterimage/environment.py`) on `seed=1997000`; asserts `np.array_equal` (`0 / 9,216` diffs) |
| `paper/figures/fig2_reversal.pdf` | `make_fig2_reversal` in `paper/make_figures.py` | `docs/evidence/confirmatory-r3-cd/cohort{C,D}_summary.json` |
| `paper/figures/fig3_mechanism.pdf` | `make_fig3_mechanism` in `paper/make_figures.py` | `paper/data/gate_trace_dev30_s1729_idx10.json` + `paper/data/transition_audit_cd.json` (verified bit-for-bit against `paper/afterimage-cd-rows.zip`) |
| `paper/figures/fig4_failures_stress.pdf` | `make_fig4_failures_stress` in `paper/make_figures.py` | `docs/evidence/confirmatory-r3-cd/cohort{C,D}_summary.json` |

## 3. Clean-Room Verification Results

1. **Numerical evidence bundle (`paper/afterimage-cd-rows.zip`):** Extracted into an empty temporary directory and executed `python reproduce_results.py` (`sys.modules["torch"] = None`, zero weights): exited `0` with `CONFIRMED: reproduced both cohort summaries and the full locked verdict.`
2. **Standalone LaTeX source bundle (`paper/afterimage-tex.zip`, 7 files, 158 KB):** Extracted into an empty temporary directory and compiled with `Tectonic 0.17.0`: exited `0`, **0 warnings**, producing `main.pdf` (15 pages, 330,791 bytes) with zero machine-local paths.
3. **Locked repository integrity:** Re-verified `scripts/confirmatory_r3_cd.py verify-cd` against `docs/confirmatory_r3_cd_manifest.json` (`8b433b3b...`) — all 18 manifest-hashed files remain byte-identical.

## 4. Review-Readiness Assessment

- **Strongest claim:** Holding training data, seeds, corruption schedule, logit capping, and learned sensory confidence fixed, pairwise content × action-motion selective gating reverses the whole-frame ranking on pixel-isolated two-fact partial observations across two prospectively locked disjoint cohorts (`+26.3 pp` `[17.2, 34.7]` on C; `+23.3 pp` `[14.7, 31.6]` on D) and reduces matched common-start hidden-answer losses from `50.2%` to `1.2%` / `1.8%` (`161 vs. 3` and `168 vs. 3` discordant survival).
- **Weakest claim:** Generalization beyond a deterministic $48\times 64$ raycaster with two binary facts at perpendicular headings and exact discrete actions—especially given sparse natural own-history errors (`n=5` on C, `n=11` on D) and the coupled two-leg execution design.
- **Most important missing comparison:** A non-learned fixed heading-overlap baseline (`cos Δθ > 0.7`, matching the disclosed training mismatch cone) sharing the exact same learned `conf_head` and action-integrated odometry.
- **Single highest-value next experiment:** Evaluate that fixed heading-overlap heuristic against `r3-selective` on fresh development layouts with varied non-perpendicular viewpoints ($30^\circ, 45^\circ, 60^\circ, 90^\circ$) and partial visual overlap (low cost, zero retraining needed for the heuristic, cleanly separating genuine content relevance from memorized turn thresholds while keeping C & D untouched).

