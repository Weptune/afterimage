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

