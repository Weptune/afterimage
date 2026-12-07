# Known issues

- Sustained training and the optional curiosity study are pending.
- The upstream README names `play_learn.py` and a placeholder clone URL. The pinned checkout provides `play.py`.
- The present afterimage model substantially underpredicts visual differences between actions. The smoke study used one initialization per regime and four held-out layouts with two headings each. A larger, multi-seed study is needed for a generalization or memory claim.
- The published smoke checkpoint's posterior saturated on all 16 reveal frames in the initial memory transplant pairs. The model predicted no differences between the paired worlds. Training an unsaturated control and a memory-supervised variant is pending.
- No public afterimage repo URL is configured. The static page currently links to the pinned upstream repository and can show an afterimage GitHub link once a URL is supplied in its metadata.
- Dream-contamination assay is a development pilot only: the probe is fitted on reset-state features, the reset control also drops observed history, the result rests on one training seed of the layer-norm model, and plain-head checkpoints (saturated posterior) cannot be assayed. See docs/dream_contamination_protocol.md.
- docs/related_work_matrix.md is abstract-level; Revisit with Evidence was unreadable (fetch rate limit) and several plan arXiv IDs are unverified against titles.
- No clean no-dream control exists yet: `removed` discards observed history, `stale` skips the motion and holds a wrong pose. Effect sign differs between them (see RESEARCH_LOG 2026-12-07 sweep). Resolve before freezing the preregistration.
- Reality-check policies are weak: entropy-guided looks are not reliably better than a fixed route (docs/reality_check.md). No learned or information-gain policy and no odometry/dropped-frame stress tests exist yet.
- RESOLVED on development data: the blank-control estimand failed its positive-control gate (3/5), as did a mean-state control with a shared probe (2/5); the per-arm-probe estimand passes (5/5; weakest seed floor about 0.01 Brier). Still needs owner approval before the final cohorts are run. Dream-length sweep and ledger/reality-check results have not been re-run with the new estimand.
