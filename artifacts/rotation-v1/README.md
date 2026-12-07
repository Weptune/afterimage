# Frozen rotation study artifacts

These compact files make the currently reported 128-pair study reproducible from a clean checkout without downloading local run directories.

- cohort/ contains the held-out RGB observations and scored target frames, with a hash and one record per map pair.
- gru/ contains the normalized recurrent baseline trained on the full look-return clip.
- rgb-geometry/ contains the frozen world model and raw RGB memory calibrated from triplets.
- seed-1730/ and seed-1731/ contain the other two trained column-code models. The seed-1729 checkpoint is tracked at docs/evidence/view-codes/step-001600.pt.
- summary.json contains the raw per-pair aggregate values for all four models.

The three compressed-model runs use the same test pairs and inherited GRU. They demonstrate codec-initialization stability on this cohort. They are not independent test cohorts. See docs/wall_memory_study.md for the protocol, statistical limitations and reproduction steps.
