# Related-work matrix (Stage 1 draft, 2026-12-07)

**Evidence level: abstract pages only.** The plan requires reading the closest papers in full with page/section references. That has NOT been done. Cells say "not stated" where the abstract page was silent; that is not evidence of absence. `Revisit with Evidence` (2611.37026) could not be fetched in three tries, including a retry hours later (fetch-service rate limit, not a site refusal); WorldMemBench (2610.19063) was read at abstract level in a later pass; MBench (2606.00793), WorldMem (2504.12369) and the long-term spatial-memory paper (2506.05284) were not read at all in this pass.

| Paper | Model / task | Real vs generated history | Explicit source/provenance | Controlled dream corruption | Recontact observations | Causal intervention | Uncertainty / calibration | Active verification budget | Selective correction | Read |
|---|---|---|---|---|---|---|---|---|---|---|
| Interactive Neural Computers (2611.32811) | Generative model as a computer; slot memory (MEMORY-JEPA) | not stated | explicit memory, not source labels | not stated | not stated | yes: memory transplant "at test time" changes rendering (abstract) | not stated | not stated | not stated | abstract |
| MEND (2609.39182) | Latent world model + score network; two navigation envs | autoregressive latent rollouts; real-observation re-anchoring not stated | no | natural hallucinations, not controlled | not stated | inference-time correction direction | detection AUROC up to 0.80, localisation AUPRC 0.87 | no | single-step latent correction (per-token localisation) | abstract |
| Hallucination in World Models is Predictable and Preventable (2606.27326) | 350M world model on MMBench2 (427 h, 210 tasks) | not stated | no | no (coverage analysis) | not stated | training/online mitigation, not a carryover estimand | failure-prediction signals | curiosity-style targeted data collection | no | abstract |
| MIND (2602.08025) | Revisit benchmark, 250 videos | not stated | no | no | revisits within a rollout | no | no | no | no | abstract |
| MemoBench (2606.27537) | Disappear/reappear under physical change, 360 clips | not stated | no | no | reappearance of the target | no | automated metrics + VQA | no | no | abstract |
| R2M-Bench (2608.27328) | Relative-consistency revisit memory, 300 instances | generated rollouts only | no | no | return visit inside generated rollout | gap-matched control pairs (not an intervention on content) | no | no | no | abstract |
| WorldMemBench (2610.19063) | 260-case memory benchmark for video world models (static and dynamic memory), 9 models, 27 pages | abstract page does not say | no | no | multi-revisit trajectories with controlled camera departures | no | automatic metrics plus human studies | no | no | abstract page (27 pp, 10 figs); full text unread |
| Revisit with Evidence (2611.37026) | Agentic video generation with spatial memory | per the plan: separates observations, estimates, hypotheses | per the plan: yes | unknown | unknown | unknown | unknown | verification loop (per plan) | unknown | **unread** |
| Spatia (2512.15716) | Video generation with updatable point-cloud memory | memory updated from generated clips via SLAM | no | no | revisits | no | no | no | memory update | search snippet only |

## Provisional verdict

Nothing read so far contains the full sequence this project proposes: matched real recontact after an explicitly sensor-disconnected rollout, a paired counterfactual dream swap/removal estimand, and a cost-bounded repair step. That is weak evidence, not a novelty finding, because (a) only abstracts were read and (b) the closest paper (Revisit with Evidence) is unread. **Do not state novelty in any paper draft until that paper and the MEND and Interactive Neural Computers full texts are read.** If they cover the temporal intervention, present afterimage as a diagnostic or replication study.

Also unresolved: the arXiv identifiers in PROJECT_PLAN.md were taken as given; several (e.g. 2611.xxxxx) post-date the author's knowledge, and each should be checked against the paper title when the PDFs are read.

## Next actions
1. Full-text read: Revisit with Evidence, MEND, Interactive Neural Computers; record section/page references per column.
2. Read the three unread benchmarks and the two spatial-memory papers.
3. Search for active-perception and source-monitoring work in world models (plan section on related work).
