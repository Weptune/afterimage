# Related-work matrix (Stage 1 draft, 2026-12-07)

**Original abstract survey, 7 December.** The plan requires reading the closest papers in full with page/section references. That has NOT been done. Cells say "not stated" where the abstract page was silent; that is not evidence of absence. `Revisit with Evidence` (2611.37026) could not be fetched in three tries, including a retry hours later (fetch-service rate limit, not a site refusal); WorldMemBench (2610.19063) was read at abstract level in a later pass; MBench (2606.00793), WorldMem (2504.12369) and the long-term spatial-memory paper (2506.05284) were not read at all in this pass.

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


## Methods checked on 8 December

| Primary text | Relevant experiment or mechanism | Comparison to afterimage |
| --- | --- | --- |
| [Revisit with Evidence, sections 3.2 and 3.4](https://arxiv.org/html/2611.37026v1) | Real camera views supply support for geometry changes. Generated views add no observation count. A verifier can reject revisions. | Direct precedent for provenance and selective updates. Compare its scene-level tests with the paired post-recontact wall score. |
| [MEND, section VII-A and tables III–IV](https://arxiv.org/html/2609.39182v1) | A score-based update repeatedly corrects latent rollouts. The authors discuss valid but incorrect alternative futures. | A plausible false wall can require new sensory evidence to distinguish it. Evaluate after supplying the same evidence in both arms. |
| [Interactive Neural Computers, sections 5.2–5.3](https://arxiv.org/html/2611.32811v1) | The authors transplant an explicit memory bank between known shapes while keeping other state fixed. | A stronger specificity control than swapping afterimage's entire recurrent state. Adopt a known conflicting fact and report a native forecast alongside the probes. |

These section checks update the historical abstract table. A full survey of active perception, calibration and source monitoring remains open. Cite the specific task and measured outcome in any novelty comparison.
