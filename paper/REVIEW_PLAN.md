# Afterimage manuscript and review plan

## The claim the paper can defend

A compact world model can learn to revise a contradicted visible corridor belief while retaining a separate, unobserved corridor belief more often than a training-matched learned whole-frame gate. Test the conjunction on identical layouts, report C and D separately, and name the panel of five trained seeds. The contribution combines a counterfactual assay, a matched architectural comparison and a prospectively locked replication. Gated forgetting, learned filtering and pose-conditioned retrieval all have substantial prior art.

## Reader's path

| Section | Question the reader needs answered | Evidence or artifact |
|---|---|---|
| Abstract and opening | What can one glimpse settle, and what can it never reveal? | Two independently changeable gates. Put the learned whole-frame comparator and both separate paired gains in the abstract. |
| Task before architecture | Could the model guess the hidden gate from pixels, or succeed by discarding history? | Show actual simulator frames in a small counterfactual grid, pixel identity, role reversal, chance-level image-only control, memory-only and oracle results. Distinguish the prior-world label from the probed prior belief. |
| Method | Where does sensory trust enter, and which design choice differs across compared systems? | State update, confidence target, per-key penalty, action-based relative motion, logit cap, source flags and parameter difference. Disclose the training cone and corruption probability. |
| Design and statistics | What was chosen after seeing development results, and where did the prospective test begin? | Development log, lock commit, two cohort IDs, seed pairing and world-clustered intervals. Explain how 128 layouts become 640 trials. |
| Primary results | Does a gain survive both held-out cohorts? Which component improved? | Include all seven settings, visible and hidden accuracies, joint/route coupling, paired differences and actual correct-to-wrong counts. |
| Mechanism and boundary conditions | What alternative explanations survive? When is whole-frame updating better? | Motor/content ablations, wrong-hidden counterfactual, sequential glimpses, ordinary single-corridor navigation, held-out occluder and sparse natural-error arm. |
| Related work and discussion | Which scientific question remains after existing memory methods are credited? | Compare learned filtering, mapped spatial memory, evidence-conditioned retrieval, fine-grained forgetting and latent error correction using primary papers. |
| Appendix and artifacts | Could a reviewer verify the result independently? | Protocol, exact result and lock commits, threshold scorecard, code, raw-row reproduction commands and checksums. |

## Review objections and how to resolve them

1. **A simple heading rule might explain the result.** Publish that gap. The highest-value follow-up is a geometry-only heuristic with the same action-derived motion signal and the same sensory confidence as the learned selector. Specify the rule and evaluation on new development layouts in advance. Include non-perpendicular viewpoints and partial overlap to separate genuine view relevance from a memorized turn threshold.
2. **Joint accuracy might conceal bad visible correction.** Keep the two component rates beside it. State that the whole-frame model wins on visible accuracy and report the both-visible control. Supply model-specific pre-correct denominators for loss of a hidden answer.
3. **Navigation may simply replay the classifier.** Explain the fork in the assay, label the aggregate route measurement accordingly, and reserve continuous two-leg navigation for an agent whose second decision actually follows its first action. Keep the distinct single-corridor closed-loop test visible.
4. **The data may support only simulator-specific behavior.** Explicitly distinguish new maps from new generators. If broader claims are desired, add an independent renderer or task with continuous headings and natural changes in visibility. Preserve locked C/D as a historical result.
5. **Independent replication may require local files.** Publish a versioned raw-row archive with its digest and usage terms, list training software/hardware, and offer a checkpoint archive if redistribution is authorized. Have someone reconstruct the verdict from a clean checkout plus the published assets. Treat a local zero-PyTorch success and an external clean-room reproduction as different milestones.

## Before release

- The author team should supply names, affiliations, contributions, funding, disclosures, license, and contact information. The working manuscript uses a temporary anonymous byline.
- Choose a peer-review venue based on scope. Recheck its current author instructions, anonymity requirements, artifact policy and any required AI-assistance disclosure. The public repository links identify the project and need an anonymized counterpart for a double-blind submission if required.
- Recompile the source bundle without access to the working repository. Render every page, check axes and footnotes at print size, verify all references and review the exact PDF. For arXiv include the main source, included TeX and figures. The bibliography is embedded. [arXiv TeX submission guide](https://info.arxiv.org/help/submit_tex.html)
- Invite a reader unfamiliar with the task to explain the two histories after seeing Figure 1. Ask a second reader to reconstruct Table 1 and distinguish a world count from a trial count without the authors' help.

## Editorial provenance

Antigravity supplied an introduction and interpretation draft. Codex edited those sections, wrote the methods and results against the implementation and locked records, regenerated the verdict and summaries, and prepared the figures and source package. Authors should review all text and report assistance in the form required by their chosen venue.
