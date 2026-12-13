# Related work notes for the delayed-evidence chapter (working draft, 14 December 2026)

These notes record what earlier work already establishes, so that the paper claims only what is new. Each entry says how the work relates to Afterimage. Citations were checked against the publisher or arXiv pages on 14 December 2026.

## Learning a combination with no first-order signal

- **Barak, Edelman, Goel, Kakade, Malach and Zhang, "Hidden Progress in Deep Learning: SGD Learns Parities Near the Computational Limit", NeurIPS 2022 (arXiv 2207.08799).**
  - Gradient-trained networks can learn k-sparse parities of n bits. The time needed grows roughly as n to a power that rises with k, and learning appears as a sudden drop after a flat period.
  - Relation to Afterimage: the latch label is a 3-way parity of facts from different times. Our label-only learners sat at chance for 3,000 and 30,000 updates. Our component-supervised learners jumped from chance to 100% within a few hundred updates.
- **Abbe, Boix-Adserà and Misiakiewicz, "The merged-staircase property", COLT 2022**, and **"SGD learning on neural networks: leap complexity and saddle-to-saddle dynamics", COLT 2023.**
  - SGD learns sparse targets efficiently when the relevant variables can be picked up a few at a time. The "leap" counts how many must be found at once.
  - Relation to Afterimage: this gives testable predictions for which extra heads should make the latch label learnable. They are recorded in `docs/evidence/same-odds-development/PREDICTIONS.md` before the new runs.
- **Abbe, Cornacchia and Lotfi, "Provable Advantage of Curriculum Learning on Parity Targets with Mixed Inputs", NeurIPS 2023.**
  - Showing easier (sparse) examples first can make parity learnable where random ordering cannot.
  - Relation to Afterimage: a non-privileged route to try is a curriculum of episodes in which fewer facts vary.

None of these papers concern memory or world models. The new element would be showing that the same obstacle appears when the facts are separated in time and must be retrieved from a visual memory, and that it can be removed or localized by causal tests.

## Memory versus credit assignment

- **Ni, Ma, Eysenbach and Bacon, "When Do Transformers Shine in RL? Decoupling Memory from Credit Assignment", NeurIPS 2023.**
  - Transformers help agents remember observations from long ago, but do not improve long-term credit assignment.
  - Relation to Afterimage: closest in spirit. Our latch result fits the same distinction. The facts are kept, but the learning signal does not say which ones matter. Their tasks are not about combining several remembered facts, and they do not probe stored states or intervene on them.
- **Pasukonis, Lillicrap and Hafner, "Evaluating Long-Term Memory in 3D Mazes", 2022 (arXiv 2210.13383).**
  - Memory Maze, with offline probing of agent states for maze layout and object positions.
  - Relation to Afterimage: a benchmark for keeping information. Our tasks instead ask whether kept information becomes usable when later evidence arrives.

## Probes, use and causal tests

- **Elazar, Ravfogel, Jacovi and Goldberg, "Amnesic Probing", TACL 2021.**
  - High probe accuracy does not show that a model uses a property. They propose removing the property and measuring the change in behaviour.
- **Hewitt and Liang, "Designing and Interpreting Probes with Control Tasks", EMNLP 2019.**
  - Probe capacity can create apparent information.
  - Relation to Afterimage: our random-network reconciliation shows the same effect. Ridge and MLP probes disagree by up to 40 points on the same random features.
- **Several 2026 preprints** (for example "Decodable Is Not Necessarily Used", NeurIPS 2026) report that probe accuracy and causal effect can come apart sharply.
  - Relation to Afterimage: we keep three levels separate, namely recoverable by a fitted reader, used by the model's own output, and changed by an intervention.

## Belief states and hypotheses

- **Shai, Marzen, Teixeira, Gietelink Oldenziel and Riechers, "Transformers represent belief state geometry in their residual stream", NeurIPS 2024.**
  - Next-token predictors trained on hidden Markov processes linearly represent posterior beliefs over hidden states.
  - Relation to Afterimage: the carousel is built so that per-bay beliefs (marginals) are identical in both histories while the correct answer differs. A model that keeps only the marginal belief state cannot solve decisive cases (50% ceiling). It must keep the joint structure, the order.
- **Shelly and Indelman, "Hypotheses Disambiguation in Retrospective", IEEE RA-L 2022.**
  - Keeps several data-association hypotheses and resolves them when later observations arrive.
  - Relation to Afterimage: closest robotics framing of "evidence that arrives later makes an earlier observation interpretable".
- **Classical tracking.** Multiple hypothesis tracking (Reid 1979) and probabilistic data association (Bar-Shalom and coauthors) keep alternative assignments of observations to objects. The carousel's exact enumerator is a tiny instance of this. A learned multi-hypothesis model should be compared with it directly.

## Claims we can and cannot make (current evidence)

- **Can:** in a controlled visual task, a world model's memory gives readers access to each needed fact. Neither readers nor an end-to-end RGB Transformer trained on the decision label learn to combine them. Adding a supervised component that leaves only one fact to discover fixes it in every seed tried. Input interventions on the fixed models follow the task logic exactly.
- **Cannot yet:** that this is the general reason world models fail to use delayed evidence (one task family, one world-model seed); that the fix transfers to world models trained only on prediction; or that any non-privileged objective solves it. One recall objective failed.
- **Do not claim** priority for the observation that parities are hard for gradient descent, or that probes overstate use. Both are established.
