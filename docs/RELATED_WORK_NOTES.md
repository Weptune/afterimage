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

## Additions, 14 December 2026 (continuation)

### Learned perception inside an exact filter: closest methodological precedent for the structured carousel model

- **Jonschkowski, Rastogi and Brock, "Differentiable Particle Filters: End-to-End Learning with Algorithmic Priors", RSS 2018 (arXiv 1805.11122).** They train measurement and motion models through a particle filter and report large error reductions from combining end-to-end learning with an algorithmic prior.
- **Jonschkowski and Brock 2016 (differentiable histogram filter).** A discrete version of the same idea.
- **Kloss, Martius and Bohg, "How to train your differentiable filter", Autonomous Robots 2021 (arXiv 2012.14313).** Compares differentiable filters with unstructured LSTMs.

Relation to Afterimage: our structured model is a discrete differentiable filter over the six door arrangements, with a learned matching measurement model. We claim no novelty for training perception through an exact filter. What is new would be:
- the controlled same-odds design, in which per-object probabilities cannot separate the histories;
- held-out structural combinations;
- a matched comparison in which the same learned perception feeds either the filter or a generic head;
- measurements showing that the filter turns the decision label into a usable training signal for perception, while the generic head does not.

### Systematic and compositional generalization

- **Bahdanau et al., "Systematic Generalization: What Is Required and Can It Be Learned?", ICLR 2019.** Generic attention models generalize poorly to held-out combinations; tree-structured module networks generalize almost perfectly.
- **CLEVR-HOPE (Berlot-Attwell, Agrawal, Carrell, Sharma and Saphra, "Attribute Diversity Determines the Systematicity Gap in VQA", EMNLP 2024).** The systematicity gap shrinks with more diverse training combinations, not with more data.
- **Behavioural versus representational systematicity (arXiv 2506.04461, 2025).** Argues that claims need to be backed by mechanistic analysis.
- **Dimitriadis and Samothrakis (IEEE TCDS).** Near-perfect out-of-distribution accuracy can come from task-specific biases rather than reusable compositional features.
  - Relation to Afterimage: our structured model's held-out success comes from a supplied hypothesis space and rotation, so it must be described in exactly that way. The learned-transition variant tests how much of the structure has to be supplied.

### Shell games and object permanence

- **TCOW (Van Hoorick et al., CVPR 2023).** Tracking through containment and occlusion.
- **MET-Bench (arXiv 2502.10886).** Multimodal entity tracking with a shell game, for vision-language models.
- **Liu and Lee, "Can Vision-Language Models Solve the Shell Game?", arXiv 2603.08436 (2026).** Many real shell-game clips can be solved by re-identifying an object from a single frame instead of tracking it.
- **WROP, "Training Object Permanence in World Models" (arXiv 2609.28654, September 2026).** Video world models on 150 generated tasks, including a rotating carousel of three cups (180-degree turn).
  - It does not test held-out task compositions, does not combine an earlier relational observation with later evidence that is identical across histories, and compares no structured hypothesis model.
  - It is the closest recent world-model benchmark and must be cited. Our carousel differs in three ways: equal marginal odds across histories, identical late evidence with different correct answers, and structural holdouts.

## Next-cycle nearest-work matrix (checked 14 December 2026)

| Work | Task and observations | Memory restriction studied | Action | Split | Exact guarantee | Overlap with Afterimage |
|---|---|---|---|---|---|---|
| Kondor, Howard, Jebara, AISTATS 2007, "Multi-object tracking with representations of the symmetric group" | identity management in tracking; distribution over permutations | band-limited Fourier coefficients (low-frequency irreps) | none | n/a | approximation hierarchy | Our pair tables are the second-order marginals; the parity bit is the sign irrep, which band-limited (low-order) truncation drops. The information-loss mechanism is a special case of this framework. |
| Huang, Guestrin, Guibas, JMLR 10:997-1070 (2009), "Fourier theoretic probabilistic inference over permutations" | same, with Kronecker conditioning; camera-based tracking | low-order Fourier terms | none | n/a | exact updates within the band | Same as above; they also note low-order approximations may not be valid distributions. Cite as the source of the representation-theoretic view. |
| Dixon and Mortimer, Permutation Groups (GTM 163, 1996); standard | A_n is (n-2)-transitive | n/a | n/a | n/a | theorem | Our n-door identity (equal tables up to order n-2) is this classical fact. No novelty claimed. |
| Girdhar and Ramanan, ICLR 2020, CATER | synthetic video; snitch localisation under containment | none (architectures compared) | none | random 70/30 | none | Tracking through occlusion with visible motion; ours hides the motion and asks what earlier relation must be kept. |
| Liu and Lee, arXiv 2603.08436 (2026), VET-Bench "Can VLMs solve the shell game?" | cups and cards games with visible swaps | none | none | synthetic | none | Visible-swap tracking; shows appearance shortcuts in real shell-game clips (same concern as our matched pairs). |
| Ye et al., arXiv 2611.25210 (2026), "Recurrent VLMs solve the shell game" | visible swaps, one ball | recurrent KV cache; cache-transfer intervention | none | length extrapolation | none | Cache-transfer swaps answers (98%), like our state swaps; tracks one object position, not a relation that only matters after later evidence. |
| Siems et al., arXiv 2602.14814 (2026), "Learning state-tracking from code using linear RNNs" | permutation composition with reveals; probabilistic automata with state reveals | joint vs marginal belief representations | none | length | theory on mass decay | Closest conceptual neighbour: discusses marginal belief representations failing under reveals. No matched counterexample with equal low-order tables, no visual task. |
| Pasukonis, Lillicrap, Hafner 2022 (ICLR 2023), Memory Maze | 3D navigation memory | probing of agent state | navigation | random mazes | none | Memory benchmark; probes object locations, not relational sufficiency. |
| Morad et al., ICLR 2023, POPGym | 15 POMDPs, low-dimensional | 13 memory models | RL | procedural | none | Generic memory benchmark. |
| Barak et al., NeurIPS 2022, sparse parities | parity of k of n bits | n/a | n/a | n/a | SQ bounds | Explains why generic learners may struggle to discover a parity feature; our parity is of a permutation, a different (cycle-structure) function. |
| Geiger et al., NeurIPS 2021, "Causal abstractions of neural networks" | interchange interventions | aligned variables | n/a | n/a | n/a | Method source for our state-swap interventions. |

Not yet verified from full texts: Howard (1966) on information value; McCallum (1996) utile distinctions; Littman, Sutton and Singh (2002) predictive state representations. Their roles in the paper are standard background and will be cited from bibliographic records only.
