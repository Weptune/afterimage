# Afterimage manuscript

Open [main.pdf](main.pdf). This is the one current paper. The earlier exports in local run folders and material in the archive are historical snapshots. The study grew across several model families, with different measurements and degrees of supervision. Read the first two pages for the question, the main finding and a linked guide.

| Pages | Argument |
| --- | --- |
| 1–2 | What can a correct prediction tell us about memory? |
| 3–4 | Exchanging wall memories changes forecasts. A real glimpse can correct an error that later returns. The locked A/B study passed recurrence alone and was inconclusive overall. |
| 5–6 | Updating earlier views selectively helps retain an unseen passage on C/D. A heading rule is a strong development control. |
| 7–13 | Moving and repainting doors reveal location and colour shortcuts. A reader can recover facts the cart fails to use. |
| 13–20 | Hidden motion determines which relations survive. One photograph makes order useful. Two make parity decisive even when all pairwise probabilities agree. |
| 21–26 | The reliability of the next clue changes how many messages the agent needs. The earlier wiring determines which camera is worth buying. |
| 27–30 | A second question exposes ambiguity after rounding. Physical measurements resolve it. Rendered images introduce a separate camera-alignment problem. |
| 31–33 | The agent identifies the wiring from pairs of commands. A nine-test design corrects one false reading. Repeated visual errors can still defeat it. |
| 34–35 | A blank display leaves several possible wirings. One chosen measurement can resolve two ambiguities. Networks learn to choose among the tests. |
| 36–37 | Some faults look perfectly normal. A monitor, occasional trusted comparisons and checks of an earlier correction handle different failures. |
| 38 | A network learns when to check. Identical pictures from a healthy and a faulty device expose the limit of its prediction. |
| 39 | A 30-run width study separates the decision to check from the accuracy possible with one direct measurement. |
| 40–42 | Visual prediction from 112K to 30.6M parameters, a longer training control and tests of event selection, normalization and image loss. |
| 43–44 | Which inspection is worth buying? Changing how evidence is aggregated restores transfer to 16 and 32 bays. |
| 45–46 | Vary the number of plausible targets. Two candidates can hide a reversed sensor. A known non-target supplies a paid control. |
| 47–48 | When should the agent check again? Exchange test schedules, reverse the sensor without warning and try a device stuck on no. |
| 49–51 | A board image, a learned test of whether two readings are redundant and a failure that looks identical to success. |
| 52–53 | A physical push distinguishes some identical lamp histories. Test the cost of checking and the value of planning ahead. |
| 54–55 | After four still images the agent tests its motor. A later outage exposes the risk of assuming it will always work. |
| 56–58 | Detecting a first outage, learning hidden states from movement and using those states to postpone repairs. |
| 59–60 | A light tests the camera. An adaptive three-check experiment beats every fixed sequence for the balanced prediction task. |
| 61 | Exact boundaries of the adaptive gain across 51 mixtures, five fresh draws, a two-line human rule and the randomized fixed frontier. |
| 62–63 | Choosing experiments before knowing the question (forecast, repair or counterfactual restoration) and byte-identical memory interventions. |
| 64 | Removing the privileged pixel-change bit across six visual nuisance rungs with a zero-label PU CNN and end-to-end unlabelled HMM refits. |
| 65 | Closed-loop recovery under randomized outages and the trade-offs on weak motors, stale cameras, changing lamps and display echo. |
| 66 | Zero-exposure response-bit composition of a held-out 2-bay check from mundane primitives where greedy 1-step InfoGain stalls at zero. |
| 67 | Separating prior mismatch from InfoGain-vs.-BrierGain objective mismatch, uncropped 36×36 zero-label vision and 1-seed eval-channel analysis. |
| 68–69 | Four-rung delayed-question ladder combining noisy uncropped 36×36 RGB (frozen cal-split soft 4-bin channels) and anonymously permuted equal-price buttons, with actual RGB traces and four failure boundaries. |
| 70–72 | Detector recalibration, cross-room map tracking, neural button learning and the exact cost of another repair check. |
| 73 | Moving a marker preserves a clue through reset and exposes replay of the opening image. |
| 74–77 | Related work, limitations, conclusions and references |
| 78–90 | Protocols, supervision, evidence and methods (Appendices A–O). |

See the [evidence and regeneration guide](../docs/evidence/active-recheck/README.md) for Figures 17–19, including the underlying pictures, worlds and learned policies.

See [visual scaling and inspection](../docs/evidence/visual-scale/README.md) for Figures 20–22, the 81 visual fits and the 12 inspection systems.

See [fallible reference and timing](../docs/evidence/fallible-reference/README.md) for Figures 23–24, Tables 23–25 and 32, the paid observations and matched schedule exchanges.

See [designing a check from a board image](../docs/evidence/visual-diagnostic/README.md) for Figures 25–26, Table 26 and the paired cases behind the lamp study.

See [physical intervention and motor failure](../docs/evidence/physical-audit/README.md) for Figures 27–29, Table 27, the fifth-push counterfactual and the outage comparison.

See [unlabelled states and adaptive experiments](../docs/evidence/unnamed-states/README.md) for Figures 30–33, Table 28, the exact three-check comparison and Appendix K.

See [adaptive boundaries, composition, full-board vision and recovery](../docs/evidence/adaptive-diagnosis/README.md) for Figures 34–39, Table 29 and Appendix L. See [delayed-question ladder with noisy RGB and unfamiliar controls](../docs/evidence/delayed-question-ladder/README.md) for Figures 40–41, Table 30, archived 36×36 checkpoints, calibration tables, matched RGB traces and Appendix M. See [camera and button calibration](../docs/evidence/epwm-self-cal/README.md) for Figures 42–44 and Appendix N. See the [physical-record pilot](../docs/evidence/physical-record/README.md) for Figure 45 and Appendix O. The reproduction index is Table 32 on page 81.

## Build and verify

Edit [main.tex](main.tex) and the sections it includes. Run the following from the repository root with Python and Tectonic on PATH.

```sh
python paper/build.py
```

The script checks the order of the research stages, references, citations and missing assets. It builds [afterimage-tex.zip](afterimage-tex.zip) with the used sources and graphics only. It extracts the archive in a clean directory and compiles it before updating the canonical PDF and ZIP. To edit the standalone source elsewhere, extract it and compile main.tex with Tectonic. The source archive contains no checkpoints or training data.

For a new study, explain the previous result that motivated it, what was changed or held fixed, the population and scoring unit, the result including negative controls, and what remains unresolved. Update the linked guide and the evidence index. Extend STAGES in build.py if the study becomes a new stage. Keep historical locked verdicts separate from development findings.
