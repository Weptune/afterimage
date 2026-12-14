# Same agent, different question | 14 December 2026

Parent 036cd1f. Development only. Preserve the protected ranges and historical results. The five existing planners already solved the matched camera test. The earlier row audit revealed nonphysical moves. The follow-up asks what those moves make impossible to recover.

## A second question

Freeze the five learned planners. Enumerate 24 starting boards, all six individual movements, all 30 ordered distinct pairs, and all 4 named destination bays. Ask which source slot now feeds that bay after the memory is written. Compare the literal row maximum with the best possible decoder given the entire rounded route and the requested bay, but no other history. Separate compression after every operation from rounding at the end and from retaining exact floating point states. Zero in-sample collisions of the latter would be an upper bound, not proof a learner can use tiny residuals. Compare with copying the initial board. Predict under 60% literal accuracy for two moves in every run despite optimal query performance.

Enumerate all physically indistinguishable slot transitions under the uniform dihedral wheel. Predict four candidates per movement under unrestricted permutation updates. Test whether one observed source at a fixed bay on an identity board resolves each movement's ambiguity when the learned pairing is correct. Apply the resulting six calibrated operators to all unseen two-step compositions. Predict full physical recovery and no change in camera behavior with the frozen learned heads. This is explicit extra physical supervision. Include a wrong-measurement control.

## Reading the simulator

Use active/train stream 3 for learning a visual interface and disjoint active/dev layouts starting at offset 10000. Check for conflicting allocations. Inputs at evaluation are RGB frames and sensor availability. Reuse the previous visual sign encoder, fixed sign boxes and five trained planners. Learn the route, exchange, flash and camera symbols on single frames with auxiliary labels. Use identical layouts, timing, hidden states and final doors in each matched pair. Price fixed at 0.10. Primary endpoints are complete camera pairs, complete repair pairs and net reward with the agent's own repair. Include a history-erased baseline, decoding errors, novel sequences of two exchanges, and yaw stress. A supervised parser is a bridge experiment. Do not claim end-to-end visual discovery. Predict over 80% complete camera pairs at nominal view and lower performance at 3 degrees. Keep every pilot. Attempt a lower-supervision alternative for the routing signal. Preserve failed runs and report the actual supervision.

## Delivery

Save reproducible counts, predictions, checkpoints and tests. Update the integrated manuscript, figures and handoff. No public submission, GitHub push, paid compute or opening a final cohort.
