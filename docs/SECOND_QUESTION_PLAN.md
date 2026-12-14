# Same agent, different question | 14 December 2026

Parent 036cd1f. Development only. Preserve the protected ranges and historical results. The five existing planners already solved the matched camera test. The earlier row audit revealed nonphysical moves. The follow-up asks what those moves make impossible to recover.

## A second question

Freeze the five learned planners. Enumerate 24 starting boards, all six individual movements, all 30 ordered distinct pairs, and all 4 named destination bays. Ask which source slot now feeds that bay after the memory is written. Compare the literal row maximum with the best possible decoder given the entire rounded route and the requested bay, but no other history. Separate compression after every operation from rounding at the end and from retaining exact floating point states. Zero in-sample collisions of the latter would be an upper bound, not proof a learner can use tiny residuals. Compare with copying the initial board. Predict under 60% literal accuracy for two moves in every run despite optimal query performance.

Enumerate all physically indistinguishable slot transitions under the uniform dihedral wheel. Predict four candidates per movement under unrestricted permutation updates. Test whether one observed source at a fixed bay on an identity board resolves each movement's ambiguity when the learned pairing is correct. Apply the resulting six calibrated operators to all unseen two-step compositions. Predict full physical recovery and no change in camera behavior with the frozen learned heads. This is explicit extra physical supervision. Include a wrong-measurement control.

## Reading the simulator

Use active/train stream 3 for learning a visual interface and disjoint active/dev layouts starting at offset 10000. Check for conflicting allocations. Inputs at evaluation are RGB frames and sensor availability. Reuse the previous visual sign encoder, fixed sign boxes and five trained planners. Learn the route, exchange, flash and camera symbols on single frames with auxiliary labels. Use identical layouts, timing, hidden states and final doors in each matched pair. Price fixed at 0.10. Primary endpoints are complete camera pairs, complete repair pairs and net reward with the agent's own repair. Include a history-erased baseline, decoding errors, novel sequences of two exchanges, and yaw stress. A supervised parser is a bridge experiment. Do not claim end-to-end visual discovery. Predict over 80% complete camera pairs at nominal view and lower performance at 3 degrees. Keep every pilot. Attempt a lower-supervision alternative for the routing signal. Preserve failed runs and report the actual supervision.

## Delivery

Save reproducible counts, predictions, checkpoints and tests. Update the integrated manuscript, figures and handoff. No public submission, GitHub push, paid compute or opening a final cohort.

## After nominal parsing and the 3 degree failures

The labelled reader saw all 120 nominal route/palette images in training. It is a composition control. The fixed-view reader failed at both signs of 3 degrees. Test a single integer horizontal alignment per episode using only the observed offer and a bank of nominal training offer images. Choose the least squared pixel error across all offer identities, palettes and shifts of up to six columns. Apply the same translation to all events. No pose metadata. Estimate on development only. Test new 1.5 and -4.25 degree views on disjoint development appearances at offset 12000. Compare realigned and unchanged inputs. Expect improvement, without presuming complete recovery.

Also freeze each old planner and train a fresh route-image reader from sampled jammed-door outcomes with no route labels, retaining exchange and late symbol supervision. Fit only on zero and one exchange. Test nominal performance and transfer to the calibrated views. Report all seeds. The main risk is that predicting hue and location still requires the supplied sign boxes. Evaluate role-equivalence of recovered route representations and describe any training failure.

## Follow-up on visual optimization

After direct outcome training, two of five runs stayed near the loss of an uninformative reader. Test whether marginalizing over valid complete routes stabilizes training. Keep old planners, training data order, width, seeds, updates, offer and exchange parsing unchanged. For each of 24 candidate initial boards, obtain the frozen probability of the observed jammed identity given each photograph. Train by the negative log of the mixture probability per camera. Use the most probable board for hard testing. No direct labels for the initial route. Prediction at least four of five solve over 95% nominal pairs. Report all runs, exact board accuracy, pairing accuracy, yaw results and calibration details. This is an exploratory optimization intervention. The computation per training example is different. Candidate boards and a frozen token-trained policy are substantial prior structure.

## Alignment check after the first four rotated views

The offer-only shift sometimes confuses a different offered pair for a camera offset. Estimate a shared integer shift from the two exchange images, the flash and the offer by adding the minimum squared error for each event. Use the same nominal templates, no early route template, no photo and no pose metadata. On a fresh active/dev block at offset 14000, balance 12 new signed nonzero angles from 0.75 to 5.5 degrees over the 720 pairs. Test all five frozen board-mixture policies with no alignment, offer-only alignment and four-event alignment. Predict improvement over offer-only. Compare camera, complete pair success and realized net on the same trials. One development block, no tuning on it.
