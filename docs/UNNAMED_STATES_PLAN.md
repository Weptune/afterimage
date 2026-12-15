# Can an agent notice an equipment failure without a failure model?

Development only, 15 December 2026. Keep the same lamp twins, paid actions, registered tile comparison, 0.24 per push, 0.03 per lamp and 0.70 deferral. Keep the previous models frozen and reserved cohorts closed. The earlier restart planner was given possible failures, likelihoods and transition structure. Separate two meanings of discovery.

## First encounter

Use only the earlier working calibration to predict motion. Compare a policy that pushes the door currently most likely jammed with one that pushes the door most likely to move, a random rank and an alternating choice. Hold timing and fees fixed at one push every five boards, starting on board 1. Use the same raw before and after tile comparison. Look for any persistent change using a generic two-sided mixture of likelihood ratios for shifts in the log odds of seeing a change, integrated over possible start times. No broken actuator examples or labels, new mode likelihoods, or failure clocks. Use a 20:1 threshold fixed before looking. This controls a nominal false alarm rate only under the fitted predictive law. Report observed first alarms, early false alarms and delay when an unannounced outage starts on board 65, plus a healthy motor, lamp reversal, weak motor and a display echo. Compare on common draws. This is detection only. No assertion of discovering a physical cause from pixels.

## Unlabelled experience

Collect random pushes on the earlier training layouts. Fit a generic action-conditioned hidden Markov model to just ordered pairs of (rank pushed, image changed). No correct repair, outcome label, regime or actuator signal for fitting, selection or ordering the latent modes. Let independent validation sequences choose the state count from 1 through 5 with a one-standard-error rule using paired stream loss and the simplest adequate model. Compare intact switching experience against matched working-only experience and time-shuffled sequences. Report all candidates. Check whether an unlabelled persistent pattern is inferred and whether it tracks the simulator state on new streams, inspecting truth only after fitting. Include a camera-stall twin with equal visible outcomes but mechanically functioning doors.

## Transfer to decisions

Use the previous working-only outcome calibration to map each fitted state's motion signature to a repair probability by projection onto the line between the two familiar signatures. Use the old action menu and approximate 64-board planning budget. This mapping and planning procedure are supplied. No hidden motor labels, change times or true outcomes at test. Compare the selected model, two states forced on the same data, working-only selection, the frozen old basic agent and supplied restart planner. Evaluate on new 256-stream draws of 192 boards, including healthy lamps, hidden changes, broken from start, delayed outage with lamp reversal and recovery, randomly cycling actuator, weak motor, independent lamp reliability and echo. Report correct, wrong, deferred, pushes and net reward. Pair by stream, 5,000 bootstrap draws. Reuse the 2,048-layout visual pool, count it only once. Report both harms and improvements. Document exploratory changes here.

## Shuffle check

Permuting the 192 pairs within each stream retained large differences in rates between streams, and validation favoured five states. Keep this result. Add a pooled shuffle of whole pairs across all locations within train and validation separately. No training pair crosses into validation. Check the predictive ability of the within-stream shuffle fit on ordered fresh data. Repeat the intact sweep with two independent data draws for stability. Check the selected models on independently generated streams of uniform actions.

For the first encounter use a uniform mixture of changes −4, −2, −1, +1, +2 and +4 in log odds, with equal weight on each of 39 possible starts. At time t components with later starts still carry likelihood ratio one. Include a matched onset with a mechanism that moves but a frozen camera. Preserve the healthy calibration. Do not feed first-encounter alarms to the state learner.
