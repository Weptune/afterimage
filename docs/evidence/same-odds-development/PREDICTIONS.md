# Predictions written before running (14 December 2026, 04:05 UTC)

## Which supervised facts make the latch label learnable?

The safe bay is fault XOR [recorder colour == current left colour]. Read this as a function of three facts, each learned by its own head or not. The "leap" of Abbe, Boix-Adserà and Misiakiewicz (2023) counts how many new relevant variables gradient descent must pick up at once. With no first-order correlation to exploit, that cost grows steeply with the leap.

Facts already learned through their own heads, and the leap that remains for the safe-bay head:

| Heads besides safe bay and lamp | Remaining leap | Prediction at 3,000 updates | Status |
|---|---:|---|---|
| none (not run; equals the fault-head run with the fault head removed) | 3 | fail | |
| fault | 2 (recorder, left colour) | fail | observed: 50% in 3 seeds |
| fault + recorder | 1 (left colour) | succeed | observed: 100% in 1 seed |
| fault + left colour | 1 (recorder) | succeed | observed: 100% in 1 seed |
| fault + recorder + left colour | 0 | succeed | observed: 100% in 3 seeds |
| recorder only (no fault head) | 2 (fault, left colour) | **fail** | confirmed: 50.0%, 0/192 groups |
| recorder + left colour (no fault head) | 1 (fault) | **succeed** | confirmed: 100.0%, 192/192 groups, 384/384 + 384/384 reversals |

The two new runs are the test. Recorder-only predicts a failure; recorder + left colour predicts a success. They differ from the observed runs only in which heads are present. A failure counts as below 60% safe choice on the 768 development episodes; a success counts as above 95%.

The rows marked "observed" were seen before this table was written, so they motivate the explanation rather than test it.

## Outcome (added 04:30 UTC)

Both predictions held (one seed each). Without a fault head, supervising the recorder colour alone left the label unlearnable (50.0%). Supervising both colours made it learnable (100%). The fault fact never received its own head in that run.
