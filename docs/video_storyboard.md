# afterimage demonstration storyboard

The export uses six 12-second scenes. It is a silent 1280 × 720 H.264 composition with on-screen labels and a credit to Mini Dreamer. Each image comes from simulator or model execution.

| Time | Scene | What appears |
| --- | --- | --- |
| 00:00–00:12 | Learning to see | Fixed-seed one-step outcomes from early, intermediate and final checkpoints. Labels show training update, measured validation loss and the displayed frame's MSE. |
| 00:12–00:24 | Disconnecting from reality | Begin with observation-conditioned Prediction. At the cut, initialize Dream from the last real frame and continue the action script in the same simulator session. |
| 00:24–00:36 | Imagined navigation | Replay the first registered held-out start with synchronized simulator, imagined RGB and absolute error. |
| 00:36–00:48 | Measuring divergence | Show the observed per-step MSE on an expanding trace. It can rise or fall with the target scene. |
| 00:48–01:00 | Alternative futures | Show actual and imagined outcomes of forward, left, right and wait from a common starting state. |
| 01:00–01:12 | Experimental results | Show measured horizon MSE for the contiguous GRU and persistence, along with the smoke sample size. |

## Optional narration

“The same maze and actions are replayed at each checkpoint. After the switch, the model sees the last real frame once. The ground-truth simulator keeps moving separately. The model preserves some color and coarse structure, but different actions soon produce similar-looking imagined outcomes. On the short test, a still frame wins at the first step. At longer horizons the answer depends on the error metric and the action script.”

Use `video --frames-only` for a numbered six-frames-per-second sequence with a timing manifest. Use `--fps` to change the MP4 output frame rate. A single `--recording` exports a 12-second synchronized replay without requiring the experiment results.
