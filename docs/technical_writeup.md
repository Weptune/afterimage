# afterimage

> The newer [development paper](paper_draft.md) now contains the implemented contamination assay and pilot results. This page records the earlier baseline.

> This document records the initial world-model baseline and Study 0 results. The current research and paper direction is now **dream contamination after sensory recontact**, with a budgeted reality check. See the [research plan](archive/PROJECT_PLAN.md). Do not treat the results below as evidence for that new question; its evidence is reported separately in the development paper.

## How long can a world model dream before reality falls apart?

The experiment starts with one image of a maze and a short list of actions. The network sees the image once. Then the simulator and the network follow the same script independently. There is a useful distinction between still having something to display after 100 steps and still predicting where the camera is looking.

### Mini Dreamer and the first measurement

Tomasz Wietrzykowski's Mini Dreamer makes the question easy to ask. It provides a compact raycaster and an interactive display next to a CNN/GRU predictor, an error map and an online replay trainer. Its offline network takes a visual latent and an action into a GRU, then decodes the successor image. During interactive use it can fine-tune the predictor as the player moves. [Pinned Mini Dreamer source](https://github.com/tomaszwi66/mini-dreamer-world-model/tree/2ae370b49c6105fd3d2c391b3ec42e69b0ca9e0a).

The reproduction collected 105 transitions. On CPU, the original objective went from 0.4982 to 0.3266 across two epochs, while its internal validation went from 0.4203 to 0.2396. The harness reloaded the checkpoint, generated predictions, ran the evaluator, and captured this frame from the original pygame loop.

![Mini Dreamer pygame screenshot during Pure Dream with online learning enabled](evidence/upstream-dream.png)

The upstream training triples do put the action between the source and successor poses. Their render palettes can differ, since the source frame uses a fixed palette and the target uses the world palette. The random validation split draws transitions from the same maps. Both training paths reset the GRU state for each sampled transition, even though the live interface carries hidden state across moves.

The evaluator has another timing detail. It moves the simulator, encodes the frame it has just generated and compares the decoded image with that same frame. The CPU trace reproduced that behavior on all 16 steps. In the original Pure Dream, the first move after switching still encodes the post-action real frame. The later moves feed the decoded image back to the encoder. When the replay buffer reached 32 transitions, the optimizer updated the model five times during the captured dream sequence. The checkpoint weights changed. [Source audit](upstream_audit.md) · [Playback trace](evidence/upstream-trace.json).

### A forecast that can run without the sensors

afterimage retains the small CNN and GRU pattern, with an explicit transition from current state and action to next state. An encoder and observation-update head estimate a visual latent $z_t$ while retaining the recurrent memory $h_t$. The GRU consumes both state components and the action. A prior head reads the new memory and predicts the next latent. The decoder reconstructs an image from these predicted states. This borrows the use of latent imagination from Dreamer. The small network is deterministic and has no reinforcement-learning policy. [Architecture and equations](architecture.md) · [Dream to Control](https://arxiv.org/abs/1912.01603).

In Prediction mode, the next real frame is available after the forecast has been scored, at which point the model can use it to update its state. In Dream, the real frame at the switch initializes the model once. The next steps use latent feedback and actions. The simulator supplies comparison frames only. An automated test makes every encoder call after initialization fail, steps a separate simulator with a different action stream, and verifies that the dreamed outputs and weights remain identical.

### A small test, with the baselines in view

The reference result is a 120-update CPU smoke study. The 159,563-parameter recurrent model trained on 32 × 48 observations from four worlds. Validation used two other layouts and the horizon test used eight starts across another four. The fixed validation objective fell from 0.3311 to 0.1012. A separate reset-state run used the same model, sample windows and update count. The test used L1-trained outputs and scored them with pixel and structural metrics. All published comparisons use the final checkpoint. [Protocol, splits and metric definitions](experimental_methodology.md) · [Training history](evidence/sequence-training.json).

![Horizon MSE for afterimage and last-frame persistence, with sample standard deviations](evidence/horizon.png)

| Autonomous steps | GRU MSE, mean ± SD | Persistence MSE, mean ± SD | GRU MAE | GRU SSIM | GRU PSNR |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0109 ± 0.0057 | 0.0031 ± 0.0025 | 0.0653 | 0.492 | 20.19 dB |
| 5 | 0.0092 ± 0.0042 | 0.0049 ± 0.0056 | 0.0689 | 0.518 | 20.71 dB |
| 10 | 0.0091 ± 0.0042 | 0.0079 ± 0.0047 | 0.0681 | 0.521 | 20.78 dB |
| 25 | 0.0091 ± 0.0042 | 0.0104 ± 0.0033 | 0.0673 | 0.511 | 20.74 dB |
| 50 | 0.0092 ± 0.0028 | 0.0094 ± 0.0038 | 0.0681 | 0.518 | 20.58 dB |
| 100 | 0.0075 ± 0.0012 | 0.0091 ± 0.0062 | 0.0626 | 0.548 | 21.29 dB |

MSE did not increase steadily with horizon. A model that settles into a broadly plausible frame can score better if the true camera later looks at a similarly colored scene. Persistence had lower MAE and higher SSIM at step 100 (0.0451 and 0.596). The reference result gives no defensible single step at which reality falls apart. It gives a more direct measure of how much action detail the model has already lost.

### Where action and place disappear

Four 12-step branches start from the same encoding and repeat forward, left, right or wait. The mean terminal pairwise MSE of the six simulator-frame pairs is 0.02149. The same measurement on model outputs is 0.000162, about **133 times smaller**. The model distinguishes the actions slightly, while the simulator responses differ much more. The forward branch is a conspicuous failure in the gallery because the actual scene nears a wall while the model keeps a diffuse view.

![Matched counterfactual outcomes for forward, left, right and wait](evidence/counterfactuals.png)

All four spatial scripts returned to matching poses and identical RGB in all four tested worlds. The recurrent model's terminal image stayed around 0.008 MSE from the origin on both the 4-step translation and the 48-step double turn. Persistence matched the terminal image exactly by construction, which makes closure alone a weak test of internal spatial memory. The reset-state GRU was slightly better on these two closure endpoints. On the common four-action baseline scripts, step-100 MSE was 0.01451 for the sequence GRU, 0.01431 for the reset-state GRU, 0.01442 for persistence and 0.01685 for the feedforward model. Frozen, aligned Mini Dreamer scored 0.02465. Its original training data, capacity and budget differ, which makes the last number descriptive.

The familiar-world mean MSE was lower at step 1 than the held-out-world mean (0.0067 versus 0.0109). At step 100 the ordering reversed (0.0095 versus 0.0075). Small layout edits and a fixed palette shift also changed error, with no consistent ranking through time. This study shows what happened on the selected layout and script set. Generalization would require broader layouts, more starting locations and approach angles, and repeated model initializations.

![Lowest and highest terminal MSE examples from the same held-out study](evidence/cases.png)

### What the study leaves open

Memory transplantation starts to isolate the failure. Two mazes show a byte-identical anchor image after revealing different walls. Swapping their internal memories made no difference to any of the eight pairs' predictions. The visual encoder distinguished the actual reveal frames, while the saturated observation posterior mapped those features to identical vectors. The next controlled model change can target that bottleneck before moving to longer context and multi-step supervision. [Memory transplantation protocol and results](memory_transplantation.md).

The reported figures use the pinned CPU run. The original baseline and all six core experiments also executed on the 4 GiB RTX 3050 Laptop GPU with the CUDA 12.4 PyTorch build. The local and extended configurations were benchmarked for 14 mixed-precision updates each. Sustained training, stochastic dynamics and the optional curiosity study remain future work.

For reproduction commands, the live instrument, and the static page export, see the [research notes](RESEARCH_NOTES.md). The underlying [study JSON](evidence/study.json) contains every reported trial, the checkpoint digests, action-seed settings and aggregation inputs. The raycaster and movement implementation are reused under Mini Dreamer's MIT terms. [Attribution](../ATTRIBUTION.md).
