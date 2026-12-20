# Gate B1.5 · Where starting geometry stops influencing predictions

**Decision.** Keep DINOv2, the 32-patch budget and the memory retention rule for the next controlled comparison. Change the supervision and data coverage first. The strongest measured problem is how the imagined rollout uses action and visual information. The frozen model can distinguish positions, yet a first-push command dominates its prediction. The observed-entry protocol has a separate distribution gap.

17 December 2026 · Existing B1 seed 1729 · B1.5 development set · no fitting, parameter changes, new training, or new test split. Results cover 16 independent layout families and 64 contexts. 51 executed offsets per context yield 3,264 outcomes. Success is the realized exit frequency at the selected aim under three small execution offsets. See [the benchmark](../afterimage-wm-gate-b15/README.md).

![Same commands at two initial positions](geometry.png)

In layout 01, moving the starting puck by 12 mm shifts the hidden puck about 10 cm. The useful aim range moves. The predicted curves barely move. This example uses the same controls, lighting, camera and distractors.

## 1. The training distribution rewards the shortcut

Direct counts from the cached B1 training pairs, excluding reference trajectories used for latent prediction only:

- In the 96 imagined pairs (192 trajectories), siblings always had identical initial image features. A sign test on the relative first and second commands classified 192/192 contacts correctly. Hidden puck lateral distances from center spanned 60.9–84.5 mm. Second shots were 56.4–79.9 mm from center.
- The 56 observed pairs (112 trajectories) had different starting images, a hold command during entry and an externally moving puck already in a lane. B1.5 instead observes a commanded first push. Its observed mode therefore tests a combination absent from B1.
- Contact and exit labels agreed on all 304 training trajectories. B1.5 contains 272 contacts without exits and 26/64 stops within 30 mm of center.
- For B1.5 shots at absolute offsets 60, 65, 70 and 75 mm, the imagined exit classifier agreed with the old command-sign rule **511/512** times. Physical exits agreed only **326/512** times. Across all 3,264 offsets the model's imagined contact and exit binary predictions differed only eight times. The heads had separate losses but no contrasting labels in the paired training data.

This documents a sufficient shortcut. Only a future matched training comparison can test whether removing it fixes the problem.

## 2. Position is distinguishable in the visual features and in private slots

For each existing layout, render a local position ruler with 13 candidate initial lateral positions spaced 2 mm apart, the same longitudinal coordinate, background and commands. Compare the current representation to each reference by Euclidean distance. Repeat with 5% brighter reference lighting. No decoder, linear model or threshold was fitted.

| Representation | Starting lateral position MAE | With brighter templates | Correct order within matched pairs |
|---|---:|---:|---:|
| DINOv2 grid | 1.22 mm | 0.82 mm | 32/32 |
| Learned input projection | 1.00 mm | 0.92 mm | 32/32 |
| Initial observation slots | 1.03 mm | 1.37 mm | 32/32 |
| Private slots after imagined entry | 1.51 mm | 1.57 mm | 31/32 |
| Slots after observed entry | 1.28 mm | 1.25 mm | 32/32 |

These are **privileged within-scene template comparisons**. The two push comparisons share the same starting images. The results establish local distinguishability, not a general position decoder, nor an estimate of the model's own hidden-coordinate accuracy. In particular, recovering the initial position does not establish that the model has computed the correct post-contact state.

The router included every patch overlapping the color-detected target in frames 0 and 1. Its selected patches captured 78.8% and 75.8% of the squared feature difference due to geometry respectively. The first predicted frame reduced MSE to 43.2% of copying the start frame, but the geometry-specific change in the update had mean cosine similarity only 0.13 to the real update. This supports checking dynamics early. It does not isolate a single faulty layer.

## 3. The private memory preserves a strongly action-dependent state

The first positioning command already creates a slot RMS difference of 0.589 between pushes against 0.023 between geometries. At the cut those numbers are 1.260 and 0.058. Across all silent delays the private slots changed by exactly zero in both the sparse and dense checkpoints. Unchanged slots can still carry the wrong state.

The table uses mean absolute exit-score changes over **all 51 executed offsets**, in percentage points. The decision count instead compares the 25 robust recommendations per context. Each swap uses the same shot index and changes one factor in the donor. Only private slots are transplanted immediately before the second shot. References, spatial residuals and the upcoming controls remain the recipient's.

| Imagined entry | Change first push | Change starting geometry |
|---|---:|---:|
| Mean absolute change in physical hidden position | 79.1 mm | 101.4 mm |
| Fraction of actual binary exit outcomes changing | 50.0% | 56.4% |
| Mean absolute exit-score change under the natural intervention | 87.19 pp | 0.83 pp |
| Mean absolute change under private-slot swap only | 86.76 pp | 0.27 pp |
| Recommendations changed after swapping slots | 64/64 | 4/64 |
| Mean absolute change in raw exit logit under slot swap | 8.93 | 0.047 |

The disparity exists before the sigmoid. Saturated scores alone cannot explain it. The observed model is weakly sensitive to both interventions (3.32 pp for push and 2.43 pp for geometry). The dense model also underuses geometry in imagined mode, but a push-slot swap changes zero dense recommendations. A slot-specific failure mechanism should not be generalized to every architecture.

### Where the push dependence enters

In the first three private updates only, transplant the writer's inputs from the opposite push with the same initial geometry. Keep the original commands feeding the spatial transformer. Later predictions follow the modified branch normally.

| Writer inputs replaced | Mean exit-score shift | Distance to natural opposite-push prediction | Changed decisions |
|---|---:|---:|---:|
| Direct action embedding only | 85.80 pp | 1.60 pp | 64/64 |
| Spatial tokens and token changes only | 2.21 pp | 85.05 pp | 24/64 |
| Both | 86.53 pp | 0.95 pp | 64/64 |

The direct action input controls much of the forecast in this checkpoint. The spatial tokens also include action conditioning. This experiment identifies a causal route, not a clean separation of all action and vision content. Swapping inputs can create inconsistent states. The natural matched pairs and command-rule agreement are independent supporting evidence. Do not permanently remove actions from a forward model based on this test.

## 4. The main decision failure is upstream of the final readout

Each real terminal frame was re-rendered and checked against the stored physics truth. Each existing head then received the corresponding true terminal DINO grid. **This is an oracle diagnostic with future access.** It cannot be deployed to select an action. The normal rollout has no future access.

| Head input and readout | Robust exit success |
|---|---:|
| Predicted grid, Afterimage head | 34.4% |
| Same predicted grid, existing frozen terminal probe | 32.8% |
| Real terminal grid, Afterimage head | 100% |
| Real terminal grid, existing frozen terminal probe | 100% |

All six checkpoints' heads picked a fully successful shot in all 64 contexts with real terminal grids. The Afterimage head recognized just 51.9% of individual true exits at the default threshold, with zero false positives. A menu can contain several valid shots. Ranking one correctly is easier than identifying every exit. Its coordinate error on true exit images was 6.17 cm per axis averaged over axes and cases. Both confidence and localization need work. Replacing only the head with the existing probe did not rescue the forecast.

## 5. Change one factor at a time when training is authorized

1. **Fix the training comparisons first.** Generate new families with the same controls across different visible puck positions and the same image across different pushes. Include observed commanded pushes, central stops, same-side misses, glancing contacts, exits and infeasible menus. Preserve the natural evaluation distribution. Check that the command-only lane rule fails on the training challenge subset. Split by entire layout family before generating derivatives.
2. **Run a data-only control.** Keep the current encoder, model, latent losses and paired budget. Compare old versus revised sampling on fresh validation layouts. Log geometry-only and push-only effects on recommendations and exit scores. Benchmark against the 81.8% calibrated RGB control on the same development protocol. Hold back untouched layouts for final evaluation.
3. **If the bottleneck persists, test changes separately.** First compare the current writer against a writer with the direct action token gated or dropped on a subset of updates while keeping spatial dynamics fully action-conditioned. Separately test a training-only readout for hidden position and velocity at the cut and a loss on differences between matched branch outcomes. Simulator state may supply targets, never inference inputs. Use the same auxiliary labels for matched baselines. Check whether the predictor chooses successful shots and reacts correctly to geometry. A good coordinate probe alone is insufficient.
4. **Only then optimize.** Keep explicit memory if it adds decision quality over a compact recurrent alternative. Defer more slots, a larger encoder, longer retention, multi-seed scaling and RGB decoding until evidence points to them. Calibrate on separate validation scenes once rankings and physics improve.

## Reproduction

Use the repository root with the existing local B1 checkpoints, training cache, DINOv2 source and weights, CUDA environment and B1.5 development files in `runs/gate-b15/dev`. All new inference uses evaluation mode and `torch.inference_mode()`. Run sequentially. Results go into `runs/gate-b15/diagnostics`.

```powershell
.\.venv\Scripts\python.exe -B -m afterimage_wm.diagnose_b15_heads
.\.venv\Scripts\python.exe -B -m afterimage_wm.diagnose_b15_trace
.\.venv\Scripts\python.exe -B -m afterimage_wm.diagnose_b15_ruler
.\.venv\Scripts\python.exe -B -m afterimage_wm.diagnose_b15_writer
.\.venv-cpu\Scripts\python.exe -B scripts/check_b15_diagnostics.py
.\.venv\Scripts\python.exe -B scripts/plot_b15_diagnostics.py
```

[Metrics](metrics.json) · [Stage measurements](trace.json) · [Raw diagnostics](diagnostics.zip). The archive contains the measured arrays and hashes, without weights. For a CPU-only arithmetic check, extract its contents into `runs/gate-b15/diagnostics` and the benchmark archive into `runs/gate-b15/dev`, then run the NumPy checker. Production trajectories were compared to their stored scores before interventions. Unchanged slots were checked exactly across every silent interval.
